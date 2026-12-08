"""Desktop interface for transcription and matching subtitle cues."""

from __future__ import annotations

import argparse
import codecs
import hashlib
import json
import math
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, simpledialog, ttk

import transcription_utils as tx
import speaker_diarization as diarization
from model_client import ModelSettings, OpenAIChatClient
from speaker_assignment_tab import SpeakerAssignmentTab
from subtitle_refinement import ProposedCue, proposed_subtitles, save_proposed_srt, write_json


ROOT = Path(__file__).resolve().parent
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
SRT_FILES = [("SubRip subtitles", "*.srt"), ("All files", "*.*")]
MODEL_SETTINGS = ROOT / "outputs" / "refinement-model.json"


class RefinementSettingsDialog(simpledialog.Dialog):
    def __init__(self, parent, settings):
        self.settings = settings
        super().__init__(parent, title="Refinement settings")

    def body(self, frame):
        ttk.Label(frame, text="API base URL").grid(row=0, column=0, sticky="w")
        self.server = ttk.Entry(frame, width=48)
        self.server.grid(row=0, column=1, padx=8, pady=4)
        self.server.insert(0, self.settings.server)
        ttk.Label(frame, text="Model ID").grid(row=1, column=0, sticky="w")
        self.model = ttk.Entry(frame, width=48)
        self.model.grid(row=1, column=1, padx=8, pady=4)
        self.model.insert(0, self.settings.model)
        ttk.Label(frame, text="Leave blank to use the server's only model.").grid(
            row=2, column=1, sticky="w", padx=8,
        )
        return self.server

    def validate(self):
        try:
            self.result = ModelSettings(self.server.get(), self.model.get())
        except ValueError as error:
            messagebox.showerror("Invalid refinement settings", str(error), parent=self)
            return False
        return True


def read_subtitles(path):
    source = path.read_bytes()
    return tx.parse_srt(source.decode("utf-8-sig")), hashlib.sha256(source).hexdigest()


def transcription_command(video, destination, language, separation, start, end, *, backend="whisper"):
    command = [
        sys.executable, "-u", "-X", "utf8", str(ROOT / "transcription_utils.py"), str(video),
        "--asr", backend, "--language", language, "--separate", separation, "-o", str(destination),
        "--save-transcription-audio", "--save-word-timings",
    ]
    for flag, value in (("--start", start), ("--end", end)):
        if value is not None:
            command.extend((flag, str(value)))
    return command


def validate_media(video, start, end):
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries",
         "stream=index,duration:format=duration", "-of", "json", str(video)],
        check=True, capture_output=True, text=True, encoding="utf-8", errors="replace",
        timeout=30, creationflags=NO_WINDOW,
    )
    metadata = json.loads(result.stdout)
    if not metadata.get("streams"):
        raise ValueError("The selected video has no audio stream.")
    duration = metadata["streams"][0].get("duration")
    if duration in (None, "N/A"):
        duration = metadata.get("format", {}).get("duration")
    if duration in (None, "N/A"):
        return
    seconds = float(duration)
    if math.isfinite(seconds) and (
        (start is not None and start >= seconds) or (end is not None and end > seconds)
    ):
        raise ValueError(f"The requested range exceeds the audio duration ({seconds:.2f} s).")


def process_output(stream):
    """Yield both newline logs and carriage-return progress frames as they arrive."""
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    while chunk := stream.read1(8192):
        *lines, pending = re.split(r"[\r\n]", pending + decode.decode(chunk))
        yield from (line.strip() for line in lines if line.strip())
        # tqdm prefixes frames with CR and can leave the last frame unterminated.
        if re.fullmatch(r"\s*\d+%\|.*\]\s*", pending):
            yield pending.strip()
            pending = ""
    if final := (pending + decode.decode(b"", final=True)).strip():
        yield final


def transcription_progress(events, stream):
    stage = ""
    last_progress = ""
    last_error = ""
    last_line = ""
    for line in process_output(stream):
        last_line = line
        if line.startswith("ERROR: "):
            last_error = line.removeprefix("ERROR: ")
        message = line.removeprefix("INFO: ")
        if line.startswith("INFO: Vocal separation "):
            stage = message
            current = stage
        elif line.startswith("INFO: Loading separator model "):
            current = f"{stage} · loading model"
        elif stage.endswith("(UVR)") and "CUDAExecutionProvider not available" in line:
            stage += " · CPU"
            current = f"{stage} · loading model"
        elif line.startswith("INFO: Separating vocals with "):
            current = f"{stage} · preparing and separating audio"
        elif stage and line.startswith(("INFO: Writing output with ",
                                        "INFO: Using output subtype based on bit depth:")):
            current = f"{stage} · writing audio stems"
        elif line.startswith(("INFO: Extracting audio", "INFO: Loading Whisper model ",
                              "INFO: Transcribing ", "INFO: Wrote ",
                              "INFO: Finding speech intervals ", "INFO: Decoding ",
                              "Loading Cohere Transcribe 2 ")):
            stage = ""
            current = message
        else:
            frame = re.match(r"(\d+%)\|[^|]*\|\s*([\d.]+/[\d.]+)(?=\s|$)",
                             line.removeprefix("Cohere Transcribe 2:").lstrip())
            if frame and line.startswith("Cohere Transcribe 2:"):
                current = f"Cohere Transcribe 2 · {frame[2]} audio chunks ({frame[1]})"
            elif frame and stage:
                current = f"{stage} · {frame[2]} steps ({frame[1]} of current pass)"
            elif frame and "audio seconds" in line:
                current = f"Whisper transcription · {frame[2]} audio seconds ({frame[1]})"
            else:
                continue
        if current != last_progress:
            events.put(("progress", current))
            last_progress = current
    return "\n".join(dict.fromkeys(filter(None, (last_error, last_line))))


def run_transcription(events, video, language, separation, start, end, backend="whisper"):
    try:
        validate_media(video, start, end)
        output_root = ROOT / "outputs"
        output_root.mkdir(exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix="cue-match-", dir=output_root))
        destination = run_dir / "transcript.srt"
        command = transcription_command(video, destination, language, separation, start, end, backend=backend)
        with subprocess.Popen(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            creationflags=NO_WINDOW,
        ) as process:
            assert process.stdout is not None
            failure_detail = transcription_progress(events, process.stdout)
            code = process.wait()
        if code:
            raise RuntimeError(f"Transcription exited with code {code}.\n{failure_detail}")
        events.put(("done", (destination, start or 0.0)))
    except subprocess.CalledProcessError as error:
        events.put(("error", (error.stderr or "").strip() or str(error)))
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
        events.put(("error", str(error)))


def restore_links(data, left_count, right_count):
    links = {}
    if not isinstance(data, dict):
        raise ValueError("Saved links must be an object.")
    for key, entry in data.items():
        if not isinstance(entry, dict):
            raise ValueError("Invalid saved cue link.")
        row = int(key)
        rows = entry.get("rows")
        status = entry.get("status")
        if (
            not 0 <= row < left_count
            or not isinstance(rows, (list, tuple))
            or not rows
            or any(type(right) is not int or not 0 <= right < right_count for right in rows)
            or status not in ("Auto", "Manual")
        ):
            raise ValueError("A saved link refers to an invalid cue or status.")
        links[row] = {"rows": tuple(sorted(set(rows))), "status": status}
    return links


class SubtitleMatcher(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Subtitle Matcher")
        self.geometry("1440x760")
        self.minsize(960, 580)
        self.video = None
        self.official = []
        self.transcript = []
        self.transcript_player = None
        self.proposal_rows = {}
        self.refinement_failures = {}
        self.sources = {}
        self.links = {}
        self.ignored_rows = set()
        self.suggestions = {}
        self.session = None
        self.dirty = False
        self.running = False
        self.speaker_running = False
        self.refining = False
        self.started_at = 0.0
        self.progress_message = ""
        self.events = queue.Queue()
        self.speaker_events = queue.Queue()
        self.refinement_events = queue.Queue()
        self.backend = tk.StringVar(value="Whisper")
        self.language = tk.StringVar(value="auto")
        self.polish = tk.StringVar(value="pl")
        self.separation = tk.StringVar(value="both")
        self.start = tk.StringVar()
        self.end = tk.StringVar()
        self.status = tk.StringVar(value="Select an official SRT to begin.")
        self.summary = tk.StringVar()
        self.input_labels = {}
        self.model_settings = ModelSettings()
        try:
            if MODEL_SETTINGS.is_file():
                self.model_settings = ModelSettings(**json.loads(MODEL_SETTINGS.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError, AttributeError):
            self.status.set("Saved refinement settings could not be loaded. Using the default server.")
        self.build_ui()
        self.reset_speakers()
        self.refresh()
        self.protocol("WM_DELETE_WINDOW", self.close)

    def build_ui(self):
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True)
        frame = ttk.Frame(self.tabs, padding=16)
        self.tabs.add(frame, text="Transcription & matching")
        self.speaker_tab = SpeakerAssignmentTab(self.tabs, self.run_speakers, lambda: self.video)
        self.tabs.add(self.speaker_tab, text="Speaker assignment", state="disabled")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(4, weight=1)
        toolbar = ttk.Frame(frame)
        toolbar.grid(row=0, column=0, sticky="ew", pady=(0, 10))
        self.open_button = ttk.Button(toolbar, text="Open session…", command=self.open_session)
        self.open_button.pack(side="left")
        self.save_button = ttk.Button(toolbar, text="Save links", command=self.save_session)
        self.save_button.pack(side="left", padx=8)
        self.refinement_settings_button = ttk.Button(
            toolbar, text="Refinement settings…", command=self.configure_refinement,
        )
        self.refinement_settings_button.pack(side="right")
        self.save_proposed_button = ttk.Button(
            toolbar, text="Save proposed SRT", command=self.save_proposed,
        )
        self.save_proposed_button.pack(side="right", padx=(0, 8))
        self.file_buttons = []
        for row, key, title in ((1, "video", "Video"), (2, "official", "Official SRT")):
            line = ttk.Frame(frame)
            line.grid(row=row, column=0, sticky="ew", pady=2)
            line.columnconfigure(1, weight=1)
            ttk.Label(line, text=title, width=16).grid(row=0, column=0, sticky="w")
            value = tk.StringVar(value="No file selected")
            self.input_labels[key] = value
            ttk.Entry(line, textvariable=value, state="readonly").grid(
                row=0, column=1, sticky="ew", padx=(0, 8)
            )
            browse = ttk.Button(line, text="Browse…", command=lambda name=key: self.browse(name))
            browse.grid(row=0, column=2)
            self.file_buttons.append(browse)

        controls = ttk.Frame(frame)
        controls.grid(row=3, column=0, sticky="ew", pady=12)
        ttk.Label(controls, text="ASR").pack(side="left", padx=(0, 5))
        asr = ttk.Combobox(
            controls, textvariable=self.backend, values=("Whisper", "Cohere Transcribe 2"),
            width=18, state="readonly",
        )
        asr.pack(side="left", padx=(0, 12))
        asr.bind("<<ComboboxSelected>>", self.update_transcription_language)
        for caption, variable, values, width in (
            ("Language", self.language, ("auto", *sorted(tx.WHISPER_LANGUAGE_NAMES)), 7),
            ("Separation", self.separation, ("both", "none", "uvr", "melband"), 9),
            ("Start", self.start, None, 9), ("End", self.end, None, 9),
        ):
            ttk.Label(controls, text=caption).pack(side="left", padx=(0, 5))
            field = (
                ttk.Combobox(controls, textvariable=variable, values=values,
                             width=width, state="readonly")
                if values else ttk.Entry(controls, textvariable=variable, width=width)
            )
            field.pack(side="left", padx=(0, 12))
            if variable is self.language:
                self.language_field = field
        self.transcribe_button = ttk.Button(controls, text="Transcribe", command=self.transcribe)
        self.transcribe_button.pack(side="left")
        ttk.Label(controls, text="Seconds or MM:SS").pack(side="left", padx=10)

        panes = ttk.Panedwindow(frame, orient="horizontal")
        panes.grid(row=4, column=0, sticky="nsew")
        self.left = self.build_pane(panes, "Official subtitles", "browse")
        self.transcript_pane = self.build_pane(panes, "Transcript", "extended")
        self.play_transcript_button = ttk.Button(
            self.transcript_pane[0].master, text="Play selected line",
            command=self.play_transcript_line, state="disabled",
        )
        self.play_transcript_button.grid(row=3, column=0, sticky="w", pady=(6, 0))
        self.proposed = self.build_pane(panes, "Proposed SRT", "browse", status_label="Proposal")
        for tree, _ in (self.transcript_pane, self.proposed):
            tree.tag_configure("review_failed", foreground="#982b25")
        self.left[0].bind("<<TreeviewSelect>>", self.show_left_link)
        self.transcript_pane[0].bind(
            "<<TreeviewSelect>>", self.show_transcript_selection
        )
        self.proposed[0].bind("<<TreeviewSelect>>", lambda _: self.show_proposal_detail())

        actions = ttk.Frame(frame)
        actions.grid(row=5, column=0, sticky="ew", pady=(10, 4))
        self.link_button = ttk.Button(actions, text="Link selected cues", command=self.assign)
        self.clear_button = ttk.Button(actions, text="Clear link", command=self.clear_link)
        self.ignore_button = ttk.Button(actions, text="Ignore cue", width=13, command=self.toggle_ignore)
        self.suggest_button = ttk.Button(actions, text="Select suggested cues", command=self.select_suggestion)
        self.match_button = ttk.Button(actions, text="Match unlinked cues", command=self.match_unlinked)
        self.refine_button = ttk.Button(actions, text="Refine subtitles", command=self.refine)
        for button in (self.link_button, self.clear_button, self.ignore_button, self.suggest_button,
                       self.match_button, self.refine_button):
            button.pack(side="left", padx=(0, 8))
        ttk.Label(actions, textvariable=self.summary).pack(side="right")
        ttk.Label(frame, textvariable=self.status, wraplength=810).grid(row=6, column=0, sticky="w")

    def build_pane(self, parent, title, mode, *, status_label="Link"):
        pane = ttk.Frame(parent, padding=(0, 0, 8, 0))
        parent.add(pane, weight=1)
        pane.columnconfigure(0, weight=1)
        pane.rowconfigure(1, weight=1)
        ttk.Label(pane, text=title).grid(row=0, column=0, sticky="w", pady=(0, 6))
        tree = ttk.Treeview(pane, columns=("cue", "time", "text", "link"),
                            show="headings", selectmode=mode)
        for key, title, width in (
            ("cue", "Cue", 43), ("time", "Start", 91),
            ("text", "Text", 154), ("link", status_label, 82),
        ):
            tree.heading(key, text=title)
            tree.column(key, width=width, minwidth=35, stretch=key == "text")
        tree.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(pane, orient="vertical", command=tree.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        tree.configure(yscrollcommand=scroll.set)
        detail = tk.Text(pane, height=5, width=34, wrap="word", state="disabled", padx=6, pady=5)
        detail.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        return tree, detail

    def confirm_change(self):
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel(
            "Unsaved links", "Save the current links before continuing?", parent=self
        )
        return answer is not None and (not answer or self.save_session())

    def browse(self, key):
        selection = filedialog.askopenfilename(
            parent=self, title=f"Select {key}",
            filetypes=[("Video", "*.mp4 *.mkv *.mov *.avi *.webm *.m4v"), ("All files", "*.*")]
            if key == "video" else SRT_FILES,
        )
        if not selection:
            return
        path = Path(selection)
        if key == "video":
            if path == self.video or not self.confirm_change():
                return
            self.video = path
            self.input_labels[key].set(str(path))
            self.stop_transcript_audio()
            self.transcript = []
            self.sources.pop("transcript", None)
            self.session = None
            self.auto_match()
            self.reset_speakers()
            self.refresh()
            self.status.set("Ready to transcribe." if self.official else "Select an official SRT.")
        elif self.confirm_change():
            try:
                self.load_srt(key, path)
            except (OSError, ValueError) as error:
                messagebox.showerror("Could not open SRT", str(error), parent=self)

    def load_srt(self, key, path, *, audio_offset=0.0):
        cues, digest = read_subtitles(path)
        if key == "official" and not cues:
            raise ValueError("The official SRT has no cues.")
        if key == "transcript":
            self.stop_transcript_audio()
        setattr(self, key, cues)
        self.sources[key] = {"path": str(path.resolve()), "sha256": digest}
        if key == "transcript":
            self.sources[key]["audio_offset"] = audio_offset
        if key == "official":
            self.ignored_rows.clear()
            self.input_labels[key].set(str(path))
            self.reset_speakers()
        self.session = None
        self.auto_match()
        self.refresh()
        self.status.set(f"Loaded {len(cues)} {key} cues from {path.name}.")

    def auto_match(self):
        self.suggestions = tx.match_subtitle_cues(self.official, self.transcript)
        self.links = {}
        self.add_auto_links()
        self.dirty = len(self.sources) == 2

    def add_auto_links(self):
        added = {
            row: {"rows": match.transcript_rows, "status": "Auto"}
            for row, match in self.suggestions.items()
            if match.automatic and row not in self.links
        }
        self.links.update(added)
        return added

    def match_unlinked(self):
        added = self.add_auto_links()
        if added:
            self.dirty = True
            self.update_links()
            if self.selected_left() in added:
                self.show_left_link()
        self.status.set(f"Added {len(added)} automatic links." if added else
                        "No additional clear matches found.")

    def reset_speakers(self):
        self.speaker_tab.reset()
        self.speaker_tab.status.set(
            "Finds anonymous speakers in the video's original audio."
            if self.video and self.official else
            "Select a video and official SRT."
        )

    def refresh(self):
        for pane, cues in ((self.left, self.official), (self.transcript_pane, self.transcript)):
            tree, _ = pane
            if tree.get_children():
                tree.delete(*tree.get_children())
            for row, cue in enumerate(cues):
                tree.insert("", "end", iid=str(row), values=(
                    cue.identifier, tx.format_srt_timestamp(cue.start),
                    " ".join(cue.text.split()), "",
                ))
            self.show_detail(pane, cues)
        self.update_links()
        self.show_transcript_selection()
        self.update_buttons()
        if self.official:
            self.select_rows(self.left[0], (0,))

    def update_links(self):
        counts = [0] * len(self.transcript)
        for row in range(len(self.official)):
            link = self.links.get(row)
            if link:
                for right in link["rows"]:
                    counts[right] += 1
            self.update_official_status(row)
        for row, count in enumerate(counts):
            self.transcript_pane[0].set(str(row), "link", f"Linked ({count})" if count else "Unlinked")
        self.summary.set(
            f"{len(self.links)}/{len(self.official)} official linked  ·  "
            f"{counts.count(0)} transcript unlinked"
        )
        self.show_original_proposals()

    def update_official_status(self, row):
        if row in self.ignored_rows:
            status = "Ignored"
        elif link := self.links.get(row):
            status = link["status"]
        else:
            status = "Review" if row in self.suggestions else "Unlinked"
        self.left[0].set(str(row), "link", status)

    def show_original_proposals(self):
        self.clear_refinement_failures()
        self.update_proposals(tuple(
            ProposedCue(f"official:{row}", cue.identifier, cue.start, cue.end, cue.text, "Original")
            for row, cue in enumerate(self.official)
        ))

    def update_proposals(self, rows):
        tree, _ = self.proposed
        new_rows = {row.key: row for row in rows}
        removed = self.proposal_rows.keys() - new_rows.keys()
        if removed:
            tree.delete(*removed)
        for row in rows:
            failed = row.key in self.refinement_failures
            item = (row.identifier, tx.format_srt_timestamp(row.start),
                    " ".join(row.text.split()), "Failed" if failed else row.status)
            tags = ("review_failed",) if failed else ()
            previous = self.proposal_rows.get(row.key)
            if previous is None:
                tree.insert("", "end", iid=row.key, values=item, tags=tags)
            elif previous != row or tree.set(row.key, "link") != item[-1]:
                tree.item(row.key, values=item, tags=tags)
        if new_rows.keys() != self.proposal_rows.keys():
            extras = iter(sorted((row for row in rows if not row.key.startswith("official:")),
                                 key=lambda row: row.start))
            next_extra = next(extras, None)
            ordered = []
            for row in rows:
                if not row.key.startswith("official:"):
                    continue
                while next_extra is not None and next_extra.start < row.start:
                    ordered.append(next_extra.key)
                    next_extra = next(extras, None)
                ordered.append(row.key)
            if next_extra is not None:
                ordered.append(next_extra.key)
            ordered.extend(row.key for row in extras)
            tree.set_children("", *ordered)
        self.proposal_rows = new_rows
        self.show_proposal_detail()

    def show_proposal_detail(self):
        tree, _ = self.proposed
        selections = tree.selection()
        content = ""
        if selections and (cue := self.proposal_rows.get(selections[0])) is not None:
            start = tx.format_srt_timestamp(cue.start)
            end = tx.format_srt_timestamp(cue.end)
            failure = self.refinement_failures.get(cue.key)
            label = "Failed" if failure else cue.status
            content = f"{cue.identifier}  {start} → {end}  ·  {label}"
            if cue.text:
                content += f"\n{cue.text}"
            if failure:
                content += f"\n\nModel review failed. {failure}"
        self.fill_detail(self.proposed, content)

    def clear_refinement_failures(self):
        for key in self.refinement_failures:
            if key.startswith("official:"):
                tree = self.proposed[0]
                if tree.exists(key):
                    tree.set(key, "link", self.proposal_rows[key].status)
                    tree.item(key, tags=())
            else:
                tree = self.transcript_pane[0]
                row = key.removeprefix("transcript:")
                if tree.exists(row):
                    if tree.set(row, "link") == "Failed":
                        tree.set(row, "link", "Unlinked")
                    tree.item(row, tags=())
        self.refinement_failures.clear()
        self.show_proposal_detail()
        self.show_detail(self.transcript_pane, self.transcript)

    def mark_refinement_failure(self, key, reason):
        self.refinement_failures[key] = reason
        if key.startswith("official:"):
            tree = self.proposed[0]
            tree.set(key, "link", "Failed")
            tree.item(key, tags=("review_failed",))
            self.show_proposal_detail()
        else:
            tree = self.transcript_pane[0]
            row = key.removeprefix("transcript:")
            tree.set(row, "link", "Failed")
            tree.item(row, tags=("review_failed",))
            self.show_detail(self.transcript_pane, self.transcript)

    def update_buttons(self):
        busy = self.running or self.speaker_running or self.refining
        self.update_ignore_button()
        ready = len(self.sources) == 2 and not busy
        for button in (self.save_button, self.link_button, self.clear_button,
                       self.suggest_button, self.match_button):
            button.configure(state="normal" if ready else "disabled")
        self.refine_button.configure(
            state="normal" if ready and self.official and self.transcript else "disabled"
        )
        self.save_proposed_button.configure(
            state="normal" if self.proposal_rows and not busy else "disabled"
        )
        self.transcribe_button.configure(
            state="normal" if self.video and self.official and not busy else "disabled"
        )
        self.speaker_tab.run_button.configure(
            state="normal" if self.video and self.official and not busy else "disabled"
        )
        for button in (*self.file_buttons, self.open_button, self.refinement_settings_button):
            button.configure(state="disabled" if busy else "normal")

    def show_detail(self, pane, cues):
        tree, _ = pane
        selections = sorted(map(int, tree.selection()))
        content = []
        for row in selections:
            cue = cues[row]
            start = tx.format_srt_timestamp(cue.start)
            end = tx.format_srt_timestamp(cue.end)
            block = f"{cue.identifier}  {start} → {end}\n{cue.text}"
            if pane is self.transcript_pane:
                failure = self.refinement_failures.get(f"transcript:{row}")
                if failure:
                    block += f"\n\nModel review failed. {failure}"
            content.append(block)
        self.fill_detail(pane, "\n\n".join(content))

    @staticmethod
    def fill_detail(pane, content):
        _, detail = pane
        detail.configure(state="normal")
        detail.delete("1.0", "end")
        detail.insert("1.0", content)
        detail.configure(state="disabled")

    @staticmethod
    def select_rows(tree, rows):
        tree.selection_set(tuple(map(str, rows)))
        if rows:
            tree.see(str(rows[0]))

    def selected_left(self):
        selection = self.left[0].selection()
        return int(selection[0]) if selection else None

    def show_left_link(self, _event=None):
        self.show_detail(self.left, self.official)
        self.update_ignore_button()
        row = self.selected_left()
        link = self.links.get(row)
        self.select_rows(self.transcript_pane[0], link["rows"] if link else ())
        proposed = self.proposed[0]
        if (key := f"official:{row}") in self.proposal_rows:
            proposed.selection_set(key)
            proposed.see(key)

    def update_ignore_button(self):
        row = self.selected_left()
        busy = self.running or self.speaker_running or self.refining
        self.ignore_button.configure(
            text="Unignore cue" if row in self.ignored_rows else "Ignore cue",
            state="normal" if row is not None and not busy else "disabled",
        )

    def toggle_ignore(self):
        row = self.selected_left()
        if row is None:
            return
        cue = self.official[row]
        if row in self.ignored_rows:
            self.ignored_rows.remove(row)
            self.status.set(f"Cue {cue.identifier} will be eligible for the next refinement.")
        else:
            self.ignored_rows.add(row)
            key = f"official:{row}"
            self.refinement_failures.pop(key, None)
            self.update_proposals(tuple(
                ProposedCue(key, cue.identifier, cue.start, cue.end, cue.text, "Original")
                if proposal.key == key else proposal
                for proposal in self.proposal_rows.values()
            ))
            self.status.set(f"Cue {cue.identifier} will pass through as original.")
        self.update_official_status(row)
        self.update_ignore_button()

    def select_suggestion(self):
        match = self.suggestions.get(self.selected_left())
        if match:
            self.select_rows(self.transcript_pane[0], match.transcript_rows)
            self.status.set(f"Suggested match selected ({match.score:.2f}). Link it to accept.")
        else:
            self.status.set("No timed text match for this cue.")

    def assign(self):
        row = self.selected_left()
        rows = tuple(sorted(map(int, self.transcript_pane[0].selection())))
        if row is None or not rows:
            self.status.set("Select an official cue and at least one transcript cue.")
            return
        self.links[row] = {"rows": rows, "status": "Manual"}
        self.dirty = True
        self.update_links()
        self.status.set("Link assigned.")

    def clear_link(self):
        row = self.selected_left()
        if row in self.links:
            del self.links[row]
            self.dirty = True
            self.update_links()
            self.select_rows(self.transcript_pane[0], ())
            self.status.set("Link cleared.")

    def show_transcript_selection(self, _event=None):
        self.show_detail(self.transcript_pane, self.transcript)
        can_play = len(self.transcript_pane[0].selection()) == 1
        self.play_transcript_button.configure(
            state="normal" if can_play or self.transcript_player else "disabled",
        )

    def play_transcript_line(self):
        if self.transcript_player is not None:
            self.stop_transcript_audio()
            return
        selection = self.transcript_pane[0].selection()
        if len(selection) != 1:
            return
        source = self.sources["transcript"]
        audio = Path(source["path"]).with_suffix(".audio")
        if not audio.is_file() or "audio_offset" not in source:
            self.status.set("Processed audio is unavailable for this transcript. Transcribe again to save it.")
            return
        cue = self.transcript[int(selection[0])]
        start = max(0.0, cue.start - source["audio_offset"])
        duration = cue.end - source["audio_offset"] - start
        if duration <= 0:
            self.status.set("This transcript line has no playable duration.")
            return
        try:
            self.transcript_player = subprocess.Popen(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error",
                 "-ss", f"{start:.6f}", "-t", f"{duration:.6f}", "-i", str(audio)],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace", creationflags=NO_WINDOW,
            )
        except OSError as error:
            self.status.set(f"Could not play transcript audio. {error}")
            return
        self.play_transcript_button.configure(text="Stop")
        self.after(100, self.check_transcript_audio, self.transcript_player)

    def check_transcript_audio(self, player):
        if player is not self.transcript_player:
            return
        if player.poll() is None:
            self.after(100, self.check_transcript_audio, player)
            return
        _, error = player.communicate()
        self.stop_transcript_audio()
        if player.returncode or error.strip():
            self.status.set(error.strip() or f"Audio playback exited with code {player.returncode}.")

    def stop_transcript_audio(self):
        player, self.transcript_player = self.transcript_player, None
        if player is not None and player.poll() is None:
            player.terminate()
            try:
                player.communicate(timeout=0.3)
            except subprocess.TimeoutExpired:
                player.kill()
                player.communicate()
        self.play_transcript_button.configure(text="Play selected line")
        self.show_transcript_selection()

    def update_transcription_language(self, _event=None):
        whisper = self.backend.get() == "Whisper"
        self.language_field.configure(
            textvariable=self.language if whisper else self.polish,
            state="readonly" if whisper else "disabled",
        )

    def transcribe(self):
        if self.video is None or not self.official or self.running or self.speaker_running or self.refining:
            return
        try:
            if not self.video.is_file():
                raise ValueError("The selected video no longer exists.")
            start = tx.parse_timestamp(self.start.get()) if self.start.get().strip() else None
            end = tx.parse_timestamp(self.end.get()) if self.end.get().strip() else None
            if end is not None and end <= (start or 0):
                raise ValueError("End must be greater than start.")
        except (ValueError, argparse.ArgumentTypeError) as error:
            messagebox.showerror("Invalid transcription input", str(error), parent=self)
            return
        if not self.confirm_change():
            return
        self.running = True
        self.started_at = time.monotonic()
        self.progress_message = "Checking the video's audio stream"
        self.update_buttons()
        self.status.set(self.progress_message)
        backend = "whisper" if self.backend.get() == "Whisper" else "cohere"
        threading.Thread(
            target=run_transcription, daemon=True,
            args=(self.events, self.video, self.language_field.get(), self.separation.get(),
                  start, end, backend),
        ).start()
        self.after(100, self.poll_transcription)

    def poll_transcription(self):
        while True:
            try:
                kind, value = self.events.get_nowait()
            except queue.Empty:
                elapsed = int(time.monotonic() - self.started_at)
                minutes, seconds = divmod(elapsed, 60)
                status = f"{self.progress_message}  ·  Elapsed {minutes:02}:{seconds:02}"
                if self.status.get() != status:
                    self.status.set(status)
                self.after(100, self.poll_transcription)
                return
            if kind == "progress":
                self.progress_message = value
                continue
            self.running = False
            self.update_buttons()
            if kind == "done":
                try:
                    destination, audio_offset = value
                    self.load_srt("transcript", destination, audio_offset=audio_offset)
                    return
                except (OSError, ValueError) as error:
                    value = str(error)
            self.status.set("Transcription failed.")
            messagebox.showerror("Transcription failed", value, parent=self)
            return

    def run_speakers(self):
        if not (self.video and self.official) or self.running or self.speaker_running or self.refining:
            return
        video = self.video
        official = tuple(self.official)
        self.speaker_running = True
        self.update_buttons()
        self.speaker_tab.reset()
        self.speaker_tab.status.set("Checking the local speaker embedding model…")

        def worker():
            try:
                if not video.is_file():
                    raise ValueError("The selected video no longer exists.")
                assignments = diarization.assign_speakers(
                    video, official,
                    progress=lambda message: self.speaker_events.put(("progress", message)),
                )
                self.speaker_events.put(("done", assignments))
            except Exception as error:
                self.speaker_events.put(("error", str(error) or type(error).__name__))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self.poll_speakers)

    def poll_speakers(self):
        while True:
            try:
                kind, value = self.speaker_events.get_nowait()
            except queue.Empty:
                self.after(100, self.poll_speakers)
                return
            if kind == "progress":
                self.speaker_tab.status.set(value)
                continue
            self.speaker_running = False
            self.update_buttons()
            if kind == "done":
                self.speaker_tab.display(value)
            else:
                self.speaker_tab.status.set("Speaker assignment could not finish.")
                messagebox.showerror("Speaker assignment", value, parent=self)
            return

    def configure_refinement(self):
        dialog = RefinementSettingsDialog(self, self.model_settings)
        if dialog.result is None:
            return
        settings = dialog.result
        try:
            MODEL_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
            write_json(MODEL_SETTINGS, {"server": settings.server, "model": settings.model})
        except OSError as error:
            messagebox.showerror("Could not save refinement settings", str(error), parent=self)
            return
        if self.model_settings != settings:
            self.show_original_proposals()
        self.model_settings = settings
        self.status.set("Refinement settings saved.")

    def refine(self):
        if not (self.official and self.transcript) or self.running or self.speaker_running or self.refining:
            return
        official, transcript = (self.sources[key] for key in ("official", "transcript"))
        links = {row: tuple(link["rows"]) for row, link in self.links.items()}
        ignored_rows = frozenset(self.ignored_rows)
        settings = self.model_settings
        self.refining = True
        self.clear_refinement_failures()
        self.update_buttons()
        self.status.set("Connecting to the configured model server…")

        def worker():
            try:
                client = OpenAIChatClient(settings)
                errors = proposed_subtitles(
                    Path(official["path"]), Path(transcript["path"]), links, client=client,
                    ignored_rows=ignored_rows,
                    expected_hashes=(official["sha256"], transcript["sha256"]),
                    update=lambda rows: self.refinement_events.put(("proposals", rows)),
                    report_failure=lambda key, reason: self.refinement_events.put(("failure", (key, reason))),
                    progress=lambda text: self.refinement_events.put(("progress", text)),
                )
                self.refinement_events.put(("done", errors))
            except Exception as error:
                self.refinement_events.put(("error", str(error) or type(error).__name__))

        threading.Thread(target=worker, daemon=True).start()
        self.after(100, self.poll_refinement)

    def poll_refinement(self):
        while True:
            try:
                kind, value = self.refinement_events.get_nowait()
            except queue.Empty:
                self.after(100, self.poll_refinement)
                return
            if kind == "progress":
                self.status.set(value)
                continue
            if kind == "proposals":
                self.update_proposals(value)
                continue
            if kind == "failure":
                self.mark_refinement_failure(*value)
                continue
            self.refining = False
            self.update_buttons()
            if kind == "done":
                self.status.set(
                    f"Proposed subtitles ready · {value} item{'s' if value != 1 else ''} skipped."
                    if value else "Proposed subtitles ready."
                )
            else:
                self.status.set(f"Could not finish generating proposals. {value}")
            return

    def save_proposed(self):
        source = self.sources["official"]
        rows = (self.proposal_rows[key] for key in self.proposed[0].get_children())
        try:
            destination = save_proposed_srt(
                Path(source["path"]), rows, expected_hash=source["sha256"],
            )
        except (OSError, ValueError, RuntimeError) as error:
            self.status.set(f"Could not save proposed SRT. {error}")
        else:
            self.status.set(f"Saved proposed SRT to {destination}.")

    def save_session(self):
        if len(self.sources) != 2:
            return False
        destination = self.session
        if destination is None:
            path = filedialog.asksaveasfilename(
                parent=self, title="Save links", defaultextension=".json",
                filetypes=[("Subtitle matching session", "*.json")],
            )
            if not path:
                return False
            destination = Path(path)
        temporary = None
        try:
            protected = [Path(source["path"]) for source in self.sources.values()]
            if self.video:
                protected.append(self.video)
            if destination.suffix.lower() != ".json" or any(
                destination.resolve() == source.resolve()
                or (destination.exists() and source.exists() and destination.samefile(source))
                for source in protected
            ):
                raise ValueError("Save the session to a separate JSON file.")
            payload = {
                "version": 1,
                "video": str(self.video.resolve()) if self.video else None,
                "sources": self.sources,
                "links": self.links,
            }
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=destination.parent, delete=False
            ) as output:
                temporary = Path(output.name)
                json.dump(payload, output, ensure_ascii=False, indent=2)
            temporary.replace(destination)
        except (OSError, ValueError) as error:
            messagebox.showerror("Could not save links", str(error), parent=self)
            return False
        finally:
            if temporary:
                temporary.unlink(missing_ok=True)
        self.session = destination
        self.dirty = False
        self.status.set(f"Saved links to {destination}.")
        return True

    def open_session(self):
        if not self.confirm_change():
            return
        path = filedialog.askopenfilename(
            parent=self, title="Open session", filetypes=[("Subtitle matching session", "*.json")]
        )
        if not path:
            return
        try:
            payload = json.loads(Path(path).read_text(encoding="utf-8"))
            if payload["version"] != 1:
                raise ValueError("Unsupported session format.")
            sources = payload["sources"]
            loaded = {}
            for key in ("official", "transcript"):
                source = sources[key]
                cues, digest = read_subtitles(Path(source["path"]))
                if digest != source["sha256"]:
                    raise ValueError(f"The {key} SRT changed since these links were saved.")
                loaded[key] = cues
            links = restore_links(payload["links"], len(loaded["official"]), len(loaded["transcript"]))
            video = Path(payload["video"]) if payload.get("video") else None
        except (OSError, ValueError, TypeError, KeyError) as error:
            messagebox.showerror("Could not open session", str(error), parent=self)
            return
        self.stop_transcript_audio()
        self.video = video
        self.input_labels["video"].set(str(video) if video else "No file selected")
        self.official = loaded["official"]
        self.transcript = loaded["transcript"]
        self.sources = sources
        self.input_labels["official"].set(sources["official"]["path"])
        self.suggestions = tx.match_subtitle_cues(self.official, self.transcript)
        self.links = links
        self.ignored_rows.clear()
        self.session = Path(path)
        self.dirty = False
        self.reset_speakers()
        self.refresh()
        self.status.set(f"Opened links from {self.session.name}.")

    def close(self):
        if self.running:
            self.status.set("Transcription is running. Close the window after it finishes.")
        elif self.refining:
            self.status.set("Refinement is running. Close the window after it finishes.")
        elif self.speaker_running:
            self.tabs.select(self.speaker_tab)
            self.speaker_tab.status.set("Speaker assignment is still running.")
        elif self.confirm_change():
            self.stop_transcript_audio()
            self.destroy()


if __name__ == "__main__":
    SubtitleMatcher().mainloop()
