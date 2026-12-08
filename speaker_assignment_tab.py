"""Tk views for speaker assignments by subtitle cue."""

import subprocess
import tempfile
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from transcription_utils import audio_preview_command, format_srt_timestamp

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


COLORS = ("#245f9f", "#9d3e51", "#2c7556", "#74529b", "#9a6018", "#08737d")


class SpeakerAssignmentTab(ttk.Frame):
    def __init__(self, parent, run, media_source):
        super().__init__(parent, padding=16)
        self.media_source = media_source
        self.rows = ()
        self.status = tk.StringVar()
        self.detail = tk.StringVar()
        self.playback_status = tk.StringVar()
        self.player = None
        self.playback_check = None
        self.preview = None
        self.preparing = False
        self.playback_cue = ""
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=2)
        self.rowconfigure(3, weight=3)

        controls = ttk.Frame(self)
        controls.grid(row=0, column=0, sticky="ew", pady=(0, 8))
        self.run_button = ttk.Button(controls, text="Run speaker assignment", command=run)
        self.run_button.pack(side="left")
        ttk.Label(controls, textvariable=self.status).pack(side="left", padx=12)

        ttk.Label(
            self, text="Speaker timeline · Select an official cue to highlight its interval.",
        ).grid(row=1, column=0, sticky="w", pady=(0, 4))

        self.canvas = tk.Canvas(self, background="#f7f8fa", highlightthickness=1,
                                highlightbackground="#c3cad4", height=210)
        self.canvas.grid(row=2, column=0, sticky="nsew", pady=(0, 10))
        self.canvas.bind("<Configure>", lambda _: self.draw_timeline())

        table_frame = ttk.Frame(self)
        table_frame.grid(row=3, column=0, sticky="nsew")
        table_frame.columnconfigure(0, weight=1)
        table_frame.rowconfigure(0, weight=1)
        self.table = ttk.Treeview(
            table_frame, columns=("cue", "time", "speaker", "text"),
            show="headings", selectmode="browse", height=9,
        )
        for key, title, width in (
            ("cue", "Cue", 55), ("time", "SRT start", 110),
            ("speaker", "Speaker", 105), ("text", "Text", 380),
        ):
            self.table.heading(key, text=title)
            self.table.column(key, width=width, minwidth=40, stretch=key == "text")
        self.table.grid(row=0, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.table.configure(yscrollcommand=scrollbar.set)
        self.table.bind("<<TreeviewSelect>>", self.show_selection)
        self.table.bind("<space>", lambda _: self.play_selected() or "break")

        playback = ttk.Frame(self)
        playback.grid(row=4, column=0, sticky="ew", pady=(8, 0))
        self.play_button = ttk.Button(playback, text="Play cue", command=self.play_selected,
                                      state="disabled")
        self.stop_button = ttk.Button(playback, text="Stop", command=self.stop_playback,
                                      state="disabled")
        self.play_button.pack(side="left")
        self.stop_button.pack(side="left", padx=8)
        ttk.Label(playback, textvariable=self.playback_status, wraplength=670).pack(side="left")
        ttk.Label(self, textvariable=self.detail, wraplength=800).grid(
            row=5, column=0, sticky="w", pady=(6, 0)
        )

    def reset(self):
        self.rows = ()
        self.refresh_table()

    def display(self, cues):
        self.rows = cues
        count = len({cue.speaker for cue in cues if cue.speaker})
        assigned = sum(cue.speaker is not None for cue in cues)
        self.status.set(f"{count} estimated speaker groups · {assigned}/{len(cues)} cues assigned")
        self.refresh_table()

    def refresh_table(self):
        self.stop_playback()
        self.table.delete(*self.table.get_children())
        self.play_button.configure(state="disabled")
        for index, row in enumerate(self.rows):
            self.table.insert("", "end", iid=str(index), values=(
                row.cue, format_srt_timestamp(row.start), row.label, " ".join(row.text.splitlines()),
            ))
        self.detail.set("")
        self.draw_timeline()

    def draw_timeline(self):
        canvas = self.canvas
        canvas.delete("all")
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if not self.rows:
            canvas.create_text(width / 2, height / 2, text="Speaker assignments appear here.",
                               fill="#5c6776")
            return
        labels = list(dict.fromkeys(cue.label for cue in self.rows))
        lower = min(cue.start for cue in self.rows)
        upper = max(cue.end for cue in self.rows)
        left, right = 95, max(96, width - 18)
        scale = (right - left) / max(0.01, upper - lower)

        def x(timestamp):
            return max(left, min(right, left + (timestamp - lower) * scale))

        track_bottom = height - 24
        spacing = max(1, (track_bottom - 20) / len(labels))
        tracks = {}
        for index, label in enumerate(labels):
            y = 12 + (index + 0.5) * spacing
            color = "#7a8695" if label == "Unknown" else COLORS[index % len(COLORS)]
            tracks[label] = (y, color)
            canvas.create_text(8, y, text=label, anchor="w", fill="#213246")
            canvas.create_line(left, y, right, y, fill="#d9e1eb")
        for cue in self.rows:
            y, color = tracks[cue.label]
            canvas.create_line(x(cue.start), y, x(cue.end), y, width=5, fill=color)

        for time, align in ((lower, "w"), (upper, "e")):
            canvas.create_text(x(time), height - 10, text=format_srt_timestamp(time),
                               anchor=align, fill="#5c6776")
        if selection := self.table.selection():
            row = self.rows[int(selection[0])]
            canvas.create_rectangle(x(row.start), 3, max(x(row.start) + 1, x(row.end)),
                                    track_bottom, outline="#182c51", width=2)

    def show_selection(self, _=None):
        selection = self.table.selection()
        can_play = False
        if not selection:
            self.detail.set("")
        else:
            row = self.rows[int(selection[0])]
            interval = f"{format_srt_timestamp(row.start)} → {format_srt_timestamp(row.end)}"
            self.detail.set(f"SRT cue {interval} · {row.label}\n{row.text}")
            can_play = self.media_source() is not None and row.end > row.start
        self.play_button.configure(state="normal" if can_play else "disabled")
        self.draw_timeline()

    def play_selected(self):
        selection = self.table.selection()
        source = self.media_source()
        if not selection or source is None:
            return
        row = self.rows[int(selection[0])]
        if row.end <= row.start:
            return
        self.stop_playback()
        if not source.is_file():
            self.playback_status.set("The source video is unavailable.")
            return
        try:
            self.preview = tempfile.TemporaryDirectory(prefix="subtitle-audio-")
            clip = Path(self.preview.name) / "line.wav"
            command = audio_preview_command(source, clip, row.start, row.end)
        except (OSError, ValueError) as error:
            self.stop_playback()
            self.playback_status.set(str(error))
            return
        self.playback_cue = f"cue {row.cue}"
        self.preparing = True
        if self.start_audio_process(command):
            self.playback_status.set(f"Preparing {self.playback_cue}…")

    def start_audio_process(self, command):
        try:
            self.player = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                creationflags=NO_WINDOW,
            )
        except FileNotFoundError:
            self.stop_playback()
            self.playback_status.set(f"Playback needs {command[0]} on PATH.")
            return False
        except OSError as error:
            self.stop_playback()
            self.playback_status.set(str(error))
            return False
        self.stop_button.configure(state="normal")
        self.playback_check = self.after(100, self.check_playback)
        return True

    def check_playback(self):
        self.playback_check = None
        if self.player is None:
            return
        if self.player.poll() is None:
            self.playback_check = self.after(100, self.check_playback)
            return
        _, error = self.player.communicate()
        code = self.player.returncode
        self.player = None
        if code or error.strip():
            self.stop_playback()
            self.playback_status.set(error.strip() or f"Playback exited with code {code}.")
            return
        if self.preparing:
            self.preparing = False
            clip = Path(self.preview.name) / "line.wav"
            if self.start_audio_process(
                ["ffplay", "-nodisp", "-autoexit", "-loglevel", "error", "-i", str(clip)]
            ):
                self.playback_status.set(f"Playing {self.playback_cue}")
        else:
            self.stop_playback()

    def stop_playback(self):
        if self.playback_check is not None:
            self.after_cancel(self.playback_check)
            self.playback_check = None
        if self.player is not None:
            if self.player.poll() is None:
                self.player.terminate()
            try:
                self.player.communicate(timeout=0.3)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.communicate()
            self.player = None
        if self.preview is not None:
            self.preview.cleanup()
            self.preview = None
        self.preparing = False
        self.stop_button.configure(state="disabled")
        self.playback_status.set("")

    def destroy(self):
        self.stop_playback()
        super().destroy()
