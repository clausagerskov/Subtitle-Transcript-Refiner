"""Batch subtitle refinement and export, independent of the model transport."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from filelock import FileLock, Timeout

from transcription_utils import normalized_dialogue, parse_srt
from subtitle_workflow import build_workflow, review_messages, run_item


ROOT = Path(__file__).resolve().parent
RUN_VERSION = 9
PROTECTED = re.compile(r"(<[^>]+>|\{\\[^}]+\}|\[[^\]\n]+\]|\(unknown speaker\)|[♫♪])", re.I)
SPEAKER_PREFIX = re.compile(r"(?:[-–—]\s+|[\w][\w .'-]{0,24}:\s+)")

SYSTEM = """Refine the one official cue already matched to this transcript evidence.
A text slot is a numbered editable stretch of dialogue within one line and speaker style.

1. Use accepted_assessment.evidence_quote to identify candidate insertions. Check them
   against the original cue and use the matched ASR text and neighboring cues to decide
   where they fit. Independently disregard substitutions, even if the assessment endorses them.
2. Insert only words from the quote that are additional to the official cue, in transcript
   order. Preserve every existing word in its original slot. If the assessment
   quotes a word already present, preserve that occurrence and add only the extra one.
   For example, if the original is "Nie, dziękuję bardzo." and the transcript is
   "Nie, nie, dziękuję bardzo.", return "Nie, nie, dziękuję bardzo." even if the
   assessment quoted "nie, nie".
3. Give the complete revised plain text of each changed slot and one sentence in reason
   describing what you inserted and where, without asserting what was actually spoken.
   If the quote supports no insertion, return one existing slot verbatim and explain
   why the original wording was kept."""

EDIT_SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["edit"]},
        "target": {"type": "integer"},
        "reason": {"type": "string"},
        "updates": {"type": "array", "items": {
            "type": "object", "properties": {
                "slot": {"type": "integer"}, "text": {"type": "string"},
            }, "required": ["slot", "text"], "additionalProperties": False,
        }},
    },
    "required": ["action", "target", "updates", "reason"],
    "additionalProperties": False,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def atomic_write(path, data):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(data)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_json(path, value):
    atomic_write(path, (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode())


def words(text):
    return normalized_dialogue(PROTECTED.sub("", text)).split()


def request_decision(client, job):
    return client.complete_json(review_messages(SYSTEM, job), EDIT_SCHEMA)


def editable_parts(text):
    """Keep existing line breaks, formatting, and speaker prefixes outside the slots."""
    parts = []
    positions = []
    slots = []
    for line, line_text in enumerate(text.split("\n"), 1):
        if line > 1:
            parts.append("\n")
        for offset, piece in enumerate(PROTECTED.split(line_text)):
            if offset % 2:
                parts.append(piece)
                continue
            body = piece.strip()
            if not body:
                parts.append(piece)
                continue
            parts.append(piece[:len(piece) - len(piece.lstrip())])
            if prefix := SPEAKER_PREFIX.match(body):
                prefix_text = prefix.group()
                if prefix_text.strip().endswith(":") and not prefix_text.split(":")[0].isupper():
                    prefix_text = ""
                parts.append(prefix_text)
                body = body[len(prefix_text):]
            elif body.endswith(":") and body[:-1].isupper() and len(body) <= 25:
                parts.append(body)
                body = ""
            if body:
                positions.append(len(parts))
                slots.append({"slot": len(positions), "line": line, "text": body})
                parts.append(body)
            parts.append(piece[len(piece.rstrip()):])
    return parts, positions, slots


def plain_text(text):
    if not isinstance(text, str) or not text.strip() or any(
        character in text for character in "\r\n<>\x00"
    ) or PROTECTED.search(text):
        raise ValueError("The wording must be nonempty plain text on one line.")
    return text.strip()


def apply_slots(original, updates):
    parts, positions, _ = editable_parts(original)
    seen = set()
    if not isinstance(updates, list) or not updates:
        raise ValueError("An edit needs at least one slot replacement.")
    for update in updates:
        if not isinstance(update, dict) or set(update) != {"slot", "text"}:
            raise ValueError("Each replacement needs a slot and text.")
        slot = update.get("slot")
        if type(slot) is not int or not 1 <= slot <= len(positions) or slot in seen:
            raise ValueError("The edit must use distinct, existing slot IDs.")
        seen.add(slot)
        parts[positions[slot - 1]] = plain_text(update.get("text"))
    return "".join(parts)


class Draft:
    def __init__(self, data):
        raw = data.decode("utf-8-sig")
        self.source_hash = digest(data)
        self.bom = data.startswith(b"\xef\xbb\xbf")
        self.newline = "\r\n" if "\r\n" in raw else "\n"
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        self.cues = parse_srt(raw)
        if not self.cues:
            raise ValueError("The official SRT has no cues.")
        blocks = re.split(r"\n(?:[^\S\n]*\n)+", raw.strip("\n"))
        raw_lines = [block.split("\n", 2) for block in blocks]
        self.headers = [f"{parts[0]}\n{parts[1]}" for parts in raw_lines]
        self.texts = [parts[2] if len(parts) == 3 else "" for parts in raw_lines]
        if len(self.headers) != len(self.cues):
            raise ValueError("Could not preserve all original subtitle cue blocks.")

    def context(self, row, editable=False):
        text = self.texts[row]
        result = {"target": row + 1, "text": text}
        if editable:
            result["slots"] = editable_parts(text)[2]
        return result

    def render(self):
        blocks = [f"{header}\n{text}" for header, text in zip(self.headers, self.texts)]
        result = "\n\n".join(blocks) + "\n"
        parse_srt(result)
        return result.replace("\n", self.newline).encode("utf-8-sig" if self.bom else "utf-8")

    def apply(self, operation):
        if operation["action"] == "edit":
            self.texts[operation["row"]] = operation["text"]


def matched_jobs(draft, transcript, links, ignored_rows=frozenset()):
    jobs = []
    for row, linked in sorted(links.items()):
        if row in ignored_rows or not linked:
            continue
        evidence = [{"text": transcript[index].text} for index in linked]
        target = draft.context(row, editable=True)
        if not target["slots"] or words(target["text"]) == words(" ".join(cue["text"] for cue in evidence)):
            continue
        jobs.append((row, {
            "kind": "linked wording disagreement",
            "targets": [target],
            "context": [draft.context(i) for i in (row - 1, row + 1) if 0 <= i < len(draft.cues)],
            "evidence": evidence,
        }))
    return jobs


def apply_refinement(job, decision):
    if not isinstance(decision, dict) or decision.get("action") != "edit":
        raise ValueError("Return an edit for the matched cue.")
    if set(decision) - {"reason"} != {"action", "target", "updates"}:
        raise ValueError("An edit requires action, target, and updates, with a reason if supplied.")
    matched_cue = job["targets"][0]
    target = decision["target"]
    if type(target) is not int or target != matched_cue["target"]:
        raise ValueError("Edit only the matched cue.")
    text = apply_slots(matched_cue["text"], decision["updates"])
    reason = decision.get("reason")
    return {
        "action": "edit", "row": target - 1, "text": text,
        "refinement_reason": reason.strip() if isinstance(reason, str) else "",
    }


def choose_output(official, data):
    with tempfile.NamedTemporaryFile(dir=official.parent, delete=False) as file:
        temporary = Path(file.name)
    try:
        temporary.write_bytes(data)
        for index in range(1, sys.maxsize):
            infix = "" if index == 1 else f".{index}"
            destination = official.with_name(f"{official.stem}{infix}.refined.srt")
            try:
                if os.name == "nt":
                    temporary.rename(destination)
                else:
                    os.link(temporary, destination)
                return destination
            except FileExistsError:
                if destination.is_file() and destination.read_bytes() == data:
                    return destination
        raise RuntimeError("Could not find an available refined subtitle filename.")
    finally:
        temporary.unlink(missing_ok=True)


@dataclass(frozen=True)
class ProposedCue:
    key: str
    identifier: str
    start: float
    end: float
    text: str
    status: str
    assessment_reason: str = ""
    refinement_reason: str = ""


def save_proposed_srt(official, rows, *, expected_hash):
    source = official.read_bytes()
    if digest(source) != expected_hash:
        raise ValueError("The official SRT changed. Reopen it before saving proposals.")
    draft = Draft(source)
    for cue in rows:
        if not cue.key.startswith("official:"):
            raise ValueError("A proposal must refer to an official subtitle cue.")
        index = int(cue.key.removeprefix("official:"))
        draft.texts[index] = cue.text
    return choose_output(official, draft.render())


def proposed_subtitles(official, evidence, links, *, client, update, progress,
                       expected_hashes=None, report_failure=None, ignored_rows=frozenset()):
    """Stream previews of the official cues using the supplied links."""
    source, transcript = official.read_bytes(), evidence.read_bytes()
    hashes = (digest(source), digest(transcript))
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError("A subtitle input changed. Reopen it before generating proposals.")
    draft = Draft(source)
    jobs = matched_jobs(draft, parse_srt(transcript.decode("utf-8-sig")), links, ignored_rows)
    rows = [
        ProposedCue(f"official:{row}", cue.identifier, cue.start, cue.end, draft.texts[row], "Original")
        for row, cue in enumerate(draft.cues)
    ]
    for row, _ in jobs:
        rows[row] = replace(rows[row], status="Queued")
    update(tuple(rows))
    errors = 0

    workflow = build_workflow(client, request_decision, apply_refinement)
    for number, (row, job) in enumerate(jobs, 1):
        progress(f"Generating subtitle proposals ({number}/{len(jobs)})…")
        try:
            operation = run_item(workflow, job)
        except (ValueError, RuntimeError) as error:
            errors += 1
            rows[row] = replace(rows[row], status="Original")
            if report_failure is not None:
                report_failure(rows[row].key, str(error) or type(error).__name__)
        else:
            previous_text = draft.texts[row]
            draft.apply(operation)
            status = "Suggested" if draft.texts[row] != previous_text else "Kept"
            rows[row] = replace(
                rows[row], text=draft.texts[row], status=status,
                assessment_reason=operation.get("assessment_reason", operation.get("reason", "")),
                refinement_reason=operation.get("refinement_reason", ""),
            )
        update(tuple(rows))
    return errors


def refine_subtitles(official, evidence, links, *, client, progress, runs_dir=ROOT / "outputs",
                     expected_hashes=None):
    """Resume and export a batch using the supplied links."""
    official = official.resolve()
    source, transcript = official.read_bytes(), evidence.read_bytes()
    hashes = (digest(source), digest(transcript))
    if expected_hashes is not None and expected_hashes != hashes:
        raise ValueError("A subtitle input changed. Reopen it before refining.")
    draft = Draft(source)
    transcript_cues = parse_srt(transcript.decode("utf-8-sig"))
    if not transcript_cues:
        raise ValueError("The transcript has no cues.")
    jobs = matched_jobs(draft, transcript_cues, links)
    identity = json.dumps([RUN_VERSION, str(official), hashes, links, client.identity], sort_keys=True).encode()
    run_dir = runs_dir / f"refine-{digest(identity)[:20]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(run_dir / "run.lock"), timeout=0)
    try:
        with lock:
            return _run_batch(official, draft, transcript, jobs, run_dir, progress, client)
    except Timeout as error:
        raise RuntimeError("This batch is already running in another window.") from error


def _run_batch(official, draft, transcript, jobs, run_dir, progress, client):
    state_path = run_dir / "state.json"
    atomic_write(run_dir / "evidence.srt", transcript)
    decisions = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    for operation in decisions.values():
        draft.apply(operation)
    workflow = build_workflow(client, request_decision, apply_refinement)
    for number, (row, job) in enumerate(jobs, 1):
        key = f"linked:{row}"
        if key in decisions:
            continue
        progress(f"Reviewing linked cue {draft.cues[row].identifier} ({number}/{len(jobs)})…")
        try:
            operation = run_item(workflow, job)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"{key} is still pending. {error}") from error
        draft.apply(operation)
        decisions[key] = operation
        write_json(state_path, decisions)

    progress("Exporting the refined SRT…")
    if digest(official.read_bytes()) != draft.source_hash:
        raise ValueError("The original SRT changed during refinement. Reopen it before exporting.")
    return choose_output(official, draft.render())
