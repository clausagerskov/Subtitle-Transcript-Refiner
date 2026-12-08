"""Batch subtitle refinement and export, independent of the model transport."""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, replace
from pathlib import Path

from filelock import FileLock, Timeout

from transcription_utils import (
    format_srt_timestamp, normalized_dialogue, parse_srt, read_word_timings,
)
from subtitle_workflow import build_workflow, review_messages, run_item


ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / ".agents/skills/subtitle-transcript-refiner/scripts/semantic_audit.py"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PADDING = 0.35
RUN_VERSION = 6
PROTECTED = re.compile(r"(<[^>]+>|\{\\[^}]+\}|\[[^\]\n]+\]|\(unknown speaker\)|[♫♪])", re.I)
SPEAKER_PREFIX = re.compile(r"(?:[-–—]\s+|[\w][\w .'-]{0,24}:\s+)")

SYSTEM = """Propose one subtitle decision from the offered actions.

Linked evidence is transcript speech already matched to an official subtitle cue.
A target is an offered editable cue identified by its number.
A text slot is a numbered editable stretch of dialogue within one line and speaker style.
An audit span is a stretch of transcript wording the existing cues have not accounted for.
A gap is a free time interval between existing subtitles, or before the first or after the last.

1. For linked evidence, start with the matched cue. For unlinked evidence or an audit span,
   consider the offered nearby targets.
2. Check that the approved words in accepted_assessment.evidence_quote occur in the
   supplied transcript within the target's time window or the proposed gap. Check the
   target and its neighbors for wording already covered. Extra repetitions count as
   missing words. Ignore phonetic variants of existing words.
3. If the words belong to the same utterance, edit the target. Insert only the approved
   words in spoken order. Give the complete revised plain text of each changed slot.
   Keep all existing words in their original slots and ignore unrelated differences.
4. If the words form a clear separate utterance, insert only when the approved time
   window fits in a gap. A quote can have its own window within a longer transcript cue
   when the transcript supplies matching word timestamps.
5. If the evidence is already covered or uncertain, use keep for a linked cue or
   exclude for other evidence, when offered. For exclude, give a short reason."""

DECISION_FIELDS = {
    "keep": {},
    "edit": {
        "target": {"type": "integer"},
        "updates": {"type": "array", "items": {
            "type": "object", "properties": {
                "slot": {"type": "integer"}, "text": {"type": "string"},
            }, "required": ["slot", "text"], "additionalProperties": False,
        }},
    },
    "insert": {"text": {"type": "string"}},
    "exclude": {"reason": {"type": "string"}},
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
    alternatives = []
    for action in job["actions"]:
        properties = {"action": {"type": "string", "enum": [action]}, **DECISION_FIELDS[action]}
        alternatives.append({
            "type": "object", "properties": properties,
            "required": list(properties), "additionalProperties": False,
        })
    schema = alternatives[0] if len(alternatives) == 1 else {"anyOf": alternatives}
    proposal = {**job, "evidence": [
        {key: value for key, value in cue.items() if key != "word_timings"}
        for cue in job.get("evidence", [])
    ]}
    return client.complete_json(review_messages(SYSTEM, proposal), schema)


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


def inserts_approved_words(slots, updates, quote):
    """Check that the proposed slots interleave their existing words with the approved quote."""
    replacements = {update["slot"]: update["text"] for update in updates}
    original, proposed = [], []
    for slot in slots:
        original.extend([*words(slot["text"]), None])
        proposed.extend([*words(replacements.get(slot["slot"], slot["text"])), None])
    if len(proposed) != len(original) + len(quote):
        return False

    # Keep both matches when a repeated word could be existing wording or an insertion.
    positions = {0}
    for index, token in enumerate(proposed):
        next_positions = set()
        for kept in positions:
            added = index - kept
            if kept < len(original) and token == original[kept]:
                next_positions.add(kept + 1)
            if added < len(quote) and token == quote[added]:
                next_positions.add(kept)
        if not next_positions:
            return False
        positions = next_positions
    return len(original) in positions


@dataclass(frozen=True)
class Addition:
    start: float
    end: float
    text: str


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
        self.additions = []
        self.labeled = any(
            re.search(r"<font\b[^>]*\bcolor\s*=", text, re.I)
            or re.search(r"(?m)^(?:[–—-]\s+|[\w .'-]{1,24}:\s+)", text)
            for text in self.texts
        )

    def context(self, row, editable=False, *, original=False):
        cue = self.interval(row)
        text = self.cues[row].text if original else self.cue_text(row)
        result = {
            "target": row + 1, "start": cue.start, "end": cue.end, "text": text,
        }
        if editable:
            result["slots"] = editable_parts(text)[2]
        return result

    def interval(self, row):
        return self.cues[row] if row < len(self.cues) else self.additions[row - len(self.cues)]

    def cue_text(self, row):
        return self.texts[row] if row < len(self.cues) else self.additions[row - len(self.cues)].text

    def can_insert(self, start, end):
        return end > start and format_srt_timestamp(start) != format_srt_timestamp(end) and not any(
            start < cue.end and end > cue.start for cue in (*self.cues, *self.additions)
        )

    def render(self):
        blocks = []
        additions = iter(sorted(self.additions, key=lambda addition: addition.start))
        following = next(additions, None)
        next_identifier = max(int(cue.identifier) for cue in self.cues) + 1
        for row, cue in enumerate(self.cues):
            while following is not None and following.start < cue.start:
                blocks.append(self.addition_block(next_identifier, following))
                next_identifier += 1
                following = next(additions, None)
            blocks.append(f"{self.headers[row]}\n{self.texts[row]}")
        while following is not None:
            blocks.append(self.addition_block(next_identifier, following))
            next_identifier += 1
            following = next(additions, None)
        result = "\n\n".join(blocks) + "\n"
        parse_srt(result)
        return result.replace("\n", self.newline).encode("utf-8-sig" if self.bom else "utf-8")

    @staticmethod
    def addition_block(identifier, addition):
        start = format_srt_timestamp(addition.start)
        end = format_srt_timestamp(addition.end)
        return f"{identifier}\n{start} --> {end}\n{addition.text}"

    def apply(self, operation):
        if operation["action"] == "edit":
            row = operation["row"]
            if row < len(self.cues):
                self.texts[row] = operation["text"]
            else:
                index = row - len(self.cues)
                self.additions[index] = replace(self.additions[index], text=operation["text"])
        elif operation["action"] == "insert":
            self.additions.append(Addition(operation["start"], operation["end"], operation["text"]))


def evidence_payload(cue, timings):
    evidence = {"start": cue.start, "end": cue.end, "text": cue.text}
    if timings:
        evidence["word_timings"] = [
            {"text": word.text.strip(), "start": word.start, "end": word.end} for word in timings
        ]
    return evidence


def review_evidence(path, cues, source_hash):
    timings = read_word_timings(path, source_hash, len(cues))
    return [
        evidence_payload(cue, timings[row] if timings else ())
        for row, cue in enumerate(cues)
    ]


def review_jobs(draft, transcript, links, ignored_rows=frozenset()):
    matched = [
        (row, [transcript[index] for index in linked]) for row, linked in sorted(links.items())
        if row not in ignored_rows and linked
        and words(draft.cues[row].text) != words(" ".join(transcript[index]["text"] for index in linked))
    ]
    used = {index for linked in links.values() for index in linked}
    unlinked = [(row, cue) for row, cue in enumerate(transcript) if row not in used]
    return matched, unlinked


def linked_job(draft, row, evidence):
    return {
        "kind": "linked wording disagreement",
        "actions": ["keep", "edit"] if editable_parts(draft.texts[row])[2] else ["keep"],
        "targets": [draft.context(row, editable=True)],
        "context": [draft.context(i, original=True) for i in (row - 1, row + 1)
                    if 0 <= i < len(draft.cues)],
        "evidence": evidence,
    }


def nearby_job(draft, evidence, *, span=None, ignored_rows=frozenset()):
    start, end = evidence["start"], evidence["end"]
    intervals = (*draft.cues, *draft.additions)
    nearby = [
        row for row, cue in enumerate(intervals)
        if cue.end >= start - PADDING and cue.start <= end + PADDING
    ]
    closest = sorted(
        range(len(intervals)),
        key=lambda row: max(start - intervals[row].end, intervals[row].start - end, 0),
    )[:4]
    targets = [draft.context(row, editable=True) for row in nearby
               if row not in ignored_rows and editable_parts(draft.cue_text(row))[2]]
    context_rows = (set(closest) - set(nearby)) | (ignored_rows & set(nearby))
    actions = ["exclude"]
    if targets:
        actions.insert(0, "edit")
    return {
        "kind": "unlinked transcript cue" if span is None else "unresolved audit span",
        "actions": actions,
        "targets": targets,
        "context": [draft.context(row) for row in sorted(context_rows)],
        "evidence": [evidence],
        **({"span_to_account_for": span} if span is not None else {}),
    }


def quote_interval(evidence, quote):
    """Locate a uniquely timed quote within a transcript cue."""
    tokens = words(evidence["text"])
    if tokens == quote:
        return evidence["start"], evidence["end"]
    timings = evidence.get("word_timings", ())
    timed_tokens = [(token, word) for word in timings for token in words(word["text"])]
    if [token for token, _ in timed_tokens] != tokens:
        return None
    offsets = [i for i in range(len(tokens)) if tokens[i:i + len(quote)] == quote]
    if len(offsets) != 1:
        return None
    index = offsets[0]
    first, last = timed_tokens[index][1], timed_tokens[index + len(quote) - 1][1]
    # A range cannot start or end inside an ASR word that has only one pair of timestamps.
    if (index and timed_tokens[index - 1][1] is first) or (
        index + len(quote) < len(timed_tokens) and timed_tokens[index + len(quote)][1] is last
    ):
        return None
    start = max(evidence["start"], first["start"])
    end = min(evidence["end"], last["end"])
    return (start, end) if end > start else None


def prepare_proposal(draft, job):
    if job["kind"] == "linked wording disagreement":
        return job
    quote = words(job["accepted_assessment"]["evidence_quote"])
    interval = quote_interval(job["evidence"][0], quote) if quote else None
    actions = list(job["actions"])
    if interval is not None and draft.can_insert(*interval):
        actions.insert(0, "insert")
    return {**job, "actions": actions, **(
        {"approved_time_window": dict(zip(("start", "end"), interval))} if interval is not None else {}
    )}


def quote_in_window(evidence, quote, start, end):
    if interval := quote_interval(evidence, quote):
        return interval[0] < end and interval[1] > start
    tokens = words(evidence["text"])
    return evidence["start"] < end and evidence["end"] > start and any(
        tokens[index:index + len(quote)] == quote for index in range(len(tokens))
    )


def validate_decision(draft, job, decision):
    if not isinstance(decision, dict) or decision.get("action") not in job["actions"]:
        raise ValueError("The model returned an action that is unavailable for this cue.")
    action = decision["action"]
    fields = {"action", *DECISION_FIELDS[action]}
    if set(decision) != fields:
        raise ValueError(f"The {action} action requires exactly these fields: {', '.join(sorted(fields))}.")
    if action == "keep":
        return {"action": action}
    if action == "exclude":
        reason = decision.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("Excluding evidence requires a reason specific to the cue.")
        return {"action": action, "reason": reason.strip()}
    quote = words(job["accepted_assessment"]["evidence_quote"])
    if not quote:
        raise ValueError("The approved evidence must contain spoken words.")
    if action == "edit":
        target = decision.get("target")
        if type(target) is not int or target not in {cue["target"] for cue in job["targets"]}:
            raise ValueError("Choose one of the offered editable cues.")
        row = target - 1
        target_cue = draft.interval(row)
        padding = 0 if job["kind"] == "linked wording disagreement" else PADDING
        if not any(
            quote_in_window(evidence, quote, target_cue.start - padding, target_cue.end + padding)
            for evidence in job["evidence"]
        ):
            raise ValueError("Choose a cue whose time window contains the approved transcript words.")
        old = draft.cue_text(row)
        updates = decision.get("updates")
        new = apply_slots(old, updates)
        if not inserts_approved_words(editable_parts(old)[2], updates, quote):
            raise ValueError("Preserve every existing word in its slot and insert only the approved quote, in order.")
        return {"action": action, "row": row, "text": new}
    text = plain_text(decision.get("text"))
    interval = quote_interval(job["evidence"][0], quote)
    if words(text) != quote or interval is None:
        raise ValueError("A new cue must contain the complete approved utterance with a known time interval.")
    if not draft.can_insert(*interval):
        raise ValueError("The full timed utterance must fit in a gap without overlapping a subtitle.")
    return {"action": action, "start": interval[0], "end": interval[1],
            "text": f"(unknown speaker) {text}" if draft.labeled else text}


def audit_draft(draft, evidence, run_dir, decisions, *, require_complete=False):
    draft_path = run_dir / "draft.srt"
    report = run_dir / "audit.json"
    atomic_write(draft_path, draft.render())
    write_json(report, {"candidates": [
        {"id": key.removeprefix("audit:"), "status": "excluded", "reason": decision["reason"]}
        for key, decision in decisions.items()
        if key.startswith("audit:") and decision["action"] == "exclude"
    ]})
    command = [sys.executable, str(AUDIT), str(draft_path), str(evidence), "--output", str(report)]
    if require_complete:
        command.append("--require-complete")
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", creationflags=NO_WINDOW)
    if result.returncode:
        raise RuntimeError((result.stderr or "The final semantic coverage check failed.").strip())
    return json.loads(report.read_text(encoding="utf-8"))["candidates"]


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


def save_proposed_srt(official, rows, *, expected_hash):
    source = official.read_bytes()
    if digest(source) != expected_hash:
        raise ValueError("The official SRT changed. Reopen it before saving proposals.")
    draft = Draft(source)
    blocks = []
    for cue in rows:
        if cue.key.startswith("official:"):
            index = int(cue.key.removeprefix("official:"))
            blocks.append(f"{draft.headers[index]}\n{cue.text}")
        else:
            blocks.append(draft.addition_block(cue.identifier, cue))
    result = "\n\n".join(blocks) + "\n"
    parse_srt(result)
    return choose_output(official, result.replace("\n", draft.newline).encode(
        "utf-8-sig" if draft.bom else "utf-8"
    ))


def proposed_subtitles(official, evidence, links, *, client, update, progress,
                       expected_hashes=None, report_failure=None, ignored_rows=frozenset()):
    """Stream a consolidated preview without running the export gate."""
    source, transcript = official.read_bytes(), evidence.read_bytes()
    hashes = (digest(source), digest(transcript))
    if expected_hashes is not None and hashes != expected_hashes:
        raise ValueError("A subtitle input changed. Reopen it before generating proposals.")
    draft = Draft(source)
    transcript_cues = parse_srt(transcript.decode("utf-8-sig"))
    timed_evidence = review_evidence(evidence, transcript_cues, hashes[1])
    matched, unlinked = review_jobs(draft, timed_evidence, links, ignored_rows)
    jobs = [(f"official:{row}", row, cues) for row, cues in matched]
    jobs.extend((f"transcript:{row}", None, [cue]) for row, cue in unlinked)
    rows = {
        f"official:{row}": ProposedCue(
            f"official:{row}", cue.identifier, cue.start, cue.end, draft.texts[row], "Original"
        ) for row, cue in enumerate(draft.cues)
    }
    for key, row, _ in jobs:
        if row is not None:
            rows[key] = replace(rows[key], status="Queued")
    update(tuple(rows.values()))
    errors = 0
    next_identifier = max(int(cue.identifier) for cue in draft.cues) + 1

    def show_operation(key, row, operation):
        nonlocal next_identifier
        action = operation["action"]
        edited = action == "edit" and operation["text"] != draft.cue_text(operation["row"])
        draft.apply(operation)
        if edited:
            target = operation["row"]
            target_key = (f"official:{target}" if target < len(draft.cues)
                          else f"added:{target - len(draft.cues)}")
            rows[target_key] = replace(rows[target_key], text=operation["text"], status="Suggested")
        elif row is not None:
            rows[key] = replace(rows[key], status="Kept")
        if action == "insert":
            addition = draft.additions[-1]
            added_key = f"added:{len(draft.additions) - 1}"
            rows[added_key] = ProposedCue(
                added_key, str(next_identifier), addition.start, addition.end,
                addition.text, "Added",
            )
            next_identifier += 1

    workflow = build_workflow(
        client, request_decision, lambda job, decision: validate_decision(draft, job, decision),
        prepare=lambda job: prepare_proposal(draft, job),
    )
    for number, (key, row, cues) in enumerate(jobs, 1):
        progress(f"Generating subtitle proposals ({number}/{len(jobs)})…")
        job = (linked_job(draft, row, cues) if row is not None
               else nearby_job(draft, cues[0], ignored_rows=ignored_rows))
        try:
            operation = run_item(workflow, job)
        except (ValueError, RuntimeError) as error:
            errors += 1
            if row is not None and rows[key].status == "Queued":
                rows[key] = replace(rows[key], status="Original")
            if report_failure is not None:
                report_failure(key, str(error) or type(error).__name__)
        else:
            show_operation(key, row, operation)
        update(tuple(rows.values()))
    return errors


def refine_subtitles(official, evidence, links, *, client, progress, runs_dir=ROOT / "outputs",
                     expected_hashes=None):
    """Resume a batch against immutable source snapshots and export after the audit."""
    official = official.resolve()
    source = official.read_bytes()
    transcript = evidence.read_bytes()
    hashes = (digest(source), digest(transcript))
    if expected_hashes is not None and expected_hashes != hashes:
        raise ValueError("A subtitle input changed. Reopen it before refining.")
    draft = Draft(source)
    transcript_cues = parse_srt(transcript.decode("utf-8-sig"))
    if not transcript_cues:
        raise ValueError("The transcript has no cues.")
    timed_evidence = review_evidence(evidence, transcript_cues, hashes[1])
    identity = json.dumps(
        [RUN_VERSION, str(official), hashes, links, client.identity,
         digest(json.dumps(timed_evidence, ensure_ascii=False).encode())], sort_keys=True
    ).encode()
    run_dir = runs_dir / f"refine-{digest(identity)[:20]}"
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(run_dir / "run.lock"), timeout=0)
    try:
        with lock:
            return _run_batch(official, draft, transcript, transcript_cues, timed_evidence, links,
                              run_dir, progress, client)
    except Timeout as error:
        raise RuntimeError("This batch is already running in another window.") from error


def _run_batch(official, draft, transcript, transcript_cues, timed_evidence, links, run_dir, progress, client):
    state_path = run_dir / "state.json"
    evidence_path = run_dir / "evidence.srt"
    atomic_write(evidence_path, transcript)
    matched, unlinked = review_jobs(draft, timed_evidence, links)
    evidence_by_cue = {
        (cue.identifier, round(cue.start * 1000), round(cue.end * 1000), " ".join(cue.text.split())): payload
        for cue, payload in zip(transcript_cues, timed_evidence)
    }
    decisions = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {}
    for operation in decisions.values():
        draft.apply(operation)
    def make_workflow(validate_change=None):
        def validate(job, decision):
            operation = validate_decision(draft, job, decision)
            if validate_change is not None and operation["action"] != "exclude":
                validate_change(operation)
            return operation

        return build_workflow(client, request_decision, validate, prepare=lambda job: prepare_proposal(draft, job))

    workflow = make_workflow()

    def decide(job, key, item_workflow):
        try:
            operation = run_item(item_workflow, job)
        except (ValueError, RuntimeError) as error:
            raise RuntimeError(f"{key} is still pending. {error}") from error
        draft.apply(operation)
        decisions[key] = operation
        write_json(state_path, decisions)

    total = len(matched) + len(unlinked)
    for number, (row, cues) in enumerate(matched, 1):
        if (key := f"linked:{row}") not in decisions:
            progress(f"Reviewing linked cue {draft.cues[row].identifier} ({number}/{total})…")
            decide(linked_job(draft, row, cues), key, workflow)
    for number, (row, cue) in enumerate(unlinked, len(matched) + 1):
        if (key := f"unlinked:{row}") not in decisions:
            progress(f"Reviewing unlinked transcript cue {transcript_cues[row].identifier} ({number}/{total})…")
            decide(nearby_job(draft, cue), key, workflow)

    while True:
        pending = [candidate for candidate in audit_draft(draft, evidence_path, run_dir, decisions)
                   if candidate["status"] == "pending"]
        if not pending:
            break
        candidate = pending[0]
        key = f"audit:{candidate['id']}"
        unresolved = {item["id"] for item in pending}
        span = candidate["evidence_only_spans"][0]
        progress(f"Checking transcript coverage ({len(pending)} spans pending)…")

        def verify(operation):
            old_texts, old_additions = draft.texts.copy(), draft.additions.copy()
            try:
                draft.apply(operation)
                after = {item["id"] for item in audit_draft(draft, evidence_path, run_dir, decisions)
                         if item["status"] == "pending"}
            finally:
                draft.texts, draft.additions = old_texts, old_additions
            if candidate["id"] in after or after - unresolved:
                raise ValueError("The edit must resolve the requested span without losing other evidence.")

        start, end, text = candidate["start"], candidate["end"], candidate["evidence_text"]
        cue = evidence_by_cue.get(
            (candidate["evidence_cue"], round(start * 1000), round(end * 1000), " ".join(text.split())),
            {"start": start, "end": end, "text": text},
        )
        decide(nearby_job(draft, cue, span=span), key, make_workflow(verify))
    progress("Validating and exporting the refined SRT…")
    audit_draft(draft, evidence_path, run_dir, decisions, require_complete=True)
    if digest(official.read_bytes()) != draft.source_hash:
        raise ValueError("The original SRT changed during refinement. Reopen it before exporting.")
    return choose_output(official, draft.render())
