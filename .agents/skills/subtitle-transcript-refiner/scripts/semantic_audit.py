"""Find transcription-evidence words not accounted for in a refined SRT."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path


TIMESTAMP = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})(?:.*)$"
)
TAG = re.compile(r"<[^>]+>|\{\\[^}]+\}")
WORD = re.compile(r"[^\W_]+(?:[\'\u2019-][^\W_]+)*", re.UNICODE)


@dataclass(frozen=True)
class Cue:
    identifier: str
    start: float
    end: float
    text: str


def timestamp_seconds(value: str) -> float:
    hours, minutes, remainder = value.replace(",", ".").split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(remainder)


def parse_time(value: str) -> float:
    parts = value.replace(",", ".").split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
    elif len(parts) == 2:
        hours, minutes, seconds = "0", parts[0], parts[1]
    else:
        hours, minutes, seconds = "0", "0", parts[0]
    result = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if result < 0:
        raise argparse.ArgumentTypeError("time must not be negative")
    return result


def parse_srt(path: Path) -> list[Cue]:
    content = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", content.strip()) if content.strip() else []
    cues: list[Cue] = []
    for position, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 2:
            raise ValueError(f"Malformed cue block {position} in {path}")
        match = TIMESTAMP.match(lines[1])
        if match is None:
            raise ValueError(f"Malformed timestamp in cue {lines[0]!r}: {lines[1]!r}")
        cues.append(
            Cue(
                identifier=lines[0],
                start=timestamp_seconds(match.group("start")),
                end=timestamp_seconds(match.group("end")),
                text=" ".join(lines[2:]),
            )
        )
    return cues


def tokens(text: str) -> list[str]:
    plain = TAG.sub(" ", text)
    return [match.group(0).casefold().replace("\u2019", "'") for match in WORD.finditer(plain)]


def missing_spans(evidence: list[str], refined: list[str]) -> list[str]:
    matcher = SequenceMatcher(a=evidence, b=refined, autojunk=False)
    spans: list[str] = []
    for operation, first, last, _, _ in matcher.get_opcodes():
        if operation in {"delete", "replace"} and first != last:
            spans.append(" ".join(evidence[first:last]))
    return spans


def candidate_id(cue: Cue, spans: list[str]) -> str:
    key = f"{cue.identifier}|{cue.start:.3f}|{cue.end:.3f}|{'|'.join(spans)}"
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def load_existing(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {candidate["id"]: candidate for candidate in payload.get("candidates", [])}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("refined", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--start", type=parse_time, default=0.0)
    parser.add_argument("--end", type=parse_time)
    parser.add_argument("--padding", type=float, default=0.35)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="exit nonzero while any candidate lacks an exclusion reason",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.padding < 0:
        raise ValueError("--padding must not be negative")
    if args.end is not None and args.end <= args.start:
        raise ValueError("--end must be greater than --start")

    refined = parse_srt(args.refined)
    evidence = parse_srt(args.evidence)
    existing = load_existing(args.output)
    candidates: list[dict[str, object]] = []

    for evidence_cue in evidence:
        if evidence_cue.end < args.start:
            continue
        if args.end is not None and evidence_cue.start >= args.end:
            continue
        overlaps = [
            cue
            for cue in refined
            if cue.end >= evidence_cue.start - args.padding
            and cue.start <= evidence_cue.end + args.padding
        ]
        refined_text = " ".join(cue.text for cue in overlaps)
        spans = missing_spans(tokens(evidence_cue.text), tokens(refined_text))
        if not spans:
            continue
        identifier = candidate_id(evidence_cue, spans)
        prior = existing.get(identifier, {})
        status = prior.get("status", "pending")
        reason = prior.get("reason", "")
        if status not in {"pending", "excluded"}:
            status, reason = "pending", ""
        candidates.append(
            {
                "id": identifier,
                "evidence_cue": evidence_cue.identifier,
                "start": evidence_cue.start,
                "end": evidence_cue.end,
                "evidence_text": evidence_cue.text,
                "refined_cues": [cue.identifier for cue in overlaps],
                "refined_text": refined_text,
                "evidence_only_spans": spans,
                "status": status,
                "reason": reason,
            }
        )

    pending = [candidate for candidate in candidates if candidate["status"] == "pending"]
    invalid_exclusions = [
        candidate
        for candidate in candidates
        if candidate["status"] == "excluded" and not str(candidate["reason"]).strip()
    ]
    payload = {
        "refined": str(args.refined.resolve()),
        "evidence": str(args.evidence.resolve()),
        "range": {"start": args.start, "end": args.end},
        "candidate_count": len(candidates),
        "pending_count": len(pending),
        "excluded_count": len(candidates) - len(pending),
        "invalid_exclusion_count": len(invalid_exclusions),
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"Semantic audit: {len(candidates)} candidates, "
        f"{len(pending)} pending, {len(invalid_exclusions)} invalid exclusions"
    )
    print(f"Report: {args.output.resolve()}")
    if args.require_complete and (pending or invalid_exclusions):
        print("Semantic completeness gate failed.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
