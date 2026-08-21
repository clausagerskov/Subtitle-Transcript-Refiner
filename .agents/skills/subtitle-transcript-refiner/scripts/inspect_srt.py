"""Inspect a bounded group of SRT cues without altering their formatting."""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path


TIMESTAMP = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})(?P<settings>.*)$"
)


@dataclass(frozen=True)
class Cue:
    identifier: str
    start: float
    end: float
    timestamp_line: str
    text_lines: list[str]


def timestamp_seconds(value: str) -> float:
    hours, minutes, remainder = value.split(":")
    seconds, milliseconds = remainder.split(",")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(milliseconds) / 1000
    )


def display_timestamp(seconds: float) -> str:
    milliseconds = round(max(0.0, seconds) * 1000)
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    whole_seconds, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02}.{milliseconds:03}"


def parse_srt(path: Path) -> list[Cue]:
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip()) if text.strip() else []
    cues: list[Cue] = []
    for position, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 2:
            raise ValueError(f"Malformed cue block {position}: fewer than two lines")
        match = TIMESTAMP.match(lines[1])
        if match is None:
            raise ValueError(f"Malformed timestamp in cue {lines[0]!r}: {lines[1]!r}")
        cues.append(
            Cue(
                identifier=lines[0],
                start=timestamp_seconds(match.group("start")),
                end=timestamp_seconds(match.group("end")),
                timestamp_line=lines[1],
                text_lines=lines[2:],
            )
        )
    return cues


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("srt", type=Path, help="official or working SRT file")
    parser.add_argument("--start-cue", type=int, default=1, help="first cue identifier")
    parser.add_argument("--count", type=int, default=4, help="number of cues to inspect")
    parser.add_argument("--padding", type=float, default=2.0, help="evidence padding in seconds")
    parser.add_argument(
        "--evidence",
        type=Path,
        help="optional ASR SRT whose overlapping cues should be displayed",
    )
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.count <= 0 or args.padding < 0:
        raise ValueError("--count must be positive and --padding must not be negative")
    cues = parse_srt(args.srt)
    first = next(
        (index for index, cue in enumerate(cues) if cue.identifier == str(args.start_cue)),
        None,
    )
    if first is None:
        raise ValueError(f"Cue {args.start_cue} was not found")
    selected = cues[first : first + args.count]
    payload = {
        "source": str(args.srt.resolve()),
        "window": {
            "start": max(0.0, selected[0].start - args.padding),
            "end": selected[-1].end + args.padding,
        },
        "cues": [asdict(cue) for cue in selected],
    }
    evidence: list[Cue] = []
    if args.evidence is not None:
        evidence = [
            cue
            for cue in parse_srt(args.evidence)
            if cue.end >= payload["window"]["start"]
            and cue.start <= payload["window"]["end"]
        ]
        payload["evidence_source"] = str(args.evidence.resolve())
        payload["evidence_cues"] = [asdict(cue) for cue in evidence]
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    window = payload["window"]
    print(
        "Evidence window: "
        f"{display_timestamp(window['start'])} --> {display_timestamp(window['end'])}"
    )
    for cue in selected:
        print()
        print(cue.identifier)
        print(cue.timestamp_line)
        print("\n".join(cue.text_lines))
    if args.evidence is not None:
        print("\n--- TRANSCRIPTION EVIDENCE ---")
        for cue in evidence:
            print()
            print(cue.timestamp_line)
            print("\n".join(cue.text_lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
