# Episode review workflow

## Preflight and visible progress

Before launching separation or Whisper:

1. Resolve the media, official SRT, output path, requested time range, and explicit Whisper language. Confirm the derived initial prompt uses the actual English language name followed by `[CC]`, such as `Danish [CC]` for `da`; never pass the literal placeholder `Language [CC]`. Probe the media and count the official cues in scope.
2. Create a new isolated run directory, verify it is writable, and make shell setup fail fast. In PowerShell, set `$ErrorActionPreference = 'Stop'` so a failed directory or copy operation cannot fall through into an expensive command.
3. Inspect the official SRT's speaker/color profile. Record separately whether it has any speaker-label convention and whether it has at least two eligible episode-local labels for attribution. If attribution prerequisites are absent, omit `--speaker-reference-srt`, write an explicit unavailable diagnostic, preserve official styling, and never force a prediction. An unlabeled official track also means unresolved added dialogue remains unlabeled rather than receiving `(unknown speaker)`.
4. When an agent launches a command whose separator or decoder uses a carriage-return progress bar, use an interactive PTY and unbuffered Python (`$env:PYTHONUNBUFFERED = '1'` in PowerShell). On a new or changed environment, first run a short representative smoke test and confirm that actual chunk or percentage updates are visible.

Relay progress from the command itself: current stage, chunk count or percentage, and any emitted ETA. A live process, elapsed time, CPU usage, or memory usage can show only that work may still be occurring; label such observations as inference and never translate them into a claimed percentage. If a long command has no observable progress, diagnose the invocation promptly and relaunch it correctly instead of repeatedly polling a silent session.

Fresh evidence means that the run must not consume artifacts from an earlier run. Evidence and stems produced within the current isolated run may be reused across the cue-by-cue comparison; freshness does not require rerunning separation for every cue.

## Build evidence efficiently

Run commands from the project containing `transcription_utils.py`.

Use `transcribe.ipynb` for manual experiments and stem inspection. Use `transcription_utils.py` for repeatable runs. For example:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py "episode.mp4" --start 00:00 --end 10:00 --language pl --separate both --vad-threshold 0.25 -o evidence-0000-1000.srt
```

This single `--separate both` run is the normal full-range evidence pass: UVR, then MelBand on the UVR vocals stem, then VAD and Whisper. A request to run all stages or the full feature set does not request additional full-range `uvr`, `melband`, `none`, lower-VAD, or no-VAD passes.

With an explicit `--language`, `transcription_utils.py` derives `<English language name> [CC]` as Whisper's initial prompt. For example, `--language pl` uses `Polish [CC]` and `--language da` uses `Danish [CC]`. Supply `--initial-prompt` only to intentionally override that default; an explicitly empty value disables it.

Create primary evidence in multi-minute batches and reuse it for many official cues. A per-cue CLI loop is wasteful because it repeatedly extracts audio, separates stems, and loads the Whisper model. Likewise, do not routinely transcribe the complete requested range under multiple separation configurations.

Only after the primary evidence exposes a concrete ambiguity, generate the minimum short padded diagnostic window needed to resolve it:

- `--separate uvr` may retain speech damaged by a second separation stage.
- `--separate none` helps when separation removes quiet speech or consonants.
- Lower `--vad-threshold` cautiously when real quiet speech is omitted.
- `--no-vad` is a last diagnostic option because music and silence can trigger hallucinations.

Escalate from the primary evidence cue by cue. Use a full-range alternative only when the primary pass shows a widespread, documented failure that cannot reasonably be diagnosed in bounded windows; record that justification in the review report.

Keep evidence timestamps on the original media timeline. When a batch begins before the first official cue, add a few seconds of padding but compare only dialogue within the target cue group.

## Work in bounded groups

Inspect an official group with:

```powershell
.\.venv\Scripts\python.exe ".agents\skills\subtitle-transcript-refiner\scripts\inspect_srt.py" "official.srt" --start-cue 41 --count 4 --padding 2
```

When batch transcription evidence already exists, display the overlapping ASR cues beside the official group:

```powershell
.\.venv\Scripts\python.exe ".agents\skills\subtitle-transcript-refiner\scripts\inspect_srt.py" "official.srt" --start-cue 41 --count 4 --padding 2 --evidence "evidence.srt"
```

Advance through cue groups in order. Prefer boundaries at dialogue turns, sentence ends, scene cuts, or silence instead of rigidly editing one line at a time. Maintain a short review log containing the cue range, evidence range/source, corrections made, and unresolved words.

## Confidence handling

- High confidence: official text and audio context make the restored wording clear; edit it.
- Medium confidence: ASR variants differ but one matches audible phonetics and context; compare another source or a larger window before editing.
- Low confidence: overlap, noise, or inaudibility prevents a defensible choice; keep the official text and flag it.

After each batch, validate the working SRT and inspect the exact edited cues. Periodically open the subtitle over the video to catch style ownership, line-break, and timing regressions that text comparison cannot reveal.

## Experimental speaker attribution

When the official colors are consistent within an episode, add
`--speaker-reference-srt official.srt` to color ASR evidence using episode-local
voice references. The mode excludes mixed-color cues, time-overlapping cues,
short samples, and all-uppercase captions from enrollment. It writes leave-one-out
validation and per-segment confidence to `<output>.speakers.json`.

Use attributed colors only when the prediction is accepted by both KNN confidence
and runner-up-margin thresholds. When the official track establishes a speaker-label
convention, rejected attributions are retained without color and prefixed
`(unknown speaker)`; an accepted official-default speaker remains plain and
unprefixed. During refinement, preserve a clear official speaker style instead of
replacing it with the unknown marker. Use the marker for clearly audible dialogue
missing from a speaker-labeled official track when its speaker remains unresolved.
If the official track does not label speakers at all, retain added dialogue as plain
unlabeled text and do not introduce `(unknown speaker)`. Never use this mode to
override a clear official speaker assignment without audio review.
