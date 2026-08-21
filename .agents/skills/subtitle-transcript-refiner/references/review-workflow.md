# Episode review workflow

## Build evidence efficiently

The project is a scratch implementation, not upstream Whisper-WebUI. Run commands from the project containing `transcription_utils.py`.

Use `transcribe.ipynb` for manual experiments and stem inspection. Use `transcription_utils.py` for repeatable runs. For example:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py "episode.mp4" --start 00:00 --end 10:00 --language pl --separate both --vad-threshold 0.25 -o evidence-0000-1000.srt
```

Create evidence in multi-minute batches and reuse it for many official cues. A per-cue CLI loop is wasteful because it repeatedly extracts audio, separates stems, and loads the Whisper model.

For a disputed window, compare variants only as needed:

- `--separate both` is the normal dialogue-focused evidence source.
- `--separate uvr` may retain speech damaged by a second separation stage.
- `--separate none` helps when separation removes quiet speech or consonants.
- Lower `--vad-threshold` cautiously when real quiet speech is omitted.
- `--no-vad` is a last diagnostic option because music and silence can trigger hallucinations.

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
and runner-up-margin thresholds. Rejected attributions are retained without color
and prefixed `(unknown speaker)`; an accepted official-default speaker remains
plain and unprefixed. During refinement, preserve a clear official speaker style
instead of replacing it with the unknown marker. Use the marker for clearly audible
dialogue missing from the official subtitles when its speaker remains unresolved.
Never use this mode to override a clear official speaker assignment without audio
review.
