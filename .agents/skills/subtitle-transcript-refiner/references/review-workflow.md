# Episode review workflow

## Run

1. Strictly parse the entire official SRT before media work; reject malformed or non-SRT input.
2. Create a fresh writable run directory. Use its single `source-audio.mp3` cache for the primary pass and every diagnostic; stop if any later command extracts the full media again.
3. Check speaker-label eligibility. Do not enable attribution without two eligible episode-local labels.
4. On a new environment, smoke-test a short range. Run long jobs unbuffered in a PTY and report only emitted progress.

Generate the requested range once with explicit language and `--separate both`:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py "episode.mp4" `
  --audio-cache "$runDir\source-audio.mp3" --start 00:00 --end 10:00 `
  --language pl --separate both --vad-threshold 0.25 -o "$runDir\evidence.srt"
```

The CLI derives the language-specific `<English name> [CC]` prompt. Reuse this evidence in multi-minute batches; do not transcribe per cue or run routine full-range variants.

## Review

Keep a cursor at the first unreviewed official cue in the requested range:

1. Select that cue and the next 1–5 contiguous cues. End at a sentence or speaker-turn boundary when practical; never skip a cue.
2. Inspect the group with at least two seconds of context on both sides and all evidence cues that overlap that padded window. Use padding only for context; review boundary-spanning speech with the group where it begins.
3. Compare the complete spoken sequence, not cue text in isolation. Decide every evidence phrase in the interval, including phrases with no official counterpart: restore it when supported or reject it.
4. Apply the decisions while preserving official timing, ordering, line structure, and styling, then validate the edited group.
5. Mark the group's last cue as reviewed and move the cursor to the next cue. The same agent completes every group; nothing is handed to a later reviewer.

Primary ASR is sufficient when added wording fits the timing and stable surrounding anchors. The evidence SRT has no ASR confidence scores or raw VAD decisions; speaker-attribution confidence is separate and affects styling only.

## Check questionable evidence

Questionable signals include a direct contradiction, malformed or implausible ASR, disputed names or numbers, or unstable anchors. These identify a span to check, not whether VAD, separation, or Whisper caused it.

Rerun the smallest window with at least two seconds of padding, reusing current-run cache/stems and keeping VAD enabled. Change one variable per comparison: a small VAD adjustment, or one source variant (`uvr` or `none`). Do not describe a better result as proof of the underlying cause.

Accept a variant only when it produces plausible wording and timing, preserves nearby anchors, and introduces no repetition or obvious non-speech text. Limit each window to two VAD variants and one source variant. Otherwise retain the official wording or reject the evidence-only addition and continue.

## Complete

Run the semantic audit over the full range. Restore supported candidates so they disappear on rerun; mark unsupported or contradicted candidates `excluded`. Continue through the queue until this succeeds:

```powershell
.\.venv\Scripts\python.exe ".agents\skills\subtitle-transcript-refiner\scripts\semantic_audit.py" `
  "refined.srt" "$runDir\evidence.srt" --start 00:00:00 --end 00:10:00 `
  --output "$runDir\semantic-audit.json" --require-complete
```

Completion requires zero pending candidates and valid structure, timing, markup, and speaker ownership. Keep all evidence and audit artifacts internal. Do not create a review report; the refined SRT is the only user-facing deliverable.
