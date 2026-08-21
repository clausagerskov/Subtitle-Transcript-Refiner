---
name: subtitle-transcript-refiner
description: Refine existing SRT subtitles against their source video or audio, restoring omitted or simplified speech while preserving official cue timing, line structure, speaker colors, and markup. Use for evidence-based subtitle correction, not for generating unrelated subtitles from scratch.
---

# Subtitle Transcript Refiner

Improve an official subtitle track toward verbatim closed captions. Treat the official SRT as the formatting and speaker-attribution authority; treat transcription and audio as evidence for the spoken words.

## Required inputs

Locate the official `.srt`, matching media, and the scratch-built transcription project containing `transcription_utils.py`. Never overwrite the official subtitle file. Write a sibling working file such as `<name>.refined.srt` unless the user specifies another destination.

Before editing SRT content, read [references/srt-preservation.md](references/srt-preservation.md). For an episode-scale review or transcription command selection, also read [references/review-workflow.md](references/review-workflow.md).

Before an expensive episode-scale run, complete the output, speaker-reference, and visible-progress preflight in the review workflow. Keep long-running stages observable and never present process liveness as measured progress.

Pass an explicit Whisper language and use the language-specific closed-caption initial prompt `<English language name> [CC]`, such as `Danish [CC]` for `da`. The CLI derives this prompt by default; if invoking transcription through another path, set it explicitly. Do not replace it with a generic `Language [CC]` literal.

For a complete refinement, generate the full requested range once with the primary `UVR -> MelBand -> VAD -> Whisper` chain (`--separate both`). "Run every stage" means every stage in that chain, not full-range runs of every separation mode. Use `uvr`, `none`, or adjusted VAD parameters only for short padded windows where the primary evidence is missing, damaged, or contradictory. Keep VAD enabled during refinement diagnostics; do not use `--no-vad`.

## Review loop

1. Inspect a coherent group of roughly 2–6 adjacent cues with `scripts/inspect_srt.py`. Use padding around its reported window so words cut by cue boundaries remain audible.
2. Obtain transcription evidence for the window. Prefer an already-generated transcript or vocal stem. Generate episode-sized or multi-minute evidence batches instead of reloading Whisper and rerunning separation for every cue.
3. Compare the official wording, ASR wording, neighboring cues, and speaker formatting. Restore audible omissions, repetitions, self-corrections, names, and grammatical endings. Remove no official wording unless the audio contradicts it.
4. Preserve cue numbers, timestamps, ordering, line breaks, and style/color ownership by default. Redistribute words across adjacent cues only when needed for accurate sentence continuity and without assigning them to the wrong styled speaker.
5. Apply high-confidence corrections to the working copy. For uncertain words, retry only the disputed section with a padded window, a diagnostic source variant (`none` or `uvr`), adjusted VAD parameters, or a useful prompt. Keep VAD active and follow the trigger, parameter, acceptance, and stopping criteria in the review workflow; do not tune it by intuition alone. Do not rerun an entire requested range merely to investigate isolated cues. If ambiguity remains, leave the official text intact and record the cue for human review. Never omit clearly audible dialogue solely because its speaker is unknown. When the official SRT uses colors or explicit speaker labels, retain unresolved added dialogue without color and prefix it `(unknown speaker)`; when the official SRT does not label speakers, add it as ordinary unlabeled text without the prefix.
6. Reparse the edited file with `scripts/inspect_srt.py` and check the changed cue group before continuing.
7. Before declaring the refinement complete, run `scripts/semantic_audit.py` across the entire requested range. Every evidence-only word span must either be restored in the refined SRT or explicitly excluded in the audit with a specific evidence-based reason. A claimed restoration is not a valid disposition: restored words must disappear from a fresh audit. Rerun the audit after the last edit and require zero pending candidates. Structural SRT validation alone is not completion.

Do not paste raw Whisper segmentation over the official SRT. Do not infer dialogue from plot context alone. Report the output path, cue range reviewed, material uncertainties, and which transcription source supported the edits.
