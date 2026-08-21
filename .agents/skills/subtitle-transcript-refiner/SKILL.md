---
name: subtitle-transcript-refiner
description: Refine existing SRT subtitles against their source video or audio, restoring omitted or simplified speech while preserving official cue timing, line structure, speaker colors, and markup. Use for evidence-based subtitle correction, not for generating unrelated subtitles from scratch.
---

# Subtitle Transcript Refiner

Improve an official subtitle track toward verbatim closed captions. Treat the official SRT as the formatting and speaker-attribution authority; treat transcription and audio as evidence for the spoken words.

## Required inputs

Locate the official `.srt`, matching media, and the scratch-built transcription project containing `transcription_utils.py`. Never overwrite the official subtitle file. Write a sibling working file such as `<name>.refined.srt` unless the user specifies another destination.

The official input must be a structurally valid SRT before this workflow starts. Run the SRT parser during preflight; it must successfully parse every cue with an identifier and `HH:MM:SS,mmm --> HH:MM:SS,mmm` timestamp line. An extension of `.srt` is not sufficient. If the file is TTML/XML, WebVTT, ASS/SSA, or malformed SRT, stop before extraction, separation, Whisper, speaker attribution, editing, or semantic audit. Report the format mismatch and ask the user for a valid SRT; do not convert another subtitle format and continue under this skill.

Before editing SRT content, read [references/srt-preservation.md](references/srt-preservation.md). For an episode-scale review or transcription command selection, also read [references/review-workflow.md](references/review-workflow.md).

Before an expensive episode-scale run, complete the output, speaker-reference, and visible-progress preflight in the review workflow. Keep long-running stages observable and never present process liveness as measured progress.

Keep JSON reports as on-disk machine state. Do not print or load complete speaker-prediction or semantic-audit reports into model context; use their summary fields and inspect only the candidates or time window currently under review.

Pass an explicit Whisper language and use the language-specific closed-caption initial prompt `<English language name> [CC]`, such as `Danish [CC]` for `da`. The CLI derives this prompt by default; if invoking transcription through another path, set it explicitly. Do not replace it with a generic `Language [CC]` literal.

For a complete refinement, generate the full requested range once with the primary `UVR -> MelBand -> VAD -> Whisper` chain (`--separate both`). "Run every stage" means every stage in that chain, not full-range runs of every separation mode. Use `uvr`, `none`, or adjusted VAD parameters only for short padded windows where the primary evidence is missing, damaged, or contradictory. Keep VAD enabled during refinement diagnostics; do not use `--no-vad`.

Create one extracted-audio cache inside the fresh isolated run directory by passing `--audio-cache <run-dir>/source-audio.mp3` to the primary command. Every bounded diagnostic in that run must pass the same cache path and receive the verified-reuse log message. If a diagnostic starts another full-media extraction, stop it immediately. Freshness prohibits caches from earlier run directories; it does not permit duplicate extraction inside the current run.

Run/output directories contain media artifacts, evidence, reports, and subtitle deliverables only. Do not create ad hoc Python, PowerShell, notebook, or other executable helpers there. Use the versioned repository CLI and skill scripts. Missing reusable behavior must be implemented in a maintained repository utility with tests before it is used. Never automate semantic-audit exclusions in bulk or create a helper whose purpose is to force the completeness gate to zero; review each candidate individually.

Treat coherent primary-ASR wording as audio-derived support, not as an unresolved claim that always requires separate listening or another transcript. Restore a primary-evidence span when it plausibly fits its duration and dialogue position, retains stable neighboring anchor words, and adds rather than materially contradicts the official wording. Ordinary fillers, repetitions, false starts, clause words, or complete intervening utterances meet this standard without a diagnostic retry. Punctuation, capitalization, number spelling, and `(unknown speaker)` metadata are not textual ambiguities.

The generated evidence SRT contains text and timestamps, not ASR confidence scores or raw VAD decisions. Base lexical judgments on wording, timing, neighboring anchors, official cues, and controlled short-window comparisons. Do not claim that VAD, separation, or Whisper caused an error unless separate evidence establishes that cause. Speaker-attribution confidence in the speaker report is unrelated to ASR wording confidence.

Escalate a span as questionable only for a concrete signal: direct lexical contradiction with the official text; truncation, a nonword, or a repetition loop; implausible words-per-second or placement in apparent music, noise, or silence; overlapping voices or audible/separation damage; a disputed name, number, or unusual term; or unstable surrounding anchors across available evidence. Use the bounded diagnostic rules in the review workflow for those spans. Unknown speaker attribution affects styling only and must never block textual restoration.

## Review loop

1. Inspect a coherent group of roughly 2–6 adjacent cues with `scripts/inspect_srt.py`. Use padding around its reported window so words cut by cue boundaries remain audible.
2. Obtain transcription evidence for the window. Prefer an already-generated transcript or vocal stem. Generate episode-sized or multi-minute evidence batches instead of reloading Whisper and rerunning separation for every cue.
3. Compare the official wording, ASR wording, neighboring cues, and speaker formatting. Restore coherent primary-evidence omissions, repetitions, self-corrections, complete intervening utterances, names, and grammatical endings. Primary ASR is already audio-derived support; reserve another transcript or direct listening for spans with a concrete questionable signal. Remove no official wording unless the audio contradicts it.
4. Preserve cue numbers, timestamps, ordering, line breaks, and style/color ownership by default. Redistribute words across adjacent cues only when needed for accurate sentence continuity and without assigning them to the wrong styled speaker.
5. Apply supported corrections to the working copy. For words with a concrete questionable signal, compare only the disputed padded window under a bounded VAD or source variant. Treat variants as experiments, not root-cause diagnoses, and follow the review workflow's acceptance and stopping rules. Do not rerun an entire requested range merely to investigate isolated cues. If ambiguity remains, make the conservative final decision yourself: retain official wording or decline an unsupported evidence-only addition, then continue. Do not defer a cue or leave an audit candidate pending. Never omit clearly supported dialogue solely because its speaker is unknown. When the official SRT uses colors or explicit speaker labels, first inherit a defensible style from the temporally overlapping official cue or dialogue turn; only genuinely new dialogue whose speaker remains unresolved stays uncolored and receives `(unknown speaker)`. When the official SRT does not label speakers, add it as ordinary unlabeled text without the prefix.
6. Reparse the edited file with `scripts/inspect_srt.py` and check the changed cue group before continuing.
7. Before declaring the refinement complete, run `scripts/semantic_audit.py` across the entire requested range. Restore supported evidence-only spans; mark unsupported or contradicted spans `excluded`. A claimed restoration is not a disposition: restored words must disappear from a fresh audit. Rerun after the last edit and require zero pending candidates. Structural SRT validation alone is not completion.

Audit volume is workload, not a blocker. Process a large candidate queue in bounded cue groups and continue automatically until the final `--require-complete` audit succeeds. Never stop, request confirmation, or return a final response merely because many actionable candidates remain. A span still ambiguous after bounded diagnostics receives a conservative exclusion. Stop only for a genuinely missing input or an infrastructure failure after reasonable retries.

Do not paste raw Whisper segmentation over the official SRT. Do not infer dialogue from plot context alone. The refined SRT is the only user-facing deliverable. Keep evidence, diagnostics, speaker data, and semantic-audit state internal; do not create or present a review report. On successful completion, return only the refined SRT path.
