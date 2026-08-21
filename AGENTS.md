# Project identity

This repository is a transcription and subtitle-refinement project. 

# Architecture

- `transcription_utils.py` is the reusable implementation and command-line entry point. Put production behavior here, expose reusable functions, and keep the CLI functional.
- `transcribe.ipynb` is a thin manual runner for experimentation and inspection. It should import and reload `transcription_utils`; do not duplicate transcription, separation, timestamp, or SRT logic in notebook cells.
- `test_transcription_utils.py` contains fast unit and regression tests. Add tests for parsing, timestamp alignment, stem selection, and orchestration bugs.
- `.agents/skills/subtitle-transcript-refiner/` is the versioned repository skill that drives official-subtitle refinement. Keep any separately installed personal copy synchronized after changes.
- `models/`, generated audio stems, extracted media, and generated subtitles are runtime artifacts rather than source code.

# Development workflow

Run tests with:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_transcription_utils.py
```

Inspect CLI changes with:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py --help
```

For meaningful audio-pipeline changes, supplement mocked tests with a short real-media smoke test. Avoid rerunning expensive separation stages when existing stems can establish the same invariant.

For agent-driven, long-running audio jobs, keep progress observable. Launch commands that use tqdm or another carriage-return progress display in an interactive PTY and run Python unbuffered (for PowerShell, set `$env:PYTHONUNBUFFERED = '1'`). Relay progress emitted by the process, such as chunk counts, percentages, and stage transitions. Clearly label process-liveness checks as inference; a running process or increasing CPU time does not establish how far a stage has progressed. If a new environment produces no visible progress, stop before committing to an episode-scale run and verify the invocation with a short smoke test.

Before starting expensive work, create and verify the isolated output directory, enable fail-fast shell behavior (for PowerShell, `$ErrorActionPreference = 'Stop'`), and complete cheap input, language, media-range, and speaker-reference preflight checks. Do not allow a failed setup command to fall through into separation or transcription.

# Transcription invariants

- Partial transcription must process only the requested audio range while returning SRT timestamps aligned to the original media timeline.
- Chained source separation must pass the vocals stem from one stage into the next. Classify the final separator-added stem label; an earlier `(Vocals)` substring in a chained filename is not sufficient.
- Long-form decoding and refinement diagnostics should retain VAD and anti-hallucination controls. The evidence SRT exposes text and timestamps, not ASR confidence scores or raw VAD decisions, so do not infer whether VAD, separation, or Whisper caused an error. For questionable spans, use the controlled short-window comparisons, acceptance checks, and stopping rule in the subtitle-refiner review workflow instead of tuning parameters ad hoc or disabling VAD.
- A fresh isolated refinement run must extract the full source media at most once. Pass one run-local `--audio-cache` path to the primary command and every diagnostic; stop immediately if a later command starts another full-media extraction instead of logging verified cache reuse. Never reuse a cache from an earlier run directory.
- Do not create ad hoc executable scripts or notebooks in runtime/output directories. If the workflow lacks reusable behavior, implement it as a maintained repository utility with tests before using it. Never bulk-generate semantic-audit exclusions or automate statuses merely to force the completeness gate to pass; review each candidate individually.
- With an explicit Whisper language, derive the default initial prompt as `<English language name> [CC]` (for example, `da` becomes `Danish [CC]`) to bias evidence toward verbatim closed-caption transcription. Preserve `--initial-prompt` as an explicit override, including an empty override that disables the derived prompt. Automatic language detection has no derived prompt.
- Experimental speaker attribution is opt-in. Enroll only from single-speaker, non-overlapping official cues and retain confidence rejection; never force a color assignment below threshold. Retain clearly audible dialogue even when its speaker is unresolved. If the official SRT uses colors or explicit speaker labels, leave unresolved added dialogue uncolored and mark it `(unknown speaker)`; if the official SRT has no speaker-label convention, add the dialogue as ordinary unlabeled text without that prefix.
- Treat coherent primary-ASR wording as audio-derived support. Restore plausible additive spans with stable surrounding anchors without demanding a second transcript or separate listening pass. Escalate only concrete questionable signals: direct lexical contradiction, truncation/nonwords/repetition loops, acoustically implausible timing or non-dialogue placement, overlap or separation damage, disputed names/numbers/unusual terms, or unstable anchors. Punctuation, capitalization, number spelling, and `(unknown speaker)` attribution are not questionable-wording signals.
- Speaker confidence affects styling, not whether supported words are retained. Ignore `(unknown speaker)` during lexical decisions; inherit a temporally overlapping official cue's established styling when dialogue ownership is defensible, and use the unknown marker only for genuinely new dialogue whose speaker remains unresolved.
- The CLI must work for local media and supported YouTube URLs. Manual notebook behavior should match the CLI defaults unless the notebook clearly exposes an experimental override.

# Subtitle-refinement goal

The intended higher-level workflow starts with an official subtitle file and improves its textual fidelity using media transcription. Preserve the official file's cue timing, ordering, line breaks, speaker/color markup, and other presentation metadata by default. Correct omissions, simplifications, and recognition errors only when supported by audio/transcription evidence. Do not replace curated formatting with raw Whisper segmentation unless explicitly requested.

Treat ASR as evidence, not ground truth. Review ambiguous dialogue in small padded windows and compare available source variants when needed. After the bounded check, make a conservative final disposition yourself instead of inventing words or deferring the decision to another reviewer.

Completion requires a full-range semantic audit after the final edits. Compare every transcription-evidence cue with the temporally overlapping refined cues and surface every evidence-only word span. Restore supported omissions; mark unsupported or contradicted evidence `excluded`. Do not accept `restored` as a manual disposition—restored text must disappear from a fresh audit. A refinement is incomplete while any semantic-audit candidate remains pending, even when SRT structural validation passes.

Semantic-audit volume is workload, not a blocker. Review large queues continuously in bounded cue groups and continue until `--require-complete` reports zero pending candidates. Never stop, ask whether to proceed, or return a final response merely because many actionable candidates remain. A span still ambiguous after bounded diagnostics receives a conservative exclusion. Only a missing required input or an infrastructure failure after reasonable retries can block completion.

The refined SRT is the only user-facing deliverable. Keep evidence, diagnostics, speaker data, and semantic-audit state internal. Do not create or present a review report; on successful completion, return only the refined SRT path.
