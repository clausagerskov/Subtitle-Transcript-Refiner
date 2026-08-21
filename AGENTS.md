# Project identity

This repository is a from-scratch transcription and subtitle-refinement project. It is not a fork of Whisper-WebUI and must not assume the upstream Whisper-WebUI package structure, APIs, Gradio interface, or compatibility requirements. The directory and README history may still contain that name, but the code in this workspace is authoritative.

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

# Transcription invariants

- Partial transcription must process only the requested audio range while returning SRT timestamps aligned to the original media timeline.
- Chained source separation must pass the vocals stem from one stage into the next. Classify the final separator-added stem label; an earlier `(Vocals)` substring in a chained filename is not sufficient.
- Long-form decoding should retain VAD and anti-hallucination controls unless evidence supports changing them.
- Experimental speaker attribution is opt-in. Enroll only from single-speaker, non-overlapping official cues and retain confidence rejection; never force a color assignment below threshold. Retain clearly audible dialogue even when its speaker is unresolved, leaving it uncolored and marking it `(unknown speaker)` when it has no corresponding official cue.
- The CLI must work for local media and supported YouTube URLs. Manual notebook behavior should match the CLI defaults unless the notebook clearly exposes an experimental override.

# Subtitle-refinement goal

The intended higher-level workflow starts with an official subtitle file and improves its textual fidelity using media transcription. Preserve the official file's cue timing, ordering, line breaks, speaker/color markup, and other presentation metadata by default. Correct omissions, simplifications, and recognition errors only when supported by audio/transcription evidence. Do not replace curated formatting with raw Whisper segmentation unless explicitly requested.

Treat ASR as evidence, not ground truth. Review ambiguous dialogue in small padded windows, compare original audio and separated vocals when needed, and mark uncertainty instead of inventing words.
