# Subtitle Transcript Refiner

A toolkit for producing more verbatim subtitles from part or all
of a video. It combines `faster-whisper`, voice activity detection, optional
two-stage vocal isolation, and conservative episode-local speaker/color
attribution.

The repository also contains a Codex skill for refining an existing official
SRT toward closed-caption fidelity. The official file remains the authority for
timestamps, line layout, colors, and markup; transcription is treated as
evidence for restoring omitted or simplified speech.

## Features

- Transcribe local media or supported YouTube URLs.
- Limit work to a time range while retaining timestamps from the source video.
- Use Silero VAD controls to recover quiet speech or reject background noise.
- Isolate vocals with complementary UVR and MelBand Roformer stages: UVR is
  used primarily to suppress background music, while MelBand provides a second
  pass aimed at residual background noise.
- Learn speaker colors from safe, non-overlapping official subtitle cues.
- Reject uncertain speaker predictions instead of forcing a color.
- Retain clearly spoken dialogue when attribution is unresolved. Use
  `(unknown speaker)` only when the official track already labels speakers;
  keep additions unlabeled when the official track is unlabeled.
- Refine official subtitles in Codex while preserving their presentation.

## Assumptions and scope

This project is intended for evidence-assisted subtitle refinement rather than
fully automatic ground-truth transcription. Its useful accuracy depends on the
following assumptions:

- The spoken language has sufficiently accurate Whisper recognition for the
  source material. Whisper accuracy varies substantially by language, accent,
  dialect, and recording conditions; consult OpenAI's official
  [language performance breakdown](https://github.com/openai/whisper#available-models-and-languages)
  before relying on the workflow for a new language. The default `large-v3`
  model generally gives stronger multilingual evidence than smaller models,
  but no model makes the transcript authoritative.
- The official SRT and media are the same episode cut and remain reasonably
  synchronized. Different edits, recaps, advertisements, frame-rate
  conversions, or time offsets can associate evidence with the wrong cues.
- The desired dialogue is present on the media's first audio stream. The
  current extractor selects that stream; files whose first stream is a dub,
  commentary track, or alternate language require preprocessing or a future
  stream-selection option.
- The correct language is supplied with `--language`. Automatic detection can
  be unreliable for short excerpts, code-switching, quiet speech, or languages
  with weaker Whisper performance.
- Speech is sufficiently audible in at least one of the original mix or
  separated-vocal stems. VAD and source separation can improve evidence, but
  they cannot reconstruct speech that is inaudible, missing, heavily
  overlapped, or damaged by compression; separation may itself remove phonetic
  detail.
- The official subtitle track provides a useful structural reference. The
  workflow preserves its timing, cue order, line ownership, and markup by
  default, so inaccurate official timing or formatting is not automatically
  repaired.
- Speaker colors, when used, are consistent within the episode. Experimental
  attribution also requires at least two speakers with enough clean,
  single-speaker, non-overlapping colored cues. Uncertain predictions are
  rejected rather than forced.
- A reviewer or agent evaluates ASR as evidence. Names, numbers, dialect,
  overlapping dialogue, songs, and background speech may still require direct
  listening and explicit uncertainty notes.
- The user has the right to process the source media and subtitle files. The
  project license covers this repository's original code, not input media,
  official subtitles, generated derivatives, third-party dependencies, or
  downloaded model weights.

## Repository layout

- `transcription_utils.py` — reusable pipeline and command-line interface.
- `subtitle_matcher_gui.py` — desktop app for transcribing and linking cues.
- `speaker_attribution.py` — experimental episode-local voice/color model.
- `transcribe.ipynb` — thin manual notebook runner.
- `test_transcription_utils.py` — unit and regression tests.
- `.agents/skills/subtitle-transcript-refiner/` — repository-scoped Codex skill.
- `AGENTS.md` — project rules loaded by Codex.
- `models/` — downloaded model cache; intentionally ignored by Git.

## Requirements

- Windows, Linux, or macOS
- Python 3.11 recommended
- Git
- FFmpeg and FFprobe available on `PATH`
- An NVIDIA GPU is strongly recommended for `large-v3` and source separation
- Enough disk space for Whisper and separator model downloads

Verify the external tools:

```powershell
ffmpeg -version
ffprobe -version
```

## Installation

Clone the repository and enter it:

```powershell
git clone <repository-url>
cd <repository-directory>
```

Create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

For the CUDA 11.8 configuration used during development, install PyTorch first:

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

Then install the project dependencies:

```powershell
pip install -r requirements.txt
```

The first run can download several large Whisper and separator models. Runtime
models are stored outside version control.

Confirm the installation:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_transcription_utils.py
.\.venv\Scripts\python.exe transcription_utils.py --help
```

### CPU-only use

CPU transcription is possible, although significantly slower. Start without
source separation:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py "episode.mp4" `
  --device cpu --compute-type int8 --separate none --language pl `
  -o "episode.evidence.srt"
```

## Manual mode

### Command line

Generate fresh evidence for the first ten minutes with both separation stages,
VAD, and speaker/color attribution:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py "C:\media\episode.mp4" `
  --audio-cache ".\outputs\fresh-run\source-audio.mp3" `
  --start 00:00 --end 10:00 `
  --language pl `
  --separate both `
  --vad-threshold 0.25 `
  --speaker-reference-srt "C:\media\episode.official.srt" `
  --speaker-min-confidence 0.80 `
  --speaker-min-margin 0.20 `
  --speaker-report "episode.first-10m.speakers.json" `
  -o "episode.first-10m.evidence.srt"
```

`--start` and `--end` accept seconds, `MM:SS`, or `HH:MM:SS`. Output timestamps
remain aligned with the original media timeline.

For a refinement run with multiple bounded diagnostics, pass the same new
run-local `--audio-cache` path to the primary command and every diagnostic. The
first command extracts the source audio and writes a provenance sidecar; later
commands verify that sidecar and cut only their requested ranges from the cached
audio. A provenance mismatch fails instead of silently reusing another source.

For an explicit language, the CLI automatically supplies Whisper with the
closed-caption initial prompt `<English language name> [CC]`. Thus
`--language da` uses `Danish [CC]`, and `--language pl` uses `Polish [CC]`.
Use `--initial-prompt` to override it deliberately; an explicitly empty prompt
disables the derived default. Automatic language detection cannot derive the
prompt and therefore leaves it unset.

Useful separation choices:

- `--separate both` — normal dialogue-focused run. It first passes the original
  mix through `UVR-MDX-NET-Inst_HQ_4` to remove the instrumental/background
  music bed, then passes that stage's **vocals stem** through
  `melband_roformer_big_beta6` to reduce residual background noise. The stages
  are deliberately chained; MelBand does not restart from the original mix.
- `--separate uvr` — useful when MelBand damages speech or for very short clips.
- `--separate melband` — run only the Roformer stage.
- `--separate none` — compare against the original mix.

This division of labor is an empirical pipeline choice rather than a guarantee
that either model will remove only one interference type. Depending on the
mix, either stage can also attenuate speech, so retain the original mix and the
intermediate UVR vocals stem for focused diagnostic transcription when the
primary two-stage evidence is ambiguous. Do not routinely transcribe the full
requested range under every separation mode.

Keep VAD enabled during refinement diagnostics. If quiet or brief dialogue is
missing, retry only a short padded window while varying `--vad-threshold`,
`--vad-min-speech-ms`, or `--vad-min-silence-ms`. Raise the threshold or minimum
speech duration when non-speech produces false positives. The low-level CLI
still exposes `--no-vad` for manual experimentation, but agent refinement does
not use it.

The CLI creates transcription evidence. It does not automatically rewrite an
official subtitle file; use agent mode for evidence-based refinement.

### Cohere Transcribe 2 for Polish

Install the optional backend in its own Python environment:

```powershell
.\.venv\Scripts\python.exe -m venv models/cohere-venv
.\models\cohere-venv\Scripts\python.exe -m pip install -r requirements-cohere.txt
```

Run a short transcription:

```powershell
.\.venv\Scripts\python.exe transcription_utils.py video.mp4 --asr cohere --end 30 --save-word-timings -o sample.srt
```

The backend runs Cohere locally in verbatim mode and uses Silero VAD by default.
It defaults to Polish, supports `--no-vad` and `--save-word-timings`, and accepts
the same audio preparation and source-range options as Whisper. Use
`--chunk-length` to control the input window, up to 34 seconds before VAD padding.
The `--initial-prompt` option applies to Whisper.

The first run downloads the Cohere Transcribe 2 2B checkpoint. For an offline
installation, place the downloaded model in `models/cohere-transcribe-2.0/` or
set `COHERE_MODEL` to its local path. Set `COHERE_PYTHON` to use a different
Python environment. Cohere selects CUDA when available and otherwise uses CPU.
Install a CUDA-enabled PyTorch build in the Cohere environment to use
`--device cuda`. [Cohere model card](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

In the desktop app, choose **Cohere Transcribe 2** from **ASR**, then click **Transcribe**.

### Desktop cue matcher

Launch the app from the repository root with Python's Tkinter installed:

```powershell
.\.venv\Scripts\python.exe subtitle_matcher_gui.py
```

1. Select the video and the official SRT. Choose the spoken language and
   optionally a time range. Press **Transcribe** to generate the transcript and
   populate the right pane.
2. Select an official cue on the left to see its linked transcript cues on the
   right. The app links clear matches using timestamps and fuzzy text matching.
   For a row marked **Review**, use **Select suggested cues** to inspect the
   proposed match. Use Ctrl or Shift to select multiple transcript cues, then
   choose **Link selected cues**. Unlinked transcript cues remain visible.
   **Match unlinked cues** fills clear gaps in a reopened session and preserves
   existing links.
3. Use **Save links** to keep a JSON session. **Open session** reloads the
   original SRTs and your saved links. Keep both SRTs at their original paths.

Cue matching is deterministic. Transcription runs the existing Whisper CLI and
saves its output in an individual run folder under `outputs/`.

With your model server running, click **Refine subtitles** after transcription
and matching. In **Refinement settings**, choose an OpenAI-compatible API URL
and model ID. The default endpoint is `http://127.0.0.1:11434/v1`. The app uses
the server's model automatically when it lists exactly one.

The screen shows **Official subtitles**, **Transcript**, and **Proposed SRT**
from left to right. The proposed pane starts with the official text and updates
as the model reviews linked wording differences and unlinked speech. Selecting
an official cue highlights the corresponding proposed cue.

The LangGraph workflow assesses transcript evidence first. It requests proposed
wording only when the assessment supports a change. Invalid replies are retried
with the validation error. A proposal retry reuses its assessment within the
same run. Each click of **Refine subtitles** starts a fresh model run. The batch
keeps working through the other cues. The proposed pane shows only SRT cues, and the
status line counts any skipped items. Failed reviews are labeled in red on
the corresponding row in **Proposed SRT** for linked cues or **Transcript**
for unlinked speech. Selecting the row shows the reason. Proposals are
displayed separately from the input files.

The **Speaker assignment** tab is currently disabled. Its implementation
uses FFmpeg to extract each original SRT cue's audio
interval from the video. ERes2Net creates one voice fingerprint per usable clip,
and sherpa-onnx FastClustering groups the fingerprints across all cues in the run.
This estimates one speaker per cue. Very short or silent clips and clips without
a usable fingerprint are marked **Unknown**. Each cue appears as one row,
including cues whose text spans multiple lines.

Select an official cue to highlight its original interval on the timeline.
Click **Play cue** or press Space to hear that interval. Playback uses `ffplay`
from FFmpeg. Speaker assignment can run before transcription and leaves the
original SRT intact.

Install the project's requirements and place
`3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx` under
`models/diarization/`. [Speaker embedding model release](https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx)

Set `SUBTITLE_DIARIZATION_MODELS` to use another directory with the same layout.
Inference runs locally after setup.

### Notebook

Launch Jupyter from the repository root:

```powershell
.\.venv\Scripts\python.exe -m jupyter lab transcribe.ipynb
```

In the first code cell, set `source`, `start`, `end`, `language`, and the
separation/VAD options. The notebook derives the same language-specific `[CC]`
initial prompt as the CLI. Set `speaker_attribution = True` and provide
`speaker_reference_srt` to enable the experimental color model. Run the settings
cell and then the pipeline cell.

The notebook imports and reloads `transcription_utils.py`; pipeline logic should
remain in the Python module rather than being duplicated in notebook cells.

## Agent mode with Codex

Open Codex at the repository root. Codex loads the project rules from
`AGENTS.md`, and the repository skill is available from
`.agents/skills/subtitle-transcript-refiner/`. Codex supports explicit skill
invocation by typing `$` followed by the skill name; `/skills` shows available
skills. See the official OpenAI documentation for
[Codex skills](https://learn.chatgpt.com/docs/build-skills) and
[AGENTS.md](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

Use an explicit prompt when you want the complete workflow:

```text
Use $subtitle-transcript-refiner.

Run a complete fresh refinement of the provided video.

Video:
C:\media\episode.mp4

Official subtitles:
C:\media\episode.official.srt

Spoken language:
Polish (`pl`)

Output:
C:\{WORKING_DIR}\episode.refined.srt

Do not reuse previous evidence, stems, reports, or refined subtitles.
Pass `--language {language code}` to Whisper; do not rely on automatic language detection.
Use the derived `{LANGUAGE} [CC]` initial prompt; do not pass the literal placeholder
`Language [CC]`.
Run one full-range primary evidence pass using extraction, the chained
UVR -> MelBand separation (`--separate both`), VAD, and Whisper. "Run every
stage" refers to this primary chain; do not also run full-range UVR-only,
original-mix, or altered-VAD variants by default. For short padded windows
around cues whose primary evidence is missing, damaged, or contradictory, keep
VAD enabled and vary its threshold, minimum speech duration, or minimum silence
duration as appropriate; do not use `--no-vad`. Then run speaker-attribution preflight and any
eligible attribution, cue-by-cue comparison, SRT editing, and validation.
Before completion, run the full-range semantic audit and account
for every evidence-only word span: restore audio-supported words, or explicitly
mark unsupported or contradicted evidence `excluded`. Require zero pending audit items.
Never overwrite the official subtitle file. Do not stop after generating
transcription evidence. Keep evidence and audit artifacts internal; the refined
SRT is the only user-facing deliverable. Do not create a review report.
```

The agent reviews coherent cue groups, compares fresh ASR with the official
wording, preserves established speaker styling, and records material
uncertainties. Missing dialogue is not discarded solely because its speaker is
unknown. It remains uncolored with the `(unknown speaker)` prefix when the
official track labels speakers; if the official track has no speaker labels,
the added dialogue remains plain and unprefixed.

The final semantic audit is deliberately separate from SRT validation. The
validator checks structure, timestamps, and formatting; the audit catches
valid-looking textual omissions. Run
`.agents/skills/subtitle-transcript-refiner/scripts/semantic_audit.py` with the
refined and evidence SRTs, record dispositions in its JSON report, rerun it after
edits, and use `--require-complete` as the completion gate. Restored words must
disappear from a fresh audit; they cannot merely be marked resolved.

For a whole episode, request the entire episode instead of a time range. Expect
substantially longer separation, transcription, and human-review-equivalent
agent time.

## Tests

Run the regression suite after changing pipeline behavior:

```powershell
.\.venv\Scripts\python.exe -m unittest -v test_transcription_utils.py
```

Validate the skill package after changing its instructions or resources:

```powershell
.\.venv\Scripts\python.exe `
  "$HOME\.codex\skills\.system\skill-creator\scripts\quick_validate.py" `
  ".agents\skills\subtitle-transcript-refiner"
```

## Known limitations

- Partial local-media runs currently extract the entire source audio before
  trimming the requested interval. This is correct but unnecessarily slow.
- ONNX Runtime may fall back to CPU for UVR even when PyTorch can use CUDA.
- MelBand Roformer can fail on extremely short clips; use a longer window or
  `--separate uvr` for focused diagnostics.
- Speaker attribution is episode-local and experimental. Colors are accepted
  only above both confidence and runner-up-margin thresholds.
- ASR remains fallible for names, foreign-language speech, overlap, music, and
  source-separation artifacts. Official wording is retained when evidence is
  inconclusive.
