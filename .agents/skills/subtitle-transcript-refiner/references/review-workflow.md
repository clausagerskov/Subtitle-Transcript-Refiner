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

This single `--separate both` run is the normal full-range evidence pass: UVR, then MelBand on the UVR vocals stem, then VAD and Whisper. A request to run all stages or the full feature set does not request additional full-range `uvr`, `melband`, `none`, or altered-VAD passes.

With an explicit `--language`, `transcription_utils.py` derives `<English language name> [CC]` as Whisper's initial prompt. For example, `--language pl` uses `Polish [CC]` and `--language da` uses `Danish [CC]`. Supply `--initial-prompt` only to intentionally override that default; an explicitly empty value disables it.

Create primary evidence in multi-minute batches and reuse it for many official cues. A per-cue CLI loop is wasteful because it repeatedly extracts audio, separates stems, and loads the Whisper model. Likewise, do not routinely transcribe the complete requested range under multiple separation configurations.

Only after the primary evidence exposes a concrete ambiguity, generate the minimum short padded diagnostic window needed to resolve it:

- `--separate uvr` may retain speech damaged by a second separation stage.
- `--separate none` helps when separation removes quiet speech or consonants.
- Keep VAD enabled for every refinement diagnostic. Do not use `--no-vad`.
- Lower `--vad-threshold` when quiet speech is omitted; raise it when non-speech produces false positives.
- Lower `--vad-min-speech-ms` when brief utterances are lost; raise it when short noises are classified as speech.
- Adjust `--vad-min-silence-ms` when phrases are split too aggressively or adjacent utterances are merged poorly.

### VAD diagnostic decision criteria

Do not launch a VAD variant merely because two ASR cues look imperfect. Mark a boundary as VAD-suspect when at least two of these signals are present:

1. Adjacent evidence segments have a gap of 0.15–1.50 seconds inside what the official cue structure or audible sentence presents as continuous speech.
2. The first segment is syntactically incomplete, or the next begins with lowercase continuation text, a conjunction, or another clear sentence fragment. Punctuation alone is not sufficient because Whisper supplies punctuation.
3. The official subtitle contains bridge words or a continuous clause that is absent from the evidence at precisely that boundary.
4. Listening or a waveform/spectrogram check indicates low-energy speech in the evidence gap.

Use a window padded by at least two seconds on each side of the suspect speech. Prefer rerunning Whisper on the retained stem from the primary pass. Do not rerun separation when the relevant current-run stem already exists, and do not assume a separator supports arbitrarily short inputs.

Select one initial diagnostic profile from the observed failure:

| Observed failure | First VAD retry |
| --- | --- |
| Low-energy words missing across a short gap | Lower threshold by `0.05` (floor `0.15`), set minimum speech to `100 ms`, and set minimum silence to the observed gap plus about `300 ms`, clamped to `900–1500 ms`. |
| Complete brief utterance missing | Lower threshold by `0.05` (floor `0.15`) and set minimum speech to `100 ms`; keep minimum silence unchanged. |
| Sentence fragmented but no words clearly missing | Keep threshold and minimum speech unchanged; raise minimum silence first to `900 ms`, then at most `1200 ms` if needed. |
| Music/noise decoded as speech | Raise threshold by `0.10` (ceiling `0.50`) and raise minimum speech to `300–500 ms`. |
| Separate turns incorrectly merged | Keep threshold unchanged and reduce minimum silence to `250–400 ms`. |

Change only the parameters implicated by the observed failure. Compare the retry with the primary evidence using stable words immediately before and after the suspect boundary as anchors.

Treat the retry as better evidence only when all applicable conditions hold:

- it restores the missing span, reduces the suspicious gap by at least half, or joins the intended sentence without losing words;
- the surrounding anchor words remain substantially unchanged;
- the recovered wording is supported by the official subtitle, direct listening, or another transcription source; and
- it does not introduce repetitions, implausible text, or new speech in clear non-speech regions.

Reject a retry that merely produces a longer but unstable transcript. Never paste the whole diagnostic transcript over the official cues; use only the portion it clarifies.

Run at most two VAD variants for one suspect window. If neither passes the acceptance criteria, keep the best VAD profile enabled and make at most one source diagnostic (`uvr` or `none`). If ambiguity remains, retain the official wording and report the uncertainty. Record the trigger signals, window, parameters, before/after evidence, and decision in the review report.

VAD is primarily acoustic, so do not create a language default from a single episode. Promote a language-specific override only after a labeled comparison covering at least three independently mixed productions and at least 50 speech boundaries plus 30 non-speech controls. The candidate must improve boundary-word recovery by at least five percentage points, increase false-positive speech by no more than one percentage point, and improve or tie the default on a majority of productions. Otherwise retain task-oriented acoustic profiles rather than language profiles.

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

## Semantic completeness gate

Structural validation cannot detect a valid-looking omission such as evidence
`Ja, så gerne` becoming refined text `Så gerne`. After all cue groups have been
reviewed, run the deterministic audit over the full requested range:

```powershell
.\.venv\Scripts\python.exe ".agents\skills\subtitle-transcript-refiner\scripts\semantic_audit.py" `
  "refined.srt" "evidence.srt" --start 00:00:00 --end 00:10:00 `
  --output "semantic-audit.json"
```

The audit normalizes markup and punctuation, aligns evidence cues to refined cues
by time, and lists word spans present in evidence but absent from the overlapping
refined text. It is a review queue, not proof that Whisper is correct.

For every candidate:

1. Restore the word or span when the audio supports it. Rerun the audit; a restored
   candidate must disappear rather than being marked resolved.
2. If it should not be restored, change its `status` to `excluded` and give a
   concrete `reason`, such as an ASR hallucination, duplicated boundary text,
   contradicted audio, or speech outside the requested scope. Generic reasons such
   as `not needed`, `official preferred`, or `uncertain` are insufficient; inspect
   the audio or a bounded diagnostic when necessary.
3. Rerun the same command after the final subtitle edit. Existing dispositions are
   retained only when the candidate ID, including its missing word spans, is
   unchanged.
4. Run once more with `--require-complete`. A nonzero exit means the refinement is
   incomplete:

```powershell
.\.venv\Scripts\python.exe ".agents\skills\subtitle-transcript-refiner\scripts\semantic_audit.py" `
  "refined.srt" "evidence.srt" --start 00:00:00 --end 00:10:00 `
  --output "semantic-audit.json" --require-complete
```

Include the audit path and counts of restored, excluded, and pending candidates in
the review report. Completion requires zero pending candidates, plus the ordinary
SRT structure, timing, markup, and speaker-ownership checks.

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
