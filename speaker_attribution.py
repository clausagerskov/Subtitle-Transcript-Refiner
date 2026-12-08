"""Experimental episode-local speaker attribution from official SRT colors."""

from __future__ import annotations

import html
import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Iterable, Sequence

import numpy as np

if TYPE_CHECKING:
    from transcription_utils import SubtitleCue


DEFAULT_SPEAKER = "__default__"
UNKNOWN_SPEAKER_PREFIX = "(unknown speaker)"
TIMESTAMP = re.compile(
    r"^(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s+-->\s+"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})(?:\s+.*)?$"
)
FONT_LINE = re.compile(
    r"^\s*<font\s+color=(?P<quote>[\"'])(?P<color>.+?)(?P=quote)>"
    r"(?P<text>.*)</font>\s*$",
    re.IGNORECASE,
)
TAG = re.compile(r"<[^>]+>")


@dataclass(frozen=True)
class ReferenceCue:
    identifier: str
    start: float
    end: float
    label: str
    text: str


@dataclass(frozen=True)
class CueSpan:
    identifier: str
    start: float
    end: float


@dataclass(frozen=True)
class SpeakerPrediction:
    start: float
    end: float
    text: str
    label: str | None
    confidence: float | None
    margin: float | None
    accepted: bool
    reason: str


def timestamp_seconds(value: str) -> float:
    hours, minutes, remainder = value.split(":")
    seconds, milliseconds = remainder.split(",")
    return (
        int(hours) * 3600
        + int(minutes) * 60
        + int(seconds)
        + int(milliseconds) / 1000
    )


def _visible_text(value: str) -> str:
    return html.unescape(TAG.sub("", value)).strip()


def _is_caption(text: str) -> bool:
    letters = [character for character in text if character.isalpha()]
    return bool(letters) and not any(character.islower() for character in letters)


def parse_reference_srt(path: Path) -> list[ReferenceCue]:
    """Parse SRT cues and retain only cues with one unambiguous style label."""
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip()) if text.strip() else []
    cues: list[ReferenceCue] = []
    for position, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 3:
            continue
        match = TIMESTAMP.match(lines[1])
        if match is None:
            raise ValueError(f"Malformed timestamp in SRT block {position}: {lines[1]!r}")

        labels: list[str] = []
        visible_lines: list[str] = []
        invalid = False
        for line in lines[2:]:
            font = FONT_LINE.match(line)
            if font:
                labels.append(font.group("color"))
                visible_lines.append(_visible_text(font.group("text")))
            elif _visible_text(line):
                labels.append(DEFAULT_SPEAKER)
                visible_lines.append(_visible_text(line))
            else:
                invalid = True
        if invalid or not labels or len(set(labels)) != 1:
            continue
        cue_text = " ".join(part for part in visible_lines if part)
        if not cue_text or _is_caption(cue_text):
            continue
        cues.append(
            ReferenceCue(
                identifier=lines[0],
                start=timestamp_seconds(match.group("start")),
                end=timestamp_seconds(match.group("end")),
                label=labels[0],
                text=cue_text,
            )
        )
    return cues


def parse_srt_spans(path: Path) -> list[CueSpan]:
    """Parse the time span of every structurally valid SRT cue."""
    text = path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\r?\n\s*\r?\n", text.strip()) if text.strip() else []
    spans: list[CueSpan] = []
    for position, block in enumerate(blocks, start=1):
        lines = block.splitlines()
        if len(lines) < 2:
            continue
        match = TIMESTAMP.match(lines[1])
        if match is None:
            raise ValueError(f"Malformed timestamp in SRT block {position}: {lines[1]!r}")
        spans.append(
            CueSpan(
                identifier=lines[0],
                start=timestamp_seconds(match.group("start")),
                end=timestamp_seconds(match.group("end")),
            )
        )
    return spans


def exclude_overlapping_references(
    cues: Sequence[ReferenceCue],
    all_spans: Sequence[CueSpan] | None = None,
) -> list[ReferenceCue]:
    """Exclude every cue whose time span overlaps another candidate cue."""
    spans: Sequence[ReferenceCue | CueSpan] = all_spans or cues
    result: list[ReferenceCue] = []
    for cue in cues:
        overlaps = any(
            cue.identifier != other.identifier
            and cue.start < other.end
            and other.start < cue.end
            for other in spans
        )
        if not overlaps:
            result.append(cue)
    return result


def extract_voice_feature(audio: np.ndarray, sample_rate: int = 16_000) -> np.ndarray:
    """Return an utterance-level MFCC, pitch, and spectral feature vector."""
    import librosa

    samples = np.asarray(audio, dtype=np.float32)
    samples, _ = librosa.effects.trim(samples, top_db=32)
    if samples.size < round(0.35 * sample_rate):
        raise ValueError("speaker sample is shorter than 350 ms after trimming")
    peak = float(np.max(np.abs(samples)))
    if not math.isfinite(peak) or peak < 1e-5:
        raise ValueError("speaker sample is silent")
    samples = samples / peak
    emphasized = np.append(samples[0], samples[1:] - 0.97 * samples[:-1])

    n_fft = 512
    hop_length = 160
    mfcc = librosa.feature.mfcc(
        y=emphasized,
        sr=sample_rate,
        n_mfcc=20,
        n_fft=n_fft,
        hop_length=hop_length,
        n_mels=40,
        fmin=60,
        fmax=7_600,
    )[1:]
    delta = librosa.feature.delta(mfcc, mode="nearest")
    rms = librosa.feature.rms(
        y=emphasized, frame_length=n_fft, hop_length=hop_length
    )[0]
    frame_count = min(mfcc.shape[1], rms.shape[0])
    mfcc = mfcc[:, :frame_count]
    delta = delta[:, :frame_count]
    rms = rms[:frame_count]
    voiced = rms >= max(float(np.quantile(rms, 0.30)), float(rms.max()) * 0.08)
    if np.count_nonzero(voiced) < 4:
        voiced = np.ones(frame_count, dtype=bool)

    spectral = np.vstack(
        [
            librosa.feature.spectral_centroid(
                y=emphasized, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
            )[0, :frame_count],
            librosa.feature.spectral_bandwidth(
                y=emphasized, sr=sample_rate, n_fft=n_fft, hop_length=hop_length
            )[0, :frame_count],
            librosa.feature.spectral_rolloff(
                y=emphasized,
                sr=sample_rate,
                n_fft=n_fft,
                hop_length=hop_length,
                roll_percent=0.85,
            )[0, :frame_count],
        ]
    )
    f0 = librosa.yin(
        samples,
        fmin=65,
        fmax=400,
        sr=sample_rate,
        frame_length=1024,
        hop_length=hop_length,
    )[:frame_count]
    valid_f0 = f0[voiced & np.isfinite(f0)]
    if valid_f0.size:
        log_f0 = np.log(valid_f0)
        pitch = np.array(
            [
                np.mean(log_f0),
                np.std(log_f0),
                np.quantile(log_f0, 0.25),
                np.quantile(log_f0, 0.75),
            ]
        )
    else:
        pitch = np.zeros(4)

    feature = np.concatenate(
        [
            np.mean(mfcc[:, voiced], axis=1),
            np.std(mfcc[:, voiced], axis=1),
            np.mean(delta[:, voiced], axis=1),
            np.std(delta[:, voiced], axis=1),
            np.mean(spectral[:, voiced], axis=1),
            np.std(spectral[:, voiced], axis=1),
            pitch,
        ]
    )
    if not np.all(np.isfinite(feature)):
        raise ValueError("speaker feature contains non-finite values")
    return feature.astype(np.float64)


class SpeakerColorModel:
    """Episode-local cosine KNN speaker/color model."""

    def __init__(
        self,
        features: np.ndarray,
        labels: Sequence[str],
        *,
        min_confidence: float,
        min_margin: float,
    ) -> None:
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.preprocessing import StandardScaler

        if features.ndim != 2 or features.shape[0] != len(labels):
            raise ValueError("speaker features and labels have incompatible shapes")
        self.features = features
        self.labels = list(labels)
        self.min_confidence = min_confidence
        self.min_margin = min_margin
        self.scaler = StandardScaler().fit(features)
        self.scaled_features = self.scaler.transform(features)
        self.classifier = KNeighborsClassifier(
            n_neighbors=min(5, len(labels)),
            metric="cosine",
            weights="distance",
        ).fit(self.scaled_features, self.labels)

    def predict_feature(self, feature: np.ndarray) -> tuple[str, float, float, bool]:
        scaled = self.scaler.transform(feature.reshape(1, -1))[0]
        probabilities = self.classifier.predict_proba(scaled.reshape(1, -1))[0]
        order = np.argsort(probabilities)
        best_index = int(order[-1])
        confidence = float(probabilities[best_index])
        runner_up = float(probabilities[order[-2]]) if len(order) > 1 else 0.0
        margin = confidence - runner_up
        label = str(self.classifier.classes_[best_index])
        accepted = confidence >= self.min_confidence and margin >= self.min_margin
        return label, confidence, margin, accepted

    def leave_one_out_report(self) -> dict[str, float | int]:
        correct = 0
        accepted = 0
        accepted_correct = 0
        evaluated = 0
        label_array = np.array(self.labels)
        for index, expected in enumerate(self.labels):
            from sklearn.neighbors import KNeighborsClassifier
            from sklearn.preprocessing import StandardScaler

            mask = np.ones(len(self.labels), dtype=bool)
            mask[index] = False
            if np.count_nonzero(label_array[mask] == expected) == 0:
                continue
            scaler = StandardScaler().fit(self.features[mask])
            training = scaler.transform(self.features[mask])
            query = scaler.transform(self.features[index].reshape(1, -1))
            classifier = KNeighborsClassifier(
                n_neighbors=min(5, int(np.count_nonzero(mask))),
                metric="cosine",
                weights="distance",
            ).fit(training, label_array[mask])
            probabilities = classifier.predict_proba(query)[0]
            order = np.argsort(probabilities)
            best_index = int(order[-1])
            predicted = str(classifier.classes_[best_index])
            confidence = float(probabilities[best_index])
            runner_up = float(probabilities[order[-2]]) if len(order) > 1 else 0.0
            is_accepted = (
                confidence >= self.min_confidence
                and confidence - runner_up >= self.min_margin
            )
            evaluated += 1
            correct += int(predicted == expected)
            accepted += int(is_accepted)
            accepted_correct += int(is_accepted and predicted == expected)
        return {
            "evaluated": evaluated,
            "accuracy": correct / evaluated if evaluated else 0.0,
            "accepted": accepted,
            "coverage": accepted / evaluated if evaluated else 0.0,
            "accepted_accuracy": accepted_correct / accepted if accepted else 0.0,
        }


@dataclass
class TrainedAttributor:
    model: SpeakerColorModel
    audio: np.ndarray
    timeline_offset: float
    reference_counts: dict[str, int]
    reference_seconds: dict[str, float]
    skipped_cues: int
    reference_cues: tuple[ReferenceCue, ...] = ()

    def predict(
        self, start: float, end: float, text: str
    ) -> SpeakerPrediction:
        prediction, _ = self.predict_with_feature(start, end, text)
        return prediction

    def predict_with_feature(
        self, start: float, end: float, text: str
    ) -> tuple[SpeakerPrediction, np.ndarray | None]:
        local_start = start - self.timeline_offset
        local_end = end - self.timeline_offset
        if local_start < 0 or local_end > len(self.audio) / 16_000:
            return SpeakerPrediction(
                start, end, text, None, None, None, False, "outside_audio"
            ), None
        if end - start < 0.35:
            return SpeakerPrediction(
                start, end, text, None, None, None, False, "too_short"
            ), None
        samples = self.audio[round(local_start * 16_000) : round(local_end * 16_000)]
        try:
            feature = extract_voice_feature(samples)
        except ValueError as error:
            return SpeakerPrediction(
                start, end, text, None, None, None, False, str(error)
            ), None
        label, score, margin, accepted = self.model.predict_feature(feature)
        return SpeakerPrediction(
            start,
            end,
            text,
            label,
            score,
            margin,
            accepted,
            "accepted" if accepted else "below_threshold",
        ), feature


def train_attributor(
    audio_path: Path,
    reference_srt: Path,
    *,
    timeline_offset: float = 0.0,
    min_cue_seconds: float = 0.8,
    min_reference_cues: int = 3,
    min_reference_seconds: float = 4.0,
    min_confidence: float = 0.80,
    min_margin: float = 0.20,
    progress: Callable[[str], None] | None = None,
) -> TrainedAttributor:
    """Train an episode-local model from safe official subtitle cues."""
    from faster_whisper.audio import decode_audio

    spans = parse_srt_spans(reference_srt)
    parsed = parse_reference_srt(reference_srt)
    non_overlapping = exclude_overlapping_references(parsed, spans)
    candidates = [
        cue
        for cue in non_overlapping
        if cue.end - cue.start >= min_cue_seconds
        and cue.start >= timeline_offset
    ]
    candidate_counts = Counter(cue.label for cue in candidates)
    candidate_seconds = Counter()
    for cue in candidates:
        candidate_seconds[cue.label] += cue.end - cue.start
    if sum(count >= min_reference_cues and candidate_seconds[label] >= min_reference_seconds
           for label, count in candidate_counts.items()) < 2:
        raise ValueError(
            "Speaker attribution needs at least two labels with sufficient references "
            f"({min_reference_cues} non-overlapping cues and "
            f"{min_reference_seconds:g} seconds per label)."
        )
    if progress:
        progress("Decoding source audio…")
    audio = decode_audio(str(audio_path))
    audio_end = timeline_offset + len(audio) / 16_000
    candidates = [cue for cue in candidates if cue.end <= audio_end]

    raw_features: list[np.ndarray] = []
    raw_labels: list[str] = []
    raw_cues: list[ReferenceCue] = []
    for index, cue in enumerate(candidates, 1):
        if progress and (index == 1 or index % 10 == 0 or index == len(candidates)):
            progress(f"Extracting official reference features ({index}/{len(candidates)})…")
        start = round((cue.start - timeline_offset) * 16_000)
        end = round((cue.end - timeline_offset) * 16_000)
        try:
            feature = extract_voice_feature(audio[start:end])
        except ValueError:
            continue
        raw_features.append(feature)
        raw_labels.append(cue.label)
        raw_cues.append(cue)

    counts = {
        label: raw_labels.count(label)
        for label in sorted(set(raw_labels))
    }
    seconds = {
        label: sum(
            cue.end - cue.start for cue in raw_cues if cue.label == label
        )
        for label in counts
    }
    eligible = {
        label
        for label in counts
        if counts[label] >= min_reference_cues
        and seconds[label] >= min_reference_seconds
    }
    selected = [index for index, label in enumerate(raw_labels) if label in eligible]
    if len(eligible) < 2:
        raise ValueError(
            "speaker attribution needs at least two labels with sufficient references"
        )
    features = np.vstack([raw_features[index] for index in selected])
    labels = [raw_labels[index] for index in selected]
    model = SpeakerColorModel(
        features,
        labels,
        min_confidence=min_confidence,
        min_margin=min_margin,
    )
    return TrainedAttributor(
        model=model,
        audio=audio,
        timeline_offset=timeline_offset,
        reference_counts={label: counts[label] for label in sorted(eligible)},
        reference_seconds={label: seconds[label] for label in sorted(eligible)},
        skipped_cues=len(spans) - len(selected),
        reference_cues=tuple(raw_cues[index] for index in selected),
    )


@dataclass(frozen=True)
class SpeakerPlotCue:
    identifier: str
    reference: bool
    prediction: SpeakerPrediction
    position: tuple[float, float] | None = None


def speaker_plot_cues(
    audio_path: Path,
    reference_srt: Path,
    transcript: Sequence[SubtitleCue],
    *,
    progress: Callable[[str], None] | None = None,
) -> list[SpeakerPlotCue]:
    """Classify transcript cues and jointly project their features and references."""
    attributor = train_attributor(audio_path, reference_srt, progress=progress)
    samples = [
        SpeakerPlotCue(cue.identifier, True, SpeakerPrediction(
            cue.start, cue.end, cue.text, cue.label, None, None, True, "reference"
        ))
        for cue in attributor.reference_cues
    ]
    feature_rows = list(attributor.model.scaled_features)
    plotted_rows = list(range(len(samples)))
    for index, cue in enumerate(transcript, 1):
        if progress and (index == 1 or index % 10 == 0 or index == len(transcript)):
            progress(f"Assigning transcript speakers ({index}/{len(transcript)})…")
        prediction, feature = attributor.predict_with_feature(cue.start, cue.end, cue.text)
        if feature is not None:
            plotted_rows.append(len(samples))
            feature_rows.append(attributor.model.scaler.transform(feature.reshape(1, -1))[0])
        samples.append(SpeakerPlotCue(cue.identifier, False, prediction))

    if progress:
        progress(f"Computing 2D t-SNE for {len(plotted_rows)} cues…")
    from sklearn.manifold import TSNE
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=4):
        projection = TSNE(
            n_components=2, perplexity=min(30, max(1, (len(plotted_rows) - 1) // 3)),
            init="random", random_state=0,
        ).fit_transform(np.vstack(feature_rows))
    for row, (x, y) in zip(plotted_rows, projection):
        samples[row] = replace(samples[row], position=(float(x), float(y)))
    return samples


def styled_text(
    text: str,
    prediction: SpeakerPrediction,
    unknown_prefix: str = UNKNOWN_SPEAKER_PREFIX,
) -> str:
    """Style accepted speakers and explicitly mark rejected attributions."""
    if not prediction.accepted:
        return f"{unknown_prefix} {text}" if unknown_prefix else text
    if prediction.label in {None, DEFAULT_SPEAKER}:
        return text
    return f'<font color="{prediction.label}">{text}</font>'


def build_report(
    attributor: TrainedAttributor,
    predictions: Iterable[SpeakerPrediction],
    unknown_prefix: str = UNKNOWN_SPEAKER_PREFIX,
) -> dict[str, object]:
    return {
        "mode": "experimental_mfcc_pitch_spectral_knn",
        "reference_counts": attributor.reference_counts,
        "reference_seconds": attributor.reference_seconds,
        "skipped_reference_cues": attributor.skipped_cues,
        "leave_one_out": attributor.model.leave_one_out_report(),
        "thresholds": {
            "min_confidence": attributor.model.min_confidence,
            "min_margin": attributor.model.min_margin,
        },
        "unknown_speaker_prefix": unknown_prefix,
        "predictions": [asdict(prediction) for prediction in predictions],
    }


def write_report(report: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
