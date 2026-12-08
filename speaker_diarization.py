"""Group voices across the audio intervals defined by official subtitle cues."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from transcription_utils import SubtitleCue


MODEL_DIR = Path(__file__).resolve().parent / "models" / "diarization"
EMBEDDING_MODEL = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
SAMPLE_RATE = 16_000
MIN_CUE_SECONDS = 0.3
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass(frozen=True)
class SpeakerCue:
    cue: str
    start: float
    end: float
    text: str
    speaker: str | None

    @property
    def label(self) -> str:
        return self.speaker or "Unknown"


def extract_cue_audio(media: Path, start: float, end: float) -> np.ndarray:
    """Seek to one cue and decode its first audio stream to mono float32."""
    duration = end - start
    result = subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-accurate_seek", "-ss", f"{start:.3f}",
         "-i", str(media), "-t", f"{duration:.3f}", "-map", "0:a:0", "-vn", "-sn", "-dn",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", "-f", "f32le", "pipe:1"],
        capture_output=True, timeout=max(30, duration + 10), creationflags=NO_WINDOW,
    )
    if result.returncode:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Could not extract cue audio at {start:.3f}–{end:.3f}: {detail}")
    return np.frombuffer(result.stdout, dtype="<f4")


def assign_speakers(
    media: Path,
    official: Sequence[SubtitleCue],
    *,
    progress: Callable[[str], None],
    model_dir: Path = MODEL_DIR,
) -> tuple[SpeakerCue, ...]:
    """Extract one voice embedding per usable cue and cluster them together."""
    try:
        import sherpa_onnx as sherpa
    except ImportError as error:
        raise RuntimeError("Install the project's requirements to run speaker assignment.") from error

    model_dir = Path(os.environ.get("SUBTITLE_DIARIZATION_MODELS", model_dir))
    model = model_dir / EMBEDDING_MODEL
    if not model.is_file():
        raise FileNotFoundError(f"Speaker embedding model is missing from {model_dir}. See the README.")
    progress("Loading ERes2Net speaker embedding model…")
    config = sherpa.SpeakerEmbeddingExtractorConfig(model=str(model), num_threads=2)
    if not config.validate():
        raise ValueError("The speaker embedding model configuration is invalid.")
    extractor = sherpa.SpeakerEmbeddingExtractor(config)

    embeddings = []
    cue_rows = []
    for row, cue in enumerate(official):
        if row == 0 or row % 10 == 0 or row == len(official) - 1:
            progress(f"Analyzing official cue audio ({row + 1}/{len(official)})…")
        if cue.end - cue.start < MIN_CUE_SECONDS:
            continue
        samples = extract_cue_audio(media, cue.start, cue.end)
        if len(samples) < round(SAMPLE_RATE * MIN_CUE_SECONDS) or not np.any(samples):
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(SAMPLE_RATE, samples)
        stream.input_finished()
        if not extractor.is_ready(stream):
            continue
        embedding = np.asarray(extractor.compute(stream), dtype=np.float32)
        if not np.all(np.isfinite(embedding)) or not np.any(embedding):
            continue
        embeddings.append(embedding)
        cue_rows.append(row)

    speaker_by_row = {}
    if embeddings:
        progress(f"Grouping voice fingerprints from {len(embeddings)} cues…")
        cluster = sherpa.FastClustering(sherpa.FastClusteringConfig(num_clusters=-1, threshold=0.5))
        groups = cluster(np.stack(embeddings))
        names = {}
        for row, group in zip(cue_rows, groups, strict=True):
            speaker_by_row[row] = names.setdefault(group, f"Speaker {len(names) + 1}")
    return tuple(
        SpeakerCue(cue.identifier, cue.start, cue.end, cue.text, speaker_by_row.get(row))
        for row, cue in enumerate(official)
    )
