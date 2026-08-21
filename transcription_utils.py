"""Command-line audio transcription with optional vocal isolation."""

from __future__ import annotations

import argparse
import json
import logging
import math
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence
from urllib.parse import urlparse


LOGGER = logging.getLogger("transcription")

DEFAULT_WHISPER_MODEL = "large-v3"
DEFAULT_SEPARATOR_MODELS_DIR = Path(__file__).resolve().parent / "models" / "UVR"
WHISPER_LANGUAGE_NAMES = {
    "af": "Afrikaans", "am": "Amharic", "ar": "Arabic", "as": "Assamese",
    "az": "Azerbaijani", "ba": "Bashkir", "be": "Belarusian", "bg": "Bulgarian",
    "bn": "Bengali", "bo": "Tibetan", "br": "Breton", "bs": "Bosnian",
    "ca": "Catalan", "cs": "Czech", "cy": "Welsh", "da": "Danish",
    "de": "German", "el": "Greek", "en": "English", "es": "Spanish",
    "et": "Estonian", "eu": "Basque", "fa": "Persian", "fi": "Finnish",
    "fo": "Faroese", "fr": "French", "gl": "Galician", "gu": "Gujarati",
    "ha": "Hausa", "haw": "Hawaiian", "he": "Hebrew", "hi": "Hindi",
    "hr": "Croatian", "ht": "Haitian Creole", "hu": "Hungarian", "hy": "Armenian",
    "id": "Indonesian", "is": "Icelandic", "it": "Italian", "ja": "Japanese",
    "jw": "Javanese", "ka": "Georgian", "kk": "Kazakh", "km": "Khmer",
    "kn": "Kannada", "ko": "Korean", "la": "Latin", "lb": "Luxembourgish",
    "ln": "Lingala", "lo": "Lao", "lt": "Lithuanian", "lv": "Latvian",
    "mg": "Malagasy", "mi": "Maori", "mk": "Macedonian", "ml": "Malayalam",
    "mn": "Mongolian", "mr": "Marathi", "ms": "Malay", "mt": "Maltese",
    "my": "Myanmar", "ne": "Nepali", "nl": "Dutch", "nn": "Nynorsk",
    "no": "Norwegian", "oc": "Occitan", "pa": "Punjabi", "pl": "Polish",
    "ps": "Pashto", "pt": "Portuguese", "ro": "Romanian", "ru": "Russian",
    "sa": "Sanskrit", "sd": "Sindhi", "si": "Sinhala", "sk": "Slovak",
    "sl": "Slovenian", "sn": "Shona", "so": "Somali", "sq": "Albanian",
    "sr": "Serbian", "su": "Sundanese", "sv": "Swedish", "sw": "Swahili",
    "ta": "Tamil", "te": "Telugu", "tg": "Tajik", "th": "Thai",
    "tk": "Turkmen", "tl": "Tagalog", "tr": "Turkish", "tt": "Tatar",
    "uk": "Ukrainian", "ur": "Urdu", "uz": "Uzbek", "vi": "Vietnamese",
    "yi": "Yiddish", "yo": "Yoruba", "yue": "Cantonese", "zh": "Chinese",
}
SEPARATOR_MODELS = {
    "uvr": "UVR-MDX-NET-Inst_HQ_4.onnx",
    "uvr_new": "UVR-MDX-NET-Inst_HQ_5.onnx",
    "melband": "melband_roformer_big_beta6.ckpt",
    "melband_big": "melband_roformer_big_beta6x.ckpt",
}


@dataclass(frozen=True)
class SubtitleSegment:
    start: float
    end: float
    text: str


def default_initial_prompt(language: str | None) -> str | None:
    """Return the closed-caption prompt for an explicit Whisper language."""
    if language is None:
        return None
    language_code = language.lower()
    try:
        language_name = WHISPER_LANGUAGE_NAMES[language_code]
    except KeyError as error:
        raise ValueError(
            f"cannot derive a closed-caption prompt for language code {language!r}"
        ) from error
    return f"{language_name} [CC]"


def resolve_initial_prompt(
    language: str | None, explicit_prompt: str | None
) -> str | None:
    """Use an explicit prompt when supplied, otherwise derive the CC default."""
    if explicit_prompt is not None:
        return explicit_prompt
    return default_initial_prompt(language)


def separator_stem_kind(path: Path) -> str | None:
    """Return the final stem label added by audio-separator to *path*."""
    labels = re.findall(r"\((vocals|instrumental|other)\)", path.name.lower())
    return labels[-1] if labels else None


def is_youtube_url(value: str) -> bool:
    """Return whether *value* points to a commonly used YouTube host."""
    hostname = (urlparse(value).hostname or "").lower()
    return hostname in {"youtu.be", "youtube.com", "www.youtube.com", "m.youtube.com"}


def extract_local_audio(input_path: Path, output_path: Path) -> None:
    """Extract the first audio stream from a local media file with FFmpeg."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    LOGGER.info("Extracting audio from %s", input_path)
    command = [
        "ffmpeg", "-y", "-i", str(input_path), "-vn", "-q:a", "0",
        "-map", "a:0", str(output_path),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    assert process.stdout is not None
    for line in process.stdout:
        sys.stdout.write(line)
    return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def extract_audio_range(
    input_path: Path,
    output_path: Path,
    *,
    start: float | None = None,
    end: float | None = None,
) -> None:
    """Extract a time range from an audio file, re-encoding it for transcription."""
    if start is None and end is None:
        raise ValueError("at least one range boundary is required")

    LOGGER.info(
        "Extracting audio range %s to %s",
        format_display_timestamp(start or 0.0),
        format_display_timestamp(end) if end is not None else "end",
    )
    command = ["ffmpeg", "-y"]
    if start is not None:
        command.extend(("-ss", str(start)))
    command.extend(("-i", str(input_path)))
    if end is not None:
        duration = end - (start or 0.0)
        command.extend(("-t", str(duration)))
    command.extend(("-vn", "-q:a", "0", str(output_path)))
    subprocess.run(command, check=True)


def download_youtube_audio(url: str, output_path: Path) -> str:
    """Download a YouTube video's audio and return its display title."""
    import yt_dlp

    LOGGER.info("Downloading audio from %s", url)
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(output_path.with_suffix(".%(ext)s")),
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }
    with yt_dlp.YoutubeDL(options) as downloader:
        info = downloader.extract_info(url, download=True)
    return str(info.get("title") or "transcription")


def prepare_audio(source: str, output_path: Path) -> str:
    """Create an MP3 working file and return a suitable output title."""
    if is_youtube_url(source):
        return download_youtube_audio(source, output_path)

    input_path = Path(source).expanduser().resolve()
    extract_local_audio(input_path, output_path)
    return input_path.stem


def source_audio_provenance(source: str) -> dict[str, object]:
    """Return source identity fields for a run-local extracted-audio cache."""
    if is_youtube_url(source):
        return {"kind": "youtube", "source": source}

    input_path = Path(source).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
    stat = input_path.stat()
    return {
        "kind": "local",
        "source": str(input_path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def audio_cache_provenance_path(cache_path: Path) -> Path:
    """Return the provenance sidecar path for an extracted-audio cache."""
    return cache_path.with_name(f"{cache_path.name}.provenance.json")


def prepare_audio_with_cache(source: str, cache_path: Path) -> str:
    """Create or safely reuse one extracted-audio file within a refinement run."""
    cache_path = cache_path.expanduser().resolve()
    provenance_path = audio_cache_provenance_path(cache_path)
    expected_source = source_audio_provenance(source)

    if cache_path.exists():
        if not cache_path.is_file():
            raise ValueError(f"Audio cache is not a file: {cache_path}")
        if not provenance_path.is_file():
            raise ValueError(
                f"Audio cache has no provenance sidecar: {provenance_path}"
            )
        try:
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Audio cache provenance is unreadable: {provenance_path}"
            ) from error
        if provenance.get("source") != expected_source:
            raise ValueError(
                "Audio cache provenance does not match the requested source; "
                "use a new cache path for this run"
            )
        title = str(provenance.get("title") or "transcription")
        LOGGER.info("Reusing verified extracted audio from %s", cache_path)
        return title

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    title = prepare_audio(source, cache_path)
    if not cache_path.is_file():
        raise RuntimeError(f"Audio extraction did not create cache file: {cache_path}")
    provenance_path.write_text(
        json.dumps(
            {"schema_version": 1, "source": expected_source, "title": title},
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    LOGGER.info("Cached extracted audio with provenance at %s", cache_path)
    return title


def mute_audio_intervals(
    input_path: Path,
    output_path: Path,
    intervals: Sequence[tuple[float, float]],
) -> None:
    """Replace selected time ranges with silence without changing duration."""
    from pydub import AudioSegment

    LOGGER.info("Muting %d audio interval(s)", len(intervals))
    audio = AudioSegment.from_file(input_path)
    for start, end in intervals:
        start_ms = round(start * 1000)
        end_ms = round(end * 1000)
        silence = AudioSegment.silent(duration=end_ms - start_ms)
        audio = audio[:start_ms] + silence + audio[end_ms:]
    audio.export(output_path, format=output_path.suffix.lstrip("."))


def separate_audio(
    input_path: Path,
    model_name: str,
    models_dir: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    """Separate audio and return ``(vocals, instrumental)`` paths."""
    try:
        input_path = Path(input_path)
    except TypeError as error:
        raise TypeError(
            "audio separation input must be a filesystem path, "
            f"not {type(input_path).__name__}"
        ) from error
    if not input_path.is_file():
        raise FileNotFoundError(f"Audio separation input does not exist: {input_path}")

    from audio_separator.separator import Separator

    output_dir.mkdir(parents=True, exist_ok=True)
    LOGGER.info("Separating vocals with %s", model_name)
    separator = Separator(
        model_file_dir=str(models_dir),
        output_dir=str(output_dir),
        output_format="WAV",
        sample_rate=16_000,
    )
    separator.load_model(model_name)
    result_paths = [Path(path) for path in separator.separate(str(input_path))]
    result_paths = [path if path.is_absolute() else output_dir / path for path in result_paths]

    vocals = next(
        (path for path in result_paths if separator_stem_kind(path) == "vocals"),
        None,
    )
    instrumental = next(
        (
            path
            for path in result_paths
            if separator_stem_kind(path) in {"instrumental", "other"}
        ),
        None,
    )
    if vocals is None or instrumental is None:
        names = ", ".join(path.name for path in result_paths)
        raise RuntimeError(f"Separator did not produce the expected stems: {names}")
    return vocals, instrumental


def apply_source_separation(
    input_path: Path,
    mode: str,
    models_dir: Path,
    work_dir: Path,
) -> Path:
    """Run the requested separator stages and return the final vocal track."""
    stages = {
        "none": (),
        "uvr": ("uvr",),
        "melband": ("melband",),
        "both": ("uvr", "melband"),
    }[mode]
    current_input = input_path
    for index, stage in enumerate(stages, start=1):
        stage_dir = work_dir / f"separation-{index}-{stage}"
        current_input, _ = separate_audio(
            current_input,
            SEPARATOR_MODELS[stage],
            models_dir,
            stage_dir,
        )
    return current_input


def transcribe_audio(
    audio_path: Path,
    *,
    model_size: str,
    device: str,
    compute_type: str,
    language: str | None,
    initial_prompt: str | None,
    vad_filter: bool,
    chunk_length: int,
    vad_threshold: float = 0.35,
    vad_min_speech_ms: int = 200,
    vad_min_silence_ms: int = 500,
) -> list[SubtitleSegment]:
    """Transcribe an audio file and return materialized subtitle segments."""
    import torch
    from faster_whisper import WhisperModel
    from tqdm import tqdm

    LOGGER.info("Loading Whisper model %s on %s", model_size, device)
    model = WhisperModel(model_size, device=device, compute_type=compute_type)
    try:
        raw_segments, info = model.transcribe(
            str(audio_path),
            vad_filter=vad_filter,
            vad_parameters=(
                {
                    "threshold": vad_threshold,
                    "min_speech_duration_ms": vad_min_speech_ms,
                    "min_silence_duration_ms": vad_min_silence_ms,
                    "speech_pad_ms": 500,
                }
                if vad_filter
                else None
            ),
            task="transcribe",
            language=language,
            initial_prompt=initial_prompt,
            chunk_length=chunk_length,
            # Long recordings can otherwise carry a bad decode into later windows.
            condition_on_previous_text=False,
            word_timestamps=True,
            hallucination_silence_threshold=2.0,
            no_speech_threshold=0.5,
        )
        LOGGER.info(
            "Transcribing %.1f seconds (language=%s, probability=%.3f)",
            info.duration,
            info.language,
            info.language_probability,
        )
        segments: list[SubtitleSegment] = []
        last_end = 0.0
        with tqdm(total=info.duration, unit=" audio seconds") as progress:
            for segment in raw_segments:
                segments.append(
                    SubtitleSegment(segment.start, segment.end, segment.text.lstrip())
                )
                progress.update(max(0.0, segment.end - last_end))
                last_end = max(last_end, segment.end)
            progress.update(max(0.0, info.duration - last_end))
        return segments
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def format_srt_timestamp(seconds: float) -> str:
    """Convert seconds to an SRT timestamp."""
    hours, remainder = divmod(max(0.0, seconds), 3600)
    minutes, remainder = divmod(remainder, 60)
    whole_seconds = int(remainder)
    milliseconds = math.floor((remainder - whole_seconds) * 1000)
    return f"{int(hours):02}:{int(minutes):02}:{whole_seconds:02},{milliseconds:03}"


def format_display_timestamp(seconds: float) -> str:
    """Format seconds as a compact clock timestamp for log messages."""
    hours, remainder = divmod(max(0.0, seconds), 3600)
    minutes, remainder = divmod(remainder, 60)
    return f"{int(hours):02}:{int(minutes):02}:{remainder:06.3f}"


def offset_segments(
    segments: Iterable[SubtitleSegment], offset: float
) -> list[SubtitleSegment]:
    """Move subtitle timestamps by *offset* seconds."""
    return [
        SubtitleSegment(segment.start + offset, segment.end + offset, segment.text)
        for segment in segments
    ]


def write_srt(segments: Iterable[SubtitleSegment], output_path: Path) -> None:
    """Write subtitle segments in SubRip format."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="\n") as output:
        for index, segment in enumerate(segments, start=1):
            output.write(f"{index}\n")
            output.write(
                f"{format_srt_timestamp(segment.start)} --> "
                f"{format_srt_timestamp(segment.end)}\n"
            )
            output.write(f"{segment.text}\n\n")


def apply_speaker_attribution(
    segments: Sequence[SubtitleSegment],
    audio_path: Path,
    reference_srt: Path,
    *,
    timeline_offset: float,
    min_confidence: float,
    min_margin: float,
    unknown_prefix: str = "(unknown speaker)",
) -> tuple[list[SubtitleSegment], dict[str, object]]:
    """Optionally color ASR evidence using episode-local official speaker cues."""
    from speaker_attribution import (
        build_report,
        styled_text,
        train_attributor,
    )

    attributor = train_attributor(
        audio_path,
        reference_srt,
        timeline_offset=timeline_offset,
        min_confidence=min_confidence,
        min_margin=min_margin,
    )
    predictions = [
        attributor.predict(segment.start, segment.end, segment.text)
        for segment in segments
    ]
    attributed = [
        SubtitleSegment(
            segment.start,
            segment.end,
            styled_text(segment.text, prediction, unknown_prefix),
        )
        for segment, prediction in zip(segments, predictions)
    ]
    return attributed, build_report(attributor, predictions, unknown_prefix)


def parse_interval(value: str) -> tuple[float, float]:
    """Parse a CLI interval in START:END seconds format."""
    try:
        start_text, end_text = value.split(":", maxsplit=1)
        start, end = float(start_text), float(end_text)
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected START:END in seconds") from error
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError("interval must satisfy 0 <= START < END")
    return start, end


def parse_timestamp(value: str) -> float:
    """Parse SECONDS, MM:SS, or HH:MM:SS into seconds."""
    try:
        parts = value.strip().split(":")
        if not 1 <= len(parts) <= 3 or any(part == "" for part in parts):
            raise ValueError
        numbers = [float(part) for part in parts]
        if any(not math.isfinite(number) or number < 0 for number in numbers):
            raise ValueError
        if len(numbers) > 1 and numbers[-1] >= 60:
            raise ValueError
        if len(numbers) == 3 and numbers[-2] >= 60:
            raise ValueError
        seconds = sum(number * (60 ** index) for index, number in enumerate(reversed(numbers)))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "expected non-negative SECONDS, MM:SS, or HH:MM:SS"
        ) from error
    return seconds


def safe_filename(value: str) -> str:
    """Sanitize a generated title for use as a local filename."""
    from yt_dlp.utils import sanitize_filename

    return sanitize_filename(value, restricted=False) or "transcription"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Transcribe local media or a YouTube video to an SRT file."
    )
    parser.add_argument("source", help="local media path or YouTube URL")
    parser.add_argument("-o", "--output", type=Path, help="output SRT path")
    parser.add_argument(
        "--audio-cache",
        type=Path,
        help=(
            "run-local extracted audio path; create once and reuse for bounded "
            "windows after verifying its source-provenance sidecar"
        ),
    )
    parser.add_argument("--language", default="ja", help="language code; use 'auto' to detect")
    parser.add_argument(
        "--initial-prompt",
        help=(
            "Whisper context prompt (default: '<Language> [CC]' derived from "
            "--language; pass an empty string to disable)"
        ),
    )
    parser.add_argument("--model", default=DEFAULT_WHISPER_MODEL, help="Whisper model name or path")
    parser.add_argument("--device", default="cuda", help="Whisper device")
    parser.add_argument("--compute-type", default="float16", help="Whisper compute type")
    parser.add_argument("--chunk-length", type=int, default=15, help="chunk length in seconds")
    parser.add_argument(
        "--start",
        type=parse_timestamp,
        metavar="TIME",
        help="start subtitling at TIME (seconds, MM:SS, or HH:MM:SS)",
    )
    parser.add_argument(
        "--end",
        type=parse_timestamp,
        metavar="TIME",
        help="stop subtitling at TIME (seconds, MM:SS, or HH:MM:SS)",
    )
    parser.add_argument(
        "--separate",
        choices=("none", "uvr", "melband", "both"),
        default="both",
        help="vocal-isolation stages to apply (default: both)",
    )
    parser.add_argument(
        "--separator-models-dir",
        type=Path,
        default=DEFAULT_SEPARATOR_MODELS_DIR,
        help="directory containing audio-separator models",
    )
    parser.add_argument(
        "--mute",
        action="append",
        type=parse_interval,
        default=[],
        metavar="START:END",
        help="replace an interval, in seconds, with silence; repeat as needed",
    )
    parser.add_argument("--no-vad", action="store_true", help="disable voice activity detection")
    parser.add_argument(
        "--vad-threshold",
        type=float,
        default=0.35,
        help="Silero speech probability threshold (default: 0.35; lower is more sensitive)",
    )
    parser.add_argument(
        "--vad-min-speech-ms",
        type=int,
        default=200,
        help="discard detected speech shorter than this many milliseconds (default: 200)",
    )
    parser.add_argument(
        "--vad-min-silence-ms",
        type=int,
        default=500,
        help="silence required to split speech regions, in milliseconds (default: 500)",
    )
    parser.add_argument(
        "--speaker-reference-srt",
        type=Path,
        help="experimental: learn episode speakers from safe colored official cues",
    )
    parser.add_argument(
        "--speaker-report",
        type=Path,
        help="JSON diagnostics path (default: output path with .speakers.json suffix)",
    )
    parser.add_argument(
        "--speaker-min-confidence",
        type=float,
        default=0.80,
        help="minimum KNN speaker probability (default: 0.80)",
    )
    parser.add_argument(
        "--speaker-min-margin",
        type=float,
        default=0.20,
        help="minimum confidence lead over the second speaker (default: 0.20)",
    )
    parser.add_argument(
        "--speaker-unknown-prefix",
        default="(unknown speaker)",
        help=(
            "prefix for speech whose speaker is rejected; use an empty string "
            "to leave it unmarked (default: (unknown speaker))"
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.chunk_length <= 0:
        raise ValueError("--chunk-length must be greater than zero")
    if args.end is not None and args.end <= (args.start or 0.0):
        raise ValueError("--end must be greater than --start")
    if not 0.0 <= args.vad_threshold <= 1.0:
        raise ValueError("--vad-threshold must be between 0 and 1")
    if args.vad_min_speech_ms < 0 or args.vad_min_silence_ms < 0:
        raise ValueError("VAD durations must not be negative")
    if not 0.0 <= args.speaker_min_confidence <= 1.0:
        raise ValueError("--speaker-min-confidence must be between 0 and 1")
    if not 0.0 <= args.speaker_min_margin <= 2.0:
        raise ValueError("--speaker-min-margin must be between 0 and 2")

    language = None if args.language.lower() == "auto" else args.language.lower()
    initial_prompt = resolve_initial_prompt(language, args.initial_prompt)
    LOGGER.info("Using Whisper initial prompt: %r", initial_prompt)

    with tempfile.TemporaryDirectory(prefix="transcription-") as temp_dir:
        work_dir = Path(temp_dir)
        if args.audio_cache is not None:
            extracted_audio = args.audio_cache
            title = prepare_audio_with_cache(args.source, extracted_audio)
        else:
            extracted_audio = work_dir / "audio.mp3"
            title = prepare_audio(args.source, extracted_audio)

        prepared_audio = extracted_audio
        if args.start is not None or args.end is not None:
            ranged_audio = work_dir / "audio-range.mp3"
            extract_audio_range(
                prepared_audio,
                ranged_audio,
                start=args.start,
                end=args.end,
            )
            prepared_audio = ranged_audio

        if args.mute:
            muted_audio = work_dir / "audio-muted.mp3"
            mute_audio_intervals(prepared_audio, muted_audio, args.mute)
            prepared_audio = muted_audio

        transcription_audio = apply_source_separation(
            prepared_audio,
            args.separate,
            args.separator_models_dir.expanduser().resolve(),
            work_dir,
        )
        segments = transcribe_audio(
            transcription_audio,
            model_size=args.model,
            device=args.device,
            compute_type=args.compute_type,
            language=language,
            initial_prompt=initial_prompt,
            vad_filter=not args.no_vad,
            chunk_length=args.chunk_length,
            vad_threshold=args.vad_threshold,
            vad_min_speech_ms=args.vad_min_speech_ms,
            vad_min_silence_ms=args.vad_min_silence_ms,
        )
        timeline_offset = args.start or 0.0
        if timeline_offset:
            segments = offset_segments(segments, timeline_offset)

        output_path = args.output or Path.cwd() / f"{safe_filename(title)}.srt"
        output_path = output_path.expanduser().resolve()
        if args.speaker_reference_srt is not None:
            segments, speaker_report = apply_speaker_attribution(
                segments,
                transcription_audio,
                args.speaker_reference_srt.expanduser().resolve(),
                timeline_offset=timeline_offset,
                min_confidence=args.speaker_min_confidence,
                min_margin=args.speaker_min_margin,
                unknown_prefix=args.speaker_unknown_prefix,
            )
            from speaker_attribution import write_report

            report_path = args.speaker_report or output_path.with_suffix(
                ".speakers.json"
            )
            report_path = report_path.expanduser().resolve()
            write_report(speaker_report, report_path)
            LOGGER.info("Wrote speaker-attribution diagnostics to %s", report_path)
        write_srt(segments, output_path)
        LOGGER.info("Wrote %d subtitle segments to %s", len(segments), output_path)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        LOGGER.error("Interrupted")
        raise SystemExit(130) from None
