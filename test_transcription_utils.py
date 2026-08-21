import argparse
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import transcription_utils as transcription
from speaker_attribution import (
    DEFAULT_SPEAKER,
    SpeakerPrediction,
    SpeakerColorModel,
    exclude_overlapping_references,
    parse_reference_srt,
    parse_srt_spans,
    styled_text,
)


class TranscriptionUtilsTests(unittest.TestCase):
    def test_derives_language_specific_closed_caption_prompt(self) -> None:
        self.assertEqual(transcription.default_initial_prompt("da"), "Danish [CC]")
        self.assertEqual(transcription.default_initial_prompt("PL"), "Polish [CC]")

    def test_explicit_initial_prompt_overrides_closed_caption_default(self) -> None:
        self.assertEqual(
            transcription.resolve_initial_prompt("da", "Danish names: Varnæs"),
            "Danish names: Varnæs",
        )
        self.assertEqual(transcription.resolve_initial_prompt("da", ""), "")

    def test_auto_language_has_no_derived_initial_prompt(self) -> None:
        self.assertIsNone(transcription.default_initial_prompt(None))

    def test_rejects_unknown_language_for_derived_prompt(self) -> None:
        with self.assertRaisesRegex(ValueError, "cannot derive"):
            transcription.default_initial_prompt("invalid")

    @patch("transcription_utils.write_srt")
    @patch("transcription_utils.transcribe_audio", return_value=[])
    @patch("transcription_utils.apply_source_separation", return_value=Path("vocals.wav"))
    @patch("transcription_utils.prepare_audio", return_value="episode")
    def test_main_passes_derived_prompt_to_whisper(
        self, prepare_audio, apply_source_separation, transcribe_audio, write_srt
    ) -> None:
        transcription.main(
            ["video.mp4", "--language", "da", "--separate", "none", "-o", "result.srt"]
        )

        self.assertEqual(transcribe_audio.call_args.kwargs["language"], "da")
        self.assertEqual(
            transcribe_audio.call_args.kwargs["initial_prompt"], "Danish [CC]"
        )

    def test_recognizes_supported_youtube_urls(self) -> None:
        self.assertTrue(transcription.is_youtube_url("https://youtu.be/example"))
        self.assertTrue(
            transcription.is_youtube_url("https://www.youtube.com/watch?v=example")
        )
        self.assertFalse(transcription.is_youtube_url("https://example.com/video"))

    def test_parses_mute_interval(self) -> None:
        self.assertEqual(transcription.parse_interval("1.5:3"), (1.5, 3.0))

        with self.assertRaisesRegex(argparse.ArgumentTypeError, "0 <= START < END"):
            transcription.parse_interval("3:1")

    def test_formats_srt_timestamp(self) -> None:
        self.assertEqual(transcription.format_srt_timestamp(3661.2349), "01:01:01,234")
        self.assertEqual(transcription.format_srt_timestamp(-1), "00:00:00,000")

    def test_parses_timestamps(self) -> None:
        self.assertEqual(transcription.parse_timestamp("90.5"), 90.5)
        self.assertEqual(transcription.parse_timestamp("01:30.5"), 90.5)
        self.assertEqual(transcription.parse_timestamp("1:02:03"), 3723.0)

        for invalid in ("", "-1", "nan", "inf", "1:60", "1:60:00", "not-a-time"):
            with self.subTest(invalid=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    transcription.parse_timestamp(invalid)

    def test_rejects_end_before_start(self) -> None:
        with self.assertRaisesRegex(ValueError, "--end must be greater"):
            transcription.main(["video.mp4", "--start", "2:00", "--end", "1:00"])

    def test_rejects_invalid_vad_settings(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            transcription.main(["video.mp4", "--vad-threshold", "1.1"])
        with self.assertRaisesRegex(ValueError, "must not be negative"):
            transcription.main(["video.mp4", "--vad-min-silence-ms", "-1"])

    def test_rejects_invalid_speaker_thresholds(self) -> None:
        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            transcription.main(
                ["video.mp4", "--speaker-min-confidence", "1.1"]
            )
        with self.assertRaisesRegex(ValueError, "between 0 and 2"):
            transcription.main(["video.mp4", "--speaker-min-margin", "-0.1"])

    def test_offsets_segments_to_original_timeline(self) -> None:
        result = transcription.offset_segments(
            [transcription.SubtitleSegment(0.25, 1.5, "Example")], 120.0
        )

        self.assertEqual(
            result,
            [transcription.SubtitleSegment(120.25, 121.5, "Example")],
        )

    @patch("transcription_utils.subprocess.run")
    def test_extracts_requested_audio_range(self, run) -> None:
        transcription.extract_audio_range(
            Path("input.mp3"), Path("range.mp3"), start=60.0, end=90.5
        )

        self.assertEqual(
            run.call_args.args[0],
            [
                "ffmpeg", "-y", "-ss", "60.0", "-i", "input.mp3",
                "-t", "30.5", "-vn", "-q:a", "0", "range.mp3",
            ],
        )
        self.assertTrue(run.call_args.kwargs["check"])

    @patch("transcription_utils.write_srt")
    @patch("transcription_utils.transcribe_audio", return_value=[])
    @patch("transcription_utils.apply_source_separation", return_value=Path("audio.wav"))
    @patch("transcription_utils.extract_audio_range")
    @patch("transcription_utils.prepare_audio")
    def test_diagnostic_windows_reuse_one_verified_audio_extraction(
        self,
        prepare_audio,
        extract_audio_range,
        apply_source_separation,
        transcribe_audio,
        write_srt,
    ) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "episode.mp4"
            cache = root / "run" / "source-audio.mp3"
            source.write_bytes(b"video")

            def create_cache(_source, output_path):
                output_path.write_bytes(b"audio")
                return "episode"

            prepare_audio.side_effect = create_cache
            common = [
                str(source),
                "--audio-cache",
                str(cache),
                "--language",
                "pl",
                "--separate",
                "none",
            ]
            transcription.main(
                [*common, "--start", "10", "--end", "20", "-o", str(root / "a.srt")]
            )
            transcription.main(
                [*common, "--start", "30", "--end", "40", "-o", str(root / "b.srt")]
            )

            self.assertEqual(prepare_audio.call_count, 1)
            self.assertEqual(extract_audio_range.call_count, 2)
            self.assertTrue(transcription.audio_cache_provenance_path(cache).is_file())

    @patch("transcription_utils.prepare_audio")
    def test_audio_cache_rejects_different_source(self, prepare_audio) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "first.mp4"
            second = root / "second.mp4"
            cache = root / "source-audio.mp3"
            first.write_bytes(b"first")
            second.write_bytes(b"second")

            def create_cache(_source, output_path):
                output_path.write_bytes(b"audio")
                return "episode"

            prepare_audio.side_effect = create_cache
            transcription.prepare_audio_with_cache(str(first), cache)
            with self.assertRaisesRegex(ValueError, "does not match"):
                transcription.prepare_audio_with_cache(str(second), cache)

    def test_writes_srt(self) -> None:
        segments = [transcription.SubtitleSegment(1.25, 2.5, "Example text")]
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "nested" / "result.srt"
            transcription.write_srt(segments, output_path)

            self.assertEqual(
                output_path.read_text(encoding="utf-8"),
                "1\n00:00:01,250 --> 00:00:02,500\nExample text\n\n",
            )

    @patch("transcription_utils.separate_audio")
    def test_both_separation_stages_are_chained(self, separate_audio) -> None:
        first_vocals = Path("uvr-vocals.wav")
        second_vocals = Path("melband-vocals.wav")
        separate_audio.side_effect = [
            (first_vocals, Path("uvr-instrumental.wav")),
            (second_vocals, Path("melband-instrumental.wav")),
        ]

        result = transcription.apply_source_separation(
            Path("input.mp3"),
            "both",
            Path("models"),
            Path("work"),
        )

        self.assertEqual(result, second_vocals)
        self.assertEqual(separate_audio.call_args_list[1].args[0], first_vocals)

    def test_separation_rejects_function_instead_of_audio_path(self) -> None:
        with self.assertRaisesRegex(
            TypeError, "audio separation input must be a filesystem path"
        ):
            transcription.separate_audio(
                transcription.prepare_audio,
                "model.onnx",
                Path("models"),
                Path("work"),
            )

    def test_uses_final_separator_label_for_chained_stems(self) -> None:
        prefix = "audio_(Vocals)_UVR-MDX-NET-Inst_HQ_4"

        self.assertEqual(
            transcription.separator_stem_kind(
                Path(f"{prefix}_(vocals)_melband_roformer.wav")
            ),
            "vocals",
        )
        self.assertEqual(
            transcription.separator_stem_kind(
                Path(f"{prefix}_(other)_melband_roformer.wav")
            ),
            "other",
        )

    def test_reference_parser_excludes_mixed_and_caption_cues(self) -> None:
        sample = """1
00:00:00,000 --> 00:00:02,000
<font color="aqua">Pierwszy głos.</font>

2
00:00:02,100 --> 00:00:04,000
<font color="#00FF00">Drugi głos.</font>

3
00:00:04,100 --> 00:00:06,000
Głos domyślny.

4
00:00:06,100 --> 00:00:08,000
<font color="aqua">Nakłada się.</font>

5
00:00:06,100 --> 00:00:08,000
<font color="#00FF00">Też się nakłada.</font>

6
00:00:08,100 --> 00:00:10,000
<font color="aqua">Jeden.</font>
<font color="#00FF00">Drugi.</font>

7
00:00:10,100 --> 00:00:12,000
<font color="#8080FF">MÓWI PO POLSKU</font>

8
00:00:09,000 --> 00:00:09,800
<font color="aqua">Czysty tekst, ale nakłada się na mieszaną kwestię.</font>
"""
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "reference.srt"
            path.write_text(sample, encoding="utf-8")
            parsed = parse_reference_srt(path)
            spans = parse_srt_spans(path)

        self.assertEqual(
            [cue.label for cue in parsed],
            ["aqua", "#00FF00", DEFAULT_SPEAKER, "aqua", "#00FF00", "aqua"],
        )
        self.assertEqual(
            [
                cue.identifier
                for cue in exclude_overlapping_references(parsed, spans)
            ],
            ["1", "2", "3"],
        )

    def test_speaker_model_uses_confidence_and_margin(self) -> None:
        import numpy as np

        model = SpeakerColorModel(
            np.array(
                [
                    [3.0, 3.0, 0.0],
                    [2.8, 3.2, 0.1],
                    [-3.0, -3.0, 0.0],
                    [-2.8, -3.2, -0.1],
                ]
            ),
            ["aqua", "aqua", "green", "green"],
            min_confidence=0.6,
            min_margin=0.1,
        )

        label, _, _, accepted = model.predict_feature(
            np.array([3.1, 2.9, 0.0])
        )

        self.assertEqual(label, "aqua")
        self.assertTrue(accepted)

    def test_speaker_styling_marks_only_rejected_attributions(self) -> None:
        rejected = SpeakerPrediction(
            start=1.0,
            end=2.0,
            text="Nowa kwestia.",
            label="aqua",
            confidence=0.55,
            margin=0.05,
            accepted=False,
            reason="below confidence threshold",
        )
        accepted_default = SpeakerPrediction(
            start=2.0,
            end=3.0,
            text="Znany głos.",
            label=DEFAULT_SPEAKER,
            confidence=0.9,
            margin=0.5,
            accepted=True,
            reason="accepted",
        )
        accepted_colored = SpeakerPrediction(
            start=3.0,
            end=4.0,
            text="Kolorowy głos.",
            label="aqua",
            confidence=0.9,
            margin=0.5,
            accepted=True,
            reason="accepted",
        )

        self.assertEqual(
            styled_text(rejected.text, rejected),
            "(unknown speaker) Nowa kwestia.",
        )
        self.assertEqual(
            styled_text(rejected.text, rejected, ""),
            "Nowa kwestia.",
        )
        self.assertEqual(styled_text(accepted_default.text, accepted_default), "Znany głos.")
        self.assertEqual(
            styled_text(accepted_colored.text, accepted_colored),
            '<font color="aqua">Kolorowy głos.</font>',
        )


if __name__ == "__main__":
    unittest.main()
