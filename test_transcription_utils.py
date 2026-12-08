import argparse
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import transcription_utils as transcription
from speaker_diarization import EMBEDDING_MODEL, assign_speakers
from speaker_attribution import (
    DEFAULT_SPEAKER,
    ReferenceCue,
    SpeakerPrediction,
    SpeakerColorModel,
    exclude_overlapping_references,
    parse_reference_srt,
    parse_srt_spans,
    speaker_plot_cues,
    styled_text,
    train_attributor,
)


class SpeakerPlotTests(unittest.TestCase):
    @patch("faster_whisper.audio.decode_audio")
    def test_insufficient_references_are_rejected_before_decoding(self, decode) -> None:
        with tempfile.TemporaryDirectory() as folder:
            reference = Path(folder) / "reference.srt"
            reference.write_text("1\n00:00:00,000 --> 00:00:02,000\nOne speaker.\n",
                                 encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "at least two labels"):
                train_attributor(Path("source.mp4"), reference)
        decode.assert_not_called()

    @patch("sklearn.manifold.TSNE")
    @patch("speaker_attribution.train_attributor")
    def test_projection_preserves_rejection_and_cues_without_features(self, train, tsne) -> None:
        import numpy as np

        model = SpeakerColorModel(np.array([[0., 0.], [1., 1.]]), ["#ff0000", "#00ff00"],
                                  min_confidence=0.8, min_margin=0.2)
        train.return_value = SimpleNamespace(
            model=model,
            reference_cues=(ReferenceCue("1", 0, 1, "#ff0000", "Reference one"),
                            ReferenceCue("2", 1, 2, "#00ff00", "Reference two")),
            predict_with_feature=lambda start, end, text: (
                SpeakerPrediction(start, end, text, "#ff0000", 0.6, 0.2, False, "below_threshold"),
                np.array([0.3, 0.3]),
            ) if text == "Uncertain" else (
                SpeakerPrediction(start, end, text, None, None, None, False, "too_short"),
                None,
            ),
        )
        tsne.return_value.fit_transform.return_value = np.array([[0, 0], [1, 1], [2, 2]])
        samples = speaker_plot_cues(Path("source.mp4"), Path("reference.srt"), [
            transcription.SubtitleCue("1", 2, 3, "Uncertain"),
            transcription.SubtitleCue("2", 3, 3.2, "Short"),
        ])
        self.assertEqual([sample.identifier for sample in samples], ["1", "2", "1", "2"])
        self.assertEqual([sample.position for sample in samples], [(0., 0.), (1., 1.), (2., 2.), None])
        self.assertEqual(samples[0].prediction.label, "#ff0000")
        self.assertFalse(samples[2].prediction.accepted)
        self.assertEqual(samples[3].prediction.reason, "too_short")
        np.testing.assert_allclose(tsne.return_value.fit_transform.call_args.args[0],
                                   [[-1., -1.], [1., 1.], [-0.4, -0.4]])


class AnonymousSpeakerTests(unittest.TestCase):
    @patch("sherpa_onnx.FastClustering")
    @patch("sherpa_onnx.SpeakerEmbeddingExtractor")
    @patch("speaker_diarization.extract_cue_audio")
    def test_extracts_only_official_cues_and_groups_embeddings_together(
        self, extract_audio, make_extractor, make_cluster,
    ) -> None:
        import numpy as np

        cue = transcription.SubtitleCue
        media = Path("video.mp4")
        official = [
            cue("5", 10, 12, '<font color="#ff0000">Hello there.</font>\nGood evening.'),
            cue("9", 15, 16, "Silence."),
            cue("10", 20, 20.2, "Short."),
            cue("11", 30, 31, "Same speaker."),
            cue("12", 40, 41, "Another speaker."),
        ]
        extract_audio.side_effect = [
            np.ones(32000), np.zeros(16000), np.ones(16000), np.ones(16000),
        ]
        extractor = make_extractor.return_value
        extractor.is_ready.return_value = True
        extractor.compute.side_effect = [[1, 0], [1, 0], [0, 1]]
        make_cluster.return_value.return_value = [17, 17, 9]
        with tempfile.TemporaryDirectory() as folder, patch.dict(
            os.environ, {"SUBTITLE_DIARIZATION_MODELS": folder}
        ):
            (Path(folder) / EMBEDDING_MODEL).touch()
            result = assign_speakers(media, official, progress=lambda _: None)
        self.assertEqual(extract_audio.call_args_list, [
            call(media, 10, 12), call(media, 15, 16), call(media, 30, 31), call(media, 40, 41),
        ])
        self.assertEqual([cue.label for cue in result],
                         ["Speaker 1", "Unknown", "Unknown", "Speaker 1", "Speaker 2"])
        self.assertEqual([(cue.start, cue.end) for cue in result],
                         [(cue.start, cue.end) for cue in official])
        self.assertEqual(result[0].text, '<font color="#ff0000">Hello there.</font>\nGood evening.')
        make_cluster.return_value.assert_called_once()
        np.testing.assert_array_equal(make_cluster.return_value.call_args.args[0],
                                      [[1, 0], [1, 0], [0, 1]])

    def test_word_timing_sidecar_uses_original_timeline_and_matches_srt_hash(self) -> None:
        word = transcription.SubtitleWord(0.5, 1, "Hello")
        segments = transcription.offset_segments(
            [transcription.SubtitleSegment(0, 1, "Hello", (word,))], 30
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "transcript.srt"
            transcription.write_srt(segments, path)
            transcription.write_word_timings(segments, path)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(transcription.read_word_timings(path, digest, 1),
                             ((transcription.SubtitleWord(30.5, 31, "Hello"),),))
            self.assertEqual(transcription.read_word_timings(path, "different", 1), ())

            confidence = transcription.SubtitleConfidence(-0.4, 0.1)
            segments = transcription.offset_segments([transcription.SubtitleSegment(
                0, 1, "Hello", (transcription.SubtitleWord(0.5, 1, "Hello", 0.95),), confidence,
            )], 30)
            transcription.write_word_timings(segments, path)
            self.assertEqual(transcription.read_subtitle_diagnostics(path, digest, 1), (
                ((transcription.SubtitleWord(30.5, 31, "Hello", 0.95),),), (confidence,),
            ))


class SubtitleMatchingTests(unittest.TestCase):
    def test_reads_srt_with_crlf_and_preserves_markup(self) -> None:
        cues = transcription.parse_srt(
            "\ufeff7\r\n00:00:02,000 --> 00:00:03,250\r\n"
            "<i>First line</i>\r\nSecond line\r\n\r\n\r\n"
            "9\r\n00:00:04,000 --> 00:00:05,000\r\nNext"
        )
        self.assertEqual(cues[0], transcription.SubtitleCue(
            "7", 2, 3.25, "<i>First line</i>\nSecond line"
        ))
        self.assertEqual(cues[1].identifier, "9")

    def test_rejects_non_srt_and_reversed_timing(self) -> None:
        for text in ("WEBVTT", "1\n00:00:05,000 --> 00:00:04,000\nInvalid"):
            with self.subTest(text=text):
                with self.assertRaises(ValueError):
                    transcription.parse_srt(text)

    def test_groups_adjacent_transcript_cues(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("5", 10, 14, "<i>Where are we going now?</i>")]
        transcript = [cue("8", 10, 12, "Where are we"), cue("9", 12, 14, "going now.")]
        matches = transcription.match_subtitle_cues(official, transcript)
        self.assertEqual(matches[0].transcript_rows, (0, 1))
        self.assertTrue(matches[0].automatic)

    def test_links_fuzzy_text_despite_an_inserted_word(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("1", 10, 12, "Shut the door, please.")]
        transcript = [cue("1", 10, 12, "Shut the back door please.")]
        match = transcription.match_subtitle_cues(official, transcript)[0]
        self.assertEqual(match.transcript_rows, (0,))
        self.assertTrue(match.automatic)

    def test_long_transcript_cue_can_link_to_multiple_official_rows(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("1", 0, 2, "Put the kettle on."), cue("2", 2, 4, "I need some tea.")]
        transcript = [cue("1", 0, 4, "Put the kettle on, I need some tea.")]
        matches = transcription.match_subtitle_cues(official, transcript)
        self.assertEqual({row: match.transcript_rows for row, match in matches.items()},
                         {0: (0,), 1: (0,)})
        self.assertTrue(all(match.automatic for match in matches.values()))

    def test_links_overlapping_official_lines_to_distinct_transcript_cues(self) -> None:
        cue = transcription.SubtitleCue
        official = [
            cue("5", 28.640, 32, "To nie była moja wina."),
            cue("6", 28.640, 32, '<font color="#16F158">To była wina zaspy.</font>'),
        ]
        transcript = [
            cue("7", 28.120, 29.460, "Ale to nie była moja wina."),
            cue("8", 29.539, 29.839, "No nie."),
            cue("9", 30, 31.179, "To była wina Zaspy."),
            cue("10", 31.839, 32.240, "Oczywiście."),
        ]
        matches = transcription.match_subtitle_cues(official, transcript)
        self.assertEqual(matches[0].transcript_rows, (0,))
        self.assertEqual(matches[1].transcript_rows, (2,))
        self.assertTrue(all(match.automatic for match in matches.values()))

    def test_exact_phrase_does_not_link_an_unrelated_neighbor(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("16", 74.560, 76.680, "Czekam na dobry wiatr.")]
        transcript = [
            cue("15", 74.060, 75.459, "Czekam na dobry wiatr."),
            cue("16", 75.819, 77.879, "I poszedł!"),
        ]
        match = transcription.match_subtitle_cues(official, transcript)[0]
        self.assertEqual(match.transcript_rows, (0,))
        self.assertTrue(match.automatic)

    def test_links_exact_lines_inside_longer_asr_cues(self) -> None:
        cue = transcription.SubtitleCue
        official = [
            cue("6", 119.64, 124.88, "Ciągle mi o tym szef przypomina.\nMój też często to powtarza."),
            cue("7", 133.64, 136.6, "Może serniczka?\nGrzech nie spróbować."),
        ]
        transcript = [
            cue("8", 114.87, 122.43, "Z ludźmi pracuję, prezencję muszę trzymać, formę, ciągle mi o tym szef przypomina."),
            cue("9", 122.67, 124.17, "Mój też czas to to powtarza."),
            cue("10", 124.81, 134.24, "No właśnie. Może serniczka?"),
            cue("11", 135.34, 136.78, "Słowo, że grzej nie spróbować."),
        ]
        matches = transcription.match_subtitle_cues(official, transcript)
        self.assertEqual(matches[0].transcript_rows, (0, 1))
        self.assertEqual(matches[1].transcript_rows, (2, 3))
        self.assertTrue(all(match.automatic for match in matches.values()))

    def test_links_a_transcript_phrase_inside_an_official_cue_when_times_overlap(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("1", 10, 14, "Nie wiem, czy mam zadzwonić jutro o tej samej porze.")]
        transcript = [cue("2", 11, 12, "Zadzwonić jutro.")]
        match = transcription.match_subtitle_cues(official, transcript)[0]
        self.assertEqual(match.transcript_rows, (0,))
        self.assertTrue(match.automatic)

        transcript.append(cue("3", 12, 13, "Zadzwonić jutro."))
        self.assertFalse(transcription.match_subtitle_cues(official, transcript)[0].automatic)
        self.assertFalse(transcription.match_subtitle_cues(
            official, [cue("2", 8.5, 9.5, "Zadzwonić jutro.")],
        )[0].automatic)

    def test_groups_speech_across_a_pause_within_one_official_cue(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("9", 139.96, 145.48, "Jak miałbym grzeszyć, to spróbuję.\nProszę.")]
        transcript = [
            cue("13", 139.979, 141.58, "Jak nie obrę grzesić, to może spróbuję."),
            cue("14", 144.81, 145.25, "Proszę."),
        ]
        match = transcription.match_subtitle_cues(official, transcript)[0]
        self.assertEqual(match.transcript_rows, (0, 1))
        self.assertTrue(match.automatic)

    def test_group_can_extend_a_good_match_with_a_fuzzy_ending(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue(
            "12", 158.32, 165.44,
            '<font color="aqua">Mamusia robi jeszcze taki sernik</font>\n'
            '<font color="aqua">z polewą czekoladową. Niebo w gębie.</font>',
        )]
        transcript = [
            cue("20", 156.909, 157.61, "Bardzo dobre."),
            cue("21", 160.93, 164.61, "Mamusia robi taki sernik z polerą czekoladową, koniecznie koszką."),
            cue("22", 164.669, 165.629, "Nie bo w dębie."),
            cue("23", 166.75, 167.59, "Dobry, dobry."),
        ]
        match = transcription.match_subtitle_cues(official, transcript)[0]
        self.assertEqual([transcript[row].identifier for row in match.transcript_rows], ["21", "22"])
        self.assertTrue(match.automatic)

    def test_links_exact_greeting_across_a_small_gap(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("18", 80.920, 82.4, "Cześć!")]
        transcript = [
            cue("18", 79.260, 80.299, "Cześć!"),
            cue("19", 81.519, 84.099, "Cześć. Cześć. Uwaga."),
        ]
        match = transcription.match_subtitle_cues(official, transcript)[0]
        self.assertEqual(match.transcript_rows, (0,))
        self.assertTrue(match.automatic)

    def test_larger_gap_needs_review_even_for_an_exact_match(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("1", 10, 11, "Cześć!")]
        transcript = [cue("1", 12, 12.5, "Cześć!")]
        self.assertFalse(transcription.match_subtitle_cues(official, transcript)[0].automatic)

    def test_repeated_timed_words_remain_ambiguous(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("1", 10, 12, "Yes.")]
        transcript = [cue("1", 10, 11, "Yes."), cue("2", 11, 12, "Yes.")]
        matches = transcription.match_subtitle_cues(official, transcript)
        self.assertFalse(matches[0].automatic)

    def test_distant_lookalike_is_not_a_candidate(self) -> None:
        cue = transcription.SubtitleCue
        official = [cue("1", 10, 12, "Turn the lights out.")]
        transcript = [cue("1", 40, 42, "Turn the lights out.")]
        self.assertEqual(transcription.match_subtitle_cues(official, transcript), {})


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

    def test_cohere_uses_silero_chunks_and_offsets_cues_and_words(self) -> None:
        import numpy as np

        audio = np.zeros(48_000, dtype=np.float32)
        regions = [{"start": 4_000, "end": 16_000}, {"start": 24_000, "end": 40_000}]

        def decode_chunks(command, **kwargs):
            np.testing.assert_array_equal(np.load(command[-3]), audio)
            self.assertEqual(json.loads(kwargs["input"]), [[4_000, 16_000], [24_000, 40_000]])
            self.assertEqual(command[-2:], ["auto", "pl"])
            return SimpleNamespace(stdout=json.dumps([
                {"text": "Dzień dobry.", "words": [["Dzień", [0.125, 0.250]], ["dobry.", [0.250, 0.625]]],
                 "fully_aligned": True},
                {"text": "Do widzenia.", "words": [["Do", [0.125, 0.250]]], "fully_aligned": False},
            ]))

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "transcript.srt"
            with (
                patch("transcription_utils.prepare_audio", return_value="episode"),
                patch("transcription_utils.extract_audio_range"),
                patch("transcription_utils.apply_source_separation", return_value=Path("vocals.wav")),
                patch("transcription_utils.cohere_python", return_value=Path("worker-python")),
                patch("faster_whisper.audio.decode_audio", return_value=audio) as decode,
                patch("faster_whisper.vad.get_speech_timestamps", return_value=regions) as vad,
                patch("transcription_utils.subprocess.run", side_effect=decode_chunks),
            ):
                transcription.main([
                    "video.mp4", "--asr", "cohere", "--save-word-timings",
                    "--start", "60", "--end", "63", "--chunk-length", "20", "-o", str(output),
                ])
            cues = transcription.parse_srt(output.read_text(encoding="utf-8"))
            words = transcription.read_word_timings(
                output, hashlib.sha256(output.read_bytes()).hexdigest(), len(cues),
            )
        decode.assert_called_once_with("vocals.wav", sampling_rate=16_000)
        self.assertEqual(vad.call_args.args[1].max_speech_duration_s, 20)
        self.assertEqual([(cue.start, cue.end, cue.text) for cue in cues], [
            (60.375, 60.875, "Dzień dobry."), (61.5, 62.5, "Do widzenia."),
        ])
        self.assertEqual(words[0][0], transcription.SubtitleWord(60.375, 60.5, "Dzień"))

    def test_cohere_splits_aligned_cues_at_a_pause(self) -> None:
        words = (
            transcription.SubtitleWord(0.1, 0.4, "Dzień"),
            transcription.SubtitleWord(0.4, 0.7, "dobry."),
            transcription.SubtitleWord(1.5, 2.0, "Cześć!"),
        )
        self.assertEqual(
            transcription.cohere_cues("Dzień dobry. Cześć!", words, retain_words=True),
            [
                transcription.SubtitleSegment(0.1, 0.7, "Dzień dobry.", words[:2]),
                transcription.SubtitleSegment(1.5, 2.0, "Cześć!", words[2:]),
            ],
        )

    def test_saves_the_same_preprocessed_audio_used_for_transcription(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            processed = root / "vocals.wav"
            processed.write_bytes(b"final separation output")
            output = root / "transcript.srt"
            with (
                patch("transcription_utils.prepare_audio", return_value="episode"),
                patch("transcription_utils.apply_source_separation", return_value=processed),
                patch("transcription_utils.transcribe_audio", return_value=[]) as transcribe,
            ):
                transcription.main(["video.mp4", "-o", str(output), "--save-transcription-audio"])
            self.assertEqual(transcribe.call_args.args[0], processed)
            self.assertEqual(output.with_suffix(".audio").read_bytes(), processed.read_bytes())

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
