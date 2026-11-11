import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from subtitle_pipeline import (
    CaptionWord,
    SubtitleJobOptions,
    VideoInfo,
    build_cues,
    burn_subtitles,
    create_subtitle_outputs,
    probe_video,
    render_video,
    transcribe_with_subtitle_timestamps,
    words_from_pipeline_output,
    write_ass,
    write_srt,
    write_vtt,
    unique_output_base,
)
from subtitle_styles import (
    SubtitleStyle,
    get_style_preset,
    validate_style,
    with_custom_value,
)


class SubtitlePipelineTests(unittest.TestCase):
    def setUp(self):
        self.words = [
            CaptionWord("Hello", 0.10, 0.35),
            CaptionWord(",", 0.35, 0.38),
            CaptionWord("world", 0.40, 0.72),
            CaptionWord("!", 0.72, 0.76),
            CaptionWord("A", 1.80, 1.95),
            CaptionWord("new", 1.96, 2.15),
            CaptionWord("thought.", 2.16, 2.50),
        ]

    def test_pipeline_output_becomes_words(self):
        result = {
            "chunks": [
                {"text": " hello", "timestamp": (0.1, 0.4)},
                {"text": "world", "timestamp": (0.5, 0.9)},
                {"text": "ignored", "timestamp": (None, None)},
            ]
        }
        words = words_from_pipeline_output(result)
        self.assertEqual([word.text for word in words], ["hello", "world"])
        self.assertEqual(words[1].end, 0.9)

    def test_word_timestamp_transcription_is_sequential(self):
        calls = []

        def transcriber(path, **options):
            calls.append((path, options))
            return {"text": "hello", "chunks": []}

        result = transcribe_with_subtitle_timestamps(transcriber, "audio.wav")
        self.assertEqual(result["text"], "hello")
        self.assertEqual(result["_timestamp_quality"], "word")
        self.assertEqual(calls[0][1]["batch_size"], 1)
        self.assertEqual(calls[0][1]["return_timestamps"], "word")

    def test_timestamp_transcription_reports_progress_for_each_audio_chunk(self):
        calls = []
        progress_values = []
        messages = []

        def transcriber(audio, **options):
            calls.append((audio, options))
            return {
                "text": "chunk",
                "chunks": [{"text": "chunk", "timestamp": (0.0, 1.0)}],
            }

        with patch(
            "subtitle_pipeline._load_subtitle_audio", return_value=([0.0] * 60, 1)
        ):
            result = transcribe_with_subtitle_timestamps(
                transcriber,
                "audio.wav",
                log=messages.append,
                progress=progress_values.append,
            )

        self.assertEqual(progress_values, [50, 100])
        self.assertEqual(len(calls), 2)
        self.assertEqual(calls[0][0]["raw"], [0.0] * 30)
        self.assertEqual(result["chunks"][1]["timestamp"], (30.0, 31.0))
        self.assertIn("Timestamp chunk 2/2 complete.", messages)

    def test_alignment_failure_falls_back_to_segment_timestamps(self):
        timestamp_modes = []
        messages = []

        def transcriber(_path, **options):
            timestamp_modes.append(options["return_timestamps"])
            if options["return_timestamps"] == "word":
                raise RuntimeError("The expanded size of the tensor (71) must match the existing size (74)")
            return {
                "text": "Hello wide world",
                "chunks": [{"text": "Hello wide world", "timestamp": (2.0, 3.2)}],
            }

        result = transcribe_with_subtitle_timestamps(
            transcriber, "audio.wav", log=messages.append
        )
        words = words_from_pipeline_output(result)
        self.assertEqual(timestamp_modes, ["word", True])
        self.assertEqual(result["_timestamp_quality"], "segment_estimated")
        self.assertIn("continuing with segment timestamps", messages[0])
        self.assertEqual([word.text for word in words], ["Hello", "wide", "world"])
        self.assertAlmostEqual(words[0].start, 2.0)
        self.assertAlmostEqual(words[-1].end, 3.2)

    def test_affected_transformers_version_skips_broken_word_alignment(self):
        timestamp_modes = []

        def transcriber(_path, **options):
            timestamp_modes.append(options["return_timestamps"])
            return {
                "text": "Hello world",
                "chunks": [{"text": "Hello world", "timestamp": (0.0, 1.0)}],
            }

        with patch(
            "subtitle_pipeline._supports_whisper_word_timestamps",
            return_value=False,
        ):
            result = transcribe_with_subtitle_timestamps(transcriber, "audio.wav")

        self.assertEqual(result["text"], "Hello world")
        self.assertEqual(result["_timestamp_quality"], "segment_estimated")
        self.assertEqual(timestamp_modes, [True])

    def test_cues_split_on_pause_and_join_punctuation(self):
        cues = build_cues(self.words, "Long-form")
        self.assertEqual(len(cues), 2)
        self.assertEqual(cues[0].text, "Hello, world!")
        self.assertEqual(cues[1].text, "A new thought.")
        self.assertLessEqual(cues[0].end, cues[1].start)

    def test_sidecar_formats_and_word_highlight_ass(self):
        cues = build_cues(self.words, "Short-form")
        for cue in cues:
            cue.x, cue.y = 240, 300
        style = with_custom_value(get_style_preset("Clean"), position="auto")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            write_srt(cues, root / "captions.srt")
            write_vtt(cues, root / "captions.vtt")
            write_ass(
                cues,
                root / "captions.ass",
                VideoInfo(640, 360, 3, 30),
                "Short-form",
                style,
            )
            self.assertIn("00:00:00,100 -->", (root / "captions.srt").read_text(encoding="utf-8"))
            self.assertTrue((root / "captions.vtt").read_text(encoding="utf-8").startswith("WEBVTT"))
            ass = (root / "captions.ass").read_text(encoding="utf-8-sig")
            self.assertIn(r"\pos(240,300)", ass)
            self.assertIn(r"{\c&H0000D7FF&}Hello", ass)
            self.assertIn("Hello{\\c&H00FFFFFF&},", ass)

    def test_long_form_ass_also_highlights_each_active_word(self):
        cues = build_cues(self.words, "Long-form")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.ass"
            write_ass(
                cues,
                path,
                VideoInfo(640, 360, 3, 30),
                "Long-form",
                get_style_preset("Clean"),
            )
            ass = path.read_text(encoding="utf-8-sig")

        self.assertGreaterEqual(ass.count("Dialogue:"), len(self.words))
        self.assertIn(r"{\c&H0000D7FF&}Hello", ass)

    def test_word_highlights_do_not_restart_caption_effects(self):
        cues = build_cues(self.words, "Short-form")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "captions.ass"
            write_ass(
                cues,
                path,
                VideoInfo(640, 360, 3, 30),
                "Short-form",
                get_style_preset("Bold Pop"),
            )
            events = [line for line in path.read_text(encoding="utf-8-sig").splitlines()
                      if line.startswith("Dialogue:")]

        self.assertGreater(len(events), 1)
        self.assertIn(r"\t(0,140,\fscx100\fscy100)", events[0])
        self.assertNotIn(r"\t(0,140,\fscx100\fscy100)", events[1])

    def test_custom_style_controls_ass_position_colors_and_effect(self):
        cues = build_cues(self.words, "Long-form")
        style = SubtitleStyle(
            preset_name="Custom",
            font_family="Trebuchet MS",
            font_size_percent=8,
            position="top-right",
            vertical_offset_percent=5,
            text_color="#112233",
            active_word_color="#445566",
            outline_color="#000000",
            background_color="#FF0000",
            background_opacity=50,
            outline_width=7,
            effect="Slide Up",
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "styled.ass"
            write_ass(cues, path, VideoInfo(1920, 1080, 3, 30), "Long-form", style)
            ass = path.read_text(encoding="utf-8-sig")
        self.assertIn("Style: Caption,Trebuchet MS,86,&H00332211&,&H00665544&", ass)
        self.assertIn(",3,7.0,", ass)
        self.assertIn(r"\an9\move(1804,189,1804,162,0,170)\fad(50,0)", ass)

    def test_style_validation_and_job_option_coercion(self):
        unsafe = SubtitleStyle(
            font_family="Bad,Font\n",
            font_size_percent=99,
            position="somewhere",
            text_color="not-a-color",
            background_opacity=400,
            effect="Explode",
        )
        normalized = validate_style(unsafe)
        self.assertEqual(normalized.font_family, "BadFont")
        self.assertEqual(normalized.font_size_percent, 12)
        self.assertEqual(normalized.position, "bottom-center")
        self.assertEqual(normalized.text_color, "#FFFFFF")
        self.assertEqual(normalized.background_opacity, 100)
        self.assertEqual(normalized.effect, "None")
        options = SubtitleJobOptions(
            "video.mp4",
            "",
            preset="Short-form",
            style=get_style_preset("Boxed").to_dict(),
        )
        self.assertEqual(options.style.preset_name, "Boxed")

    def test_output_base_preserves_dots_in_source_name(self):
        with tempfile.TemporaryDirectory() as directory:
            base = unique_output_base(directory, "episode.01.final")
            self.assertEqual(base.name, "episode.01.final_subtitled")

    def test_render_progress_ignores_unavailable_ffmpeg_timestamp(self):
        process = MagicMock()
        process.stdout = iter(["out_time_ms=N/A\n", "out_time_ms=1000000\n"])
        process.wait.return_value = 0
        process.__enter__.return_value = process
        progress_values = []

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch("subtitle_pipeline.subprocess.Popen", return_value=process):
                render_video(
                    root / "input.mp4",
                    root / "output.mp4",
                    duration=2,
                    ass_path=root / "captions.ass",
                    progress=progress_values.append,
                )

        self.assertEqual(progress_values, [0, 50, 100])

    def test_end_to_end_outputs_with_stub_transcriber(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.mp4"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-f", "lavfi", "-i", "color=c=0x20242a:s=640x360:d=3:r=30",
                    "-f", "lavfi", "-i", "sine=frequency=440:duration=3",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac",
                    "-shortest", str(source),
                ],
                check=True,
            )

            def transcribe(_audio_path):
                return {
                    "text": "Hello world. A new thought.",
                    "chunks": [
                        {"text": word.text, "timestamp": (word.start, word.end)}
                        for word in self.words
                    ],
                }

            progress_values = []
            outputs = create_subtitle_outputs(
                SubtitleJobOptions(
                    video_path=str(source), output_dir=str(root), preset="Short-form",
                    style=get_style_preset("Minimal").to_dict(),
                    burn_in=True, export_srt=True, export_vtt=True,
                ),
                transcribe=transcribe,
                progress=progress_values.append,
            )
            suffixes = {path.suffix for path in outputs}
            self.assertEqual(suffixes, {".mp4", ".srt", ".vtt", ".json"})
            video_output = next(path for path in outputs if path.suffix == ".mp4")
            sidecars = [path for path in outputs if path.suffix in {".srt", ".vtt"}]
            self.assertTrue(all(path.stem != video_output.stem for path in sidecars))
            self.assertIn(60, progress_values)
            self.assertEqual(progress_values[-1], 100)
            for output in outputs:
                self.assertTrue(output.exists())
                self.assertGreater(output.stat().st_size, 0)
            info = probe_video(next(path for path in outputs if path.suffix == ".mp4"))
            self.assertEqual((info.width, info.height), (640, 360))
            transcript = json.loads(next(path for path in outputs if path.suffix == ".json").read_text(encoding="utf-8"))
            self.assertEqual(transcript["schema_version"], 1)
            self.assertEqual(transcript["layout_mode"], "Short-form")
            self.assertEqual(transcript["subtitle_style"]["preset_name"], "Minimal")
            self.assertEqual(len(transcript["words"]), len(self.words))


if __name__ == "__main__":
    unittest.main()
