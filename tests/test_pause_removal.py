from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import wave

import numpy as np

from pause_removal import (
    PauseCutSettings,
    analyze_pause_energy,
    analyze_pauses,
    coerce_pause_settings,
    remap_time,
    remap_words,
)
from subtitle_pipeline import (
    CaptionWord,
    SubtitleJobOptions,
    create_subtitle_outputs,
    probe_video,
    words_from_pipeline_output,
)
from subtitle_styles import get_style_preset


@dataclass
class Word:
    text: str
    start: float
    end: float


class PauseRemovalTests(unittest.TestCase):
    def _write_wave(
        self,
        path: Path,
        include_nonverbal: bool = False,
        duration: float = 5.0,
        speech_ranges=((0.10, 1.00), (3.00, 4.00)),
    ) -> None:
        sample_rate = 16_000
        timeline = np.arange(round(sample_rate * duration)) / sample_rate
        samples = np.zeros_like(timeline, dtype=np.float32)
        speech_mask = np.zeros_like(timeline, dtype=bool)
        for start, end in speech_ranges:
            speech_mask |= (timeline >= start) & (timeline < end)
        samples[speech_mask] = 0.45 * np.sin(
            2 * np.pi * 220 * timeline[speech_mask]
        )
        if include_nonverbal:
            event = (timeline >= 1.70) & (timeline < 2.20)
            samples[event] = 0.55 * np.sin(2 * np.pi * 520 * timeline[event])
        pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
        with wave.open(str(path), "wb") as output:
            output.setnchannels(1)
            output.setsampwidth(2)
            output.setframerate(sample_rate)
            output.writeframes(pcm.tobytes())

    @staticmethod
    def _words():
        return [
            Word(text="first", start=0.15, end=0.85),
            Word(text="second", start=3.15, end=3.85),
        ]

    def test_transcript_gaps_and_waveform_find_quiet_removals(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "audio.wav"
            self._write_wave(wav_path)
            analysis = analyze_pauses(
                wav_path,
                self._words(),
                5.0,
                PauseCutSettings(True, 0.75, 0.12),
            )
        self.assertGreater(analysis.removed_seconds, 2.5)
        self.assertLess(analysis.output_duration, 2.5)
        self.assertGreaterEqual(len(analysis.removal_intervals), 2)
        self.assertAlmostEqual(
            analysis.output_duration + analysis.removed_seconds, 5.0, places=5
        )

    def test_waveform_preserves_loud_nonverbal_event_inside_transcript_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "audio.wav"
            self._write_wave(wav_path, include_nonverbal=True)
            analysis = analyze_pauses(
                wav_path,
                self._words(),
                5.0,
                PauseCutSettings(True, 0.50, 0.10),
            )
        self.assertFalse(
            any(start < 1.90 < end for start, end in analysis.removal_intervals)
        )
        self.assertTrue(any(end <= 1.75 for _start, end in analysis.removal_intervals))
        self.assertTrue(any(start >= 2.15 for start, _end in analysis.removal_intervals))

    def test_estimated_segment_words_do_not_hide_waveform_pauses(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "audio.wav"
            self._write_wave(wav_path)
            estimated_words = words_from_pipeline_output(
                {
                    "chunks": [
                        {
                            "text": "first second",
                            "timestamp": (0.0, 5.0),
                        }
                    ]
                }
            )
            analysis = analyze_pauses(
                wav_path,
                estimated_words,
                5.0,
                PauseCutSettings(True, 0.75, 0.12),
                timestamp_quality="segment_estimated",
            )

        self.assertGreater(analysis.detected_quiet_seconds, 2.8)
        self.assertGreater(analysis.removed_seconds, 2.5)
        self.assertEqual(analysis.timestamp_quality, "segment_estimated")
        self.assertGreater(analysis.energy_threshold_db, -100.0)

    def test_full_waveform_scan_includes_leading_and_trailing_pauses(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "boundary_pauses.wav"
            self._write_wave(
                wav_path,
                duration=6.0,
                speech_ranges=((1.0, 2.0), (3.0, 4.0)),
            )
            words = [
                Word(text="first", start=1.15, end=1.85),
                Word(text="second", start=3.15, end=3.85),
            ]
            analysis = analyze_pauses(
                wav_path,
                words,
                6.0,
                PauseCutSettings(True, 0.75, 0.12),
            )

        self.assertEqual(analysis.removal_intervals[0][0], 0.0)
        self.assertAlmostEqual(analysis.removal_intervals[-1][1], 6.0)
        self.assertGreater(analysis.removed_seconds, 3.2)

    def test_word_timestamps_do_not_affect_waveform_pause_cuts(self):
        with tempfile.TemporaryDirectory() as directory:
            wav_path = Path(directory) / "late_first_word.wav"
            self._write_wave(
                wav_path,
                duration=8.0,
                speech_ranges=((6.0, 7.0),),
            )
            analysis_with_bad_timing = analyze_pauses(
                wav_path,
                [Word(text="This", start=0.0, end=6.5)],
                8.0,
                PauseCutSettings(True, 0.75, 0.12),
            )
            waveform_only_analysis = analyze_pauses(
                wav_path,
                [],
                8.0,
                PauseCutSettings(True, 0.75, 0.12),
            )

        self.assertTrue(
            any(
                start == 0.0 and end > 5.5
                for start, end in analysis_with_bad_timing.removal_intervals
            )
        )
        self.assertEqual(
            analysis_with_bad_timing.removal_intervals,
            waveform_only_analysis.removal_intervals,
        )

    def test_timestamp_remapping_tracks_multiple_cuts(self):
        removals = [(1.0, 2.0), (4.0, 5.0)]
        self.assertAlmostEqual(remap_time(0.5, removals), 0.5)
        self.assertAlmostEqual(remap_time(2.5, removals), 1.5)
        self.assertAlmostEqual(remap_time(4.5, removals), 3.0)
        words = [
            Word(text="one", start=0.2, end=0.6),
            Word(text="two", start=2.2, end=2.8),
            Word(text="three", start=5.1, end=5.5),
        ]
        mapped = remap_words(words, removals)
        self.assertAlmostEqual(mapped[1].start, 1.2)
        self.assertAlmostEqual(mapped[2].start, 3.1)

    def test_pause_settings_are_bounded(self):
        settings = coerce_pause_settings(
            {
                "enabled": 1,
                "minimum_pause_seconds": 99,
                "keep_padding_seconds": -2,
                "silence_threshold_db": 3,
            }
        )
        self.assertTrue(settings.enabled)
        self.assertEqual(settings.minimum_pause_seconds, 5.0)
        self.assertEqual(settings.keep_padding_seconds, 0.04)
        self.assertEqual(settings.silence_threshold_db, -10.0)

    def test_silence_threshold_controls_waveform_preview_cuts(self):
        # A -42 dB room tone is removable at -35 dB, but not at -50 dB.
        frame_db = np.full(100, -42.0, dtype=np.float32)
        removed = analyze_pause_energy(
            frame_db,
            0.02,
            2.0,
            PauseCutSettings(True, 0.75, 0.12, -35.0),
            timestamp_quality="waveform",
        )
        kept = analyze_pause_energy(
            frame_db,
            0.02,
            2.0,
            PauseCutSettings(True, 0.75, 0.12, -50.0),
            timestamp_quality="waveform",
        )
        self.assertGreater(removed.removed_seconds, 1.9)
        self.assertEqual(kept.removed_seconds, 0.0)

    def test_adaptive_noise_floor_cuts_room_tone_with_a_low_manual_floor(self):
        # The manual floor is intentionally low, but the speech/noise contrast
        # should still lift the effective threshold above the -55 dB room tone.
        frame_db = np.concatenate(
            (
                np.full(100, -55.0, dtype=np.float32),
                np.full(100, -15.0, dtype=np.float32),
            )
        )
        analysis = analyze_pause_energy(
            frame_db,
            0.02,
            4.0,
            PauseCutSettings(True, 0.75, 0.12, -66.0),
            timestamp_quality="waveform",
        )
        self.assertGreater(analysis.energy_threshold_db, -55.0)
        self.assertTrue(any(end <= 2.0 for _start, end in analysis.removal_intervals))

    def test_end_to_end_video_is_shortened_and_captions_are_remapped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            wav_path = root / "speech_with_pauses.wav"
            source_path = root / "source.mp4"
            self._write_wave(wav_path)
            subprocess.run(
                [
                    "ffmpeg",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=0x20242a:s=360x640:d=5:r=30",
                    "-i",
                    str(wav_path),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-shortest",
                    str(source_path),
                ],
                check=True,
            )
            timestamped_words = [
                CaptionWord("First", 0.15, 0.85),
                CaptionWord("second", 3.15, 3.85),
            ]

            def transcribe(_audio_path):
                return {
                    "text": "First second",
                    "chunks": [
                        {
                            "text": word.text,
                            "timestamp": (word.start, word.end),
                        }
                        for word in timestamped_words
                    ],
                }

            outputs = create_subtitle_outputs(
                SubtitleJobOptions(
                    video_path=str(source_path),
                    output_dir=str(root),
                    preset="Short-form",
                    style=get_style_preset("Bold Pop"),
                    pause_removal=PauseCutSettings(True, 0.75, 0.12),
                    burn_in=True,
                    export_srt=True,
                    export_vtt=False,
                ),
                transcribe=transcribe,
            )
            rendered = next(path for path in outputs if path.suffix == ".mp4")
            transcript_path = next(path for path in outputs if path.suffix == ".json")
            srt_path = next(path for path in outputs if path.suffix == ".srt")
            rendered_info = probe_video(rendered)
            transcript = json.loads(transcript_path.read_text(encoding="utf-8"))
            srt = srt_path.read_text(encoding="utf-8")

        self.assertLess(rendered_info.duration, 2.6)
        self.assertGreater(
            transcript["pause_removal"]["analysis"]["removed_seconds"], 2.4
        )
        self.assertLess(transcript["words"][1]["start"], 1.5)
        self.assertIn("00:00:01,", srt)


if __name__ == "__main__":
    unittest.main()
