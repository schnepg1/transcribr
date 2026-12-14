import logging
import threading
import time
import types
import unittest

import numpy as np

from audio_recorder import AudioRecorder
from gui_app import TextHandler
from parakeet_pipeline import ParakeetTDTPipeline
from streaming_transcriber import StreamingTranscriber


def _pcm16_bytes(samples_float32: np.ndarray) -> bytes:
    clipped = np.clip(samples_float32, -1.0, 1.0)
    return (clipped * 32767.0).astype(np.int16).tobytes()


class _FakeRecorder:
    """In-memory recorder stub feeding pre-scheduled 16 kHz chunks."""

    def __init__(self, target_sample_rate: int = 16000):
        self.target_sample_rate = target_sample_rate
        self.is_recording = True
        self._chunks: list[np.ndarray] = []

    def push_audio(self, samples: np.ndarray) -> None:
        self._chunks.append(np.asarray(samples, dtype=np.float32))

    def read_live_audio_chunk(self, mic_cursor: int = 0, loop_cursor: int = 0):
        end = len(self._chunks)
        if end <= mic_cursor:
            return None, mic_cursor, loop_cursor
        merged = np.concatenate(self._chunks[mic_cursor:end])
        return merged, end, loop_cursor


class TestAudioRecorderLiveChunking(unittest.TestCase):
    def test_read_live_audio_chunk_mic_resamples_and_advances_cursor(self):
        rec = AudioRecorder(target_sample_rate=16000)
        rec.mode = "mic"
        rec._mic_info = {"maxInputChannels": 2, "defaultSampleRate": 48000}

        # 0.5 seconds of stereo 48 kHz sine wave
        t = np.linspace(0, 0.5, 24000, endpoint=False, dtype=np.float32)
        mono = 0.25 * np.sin(2 * np.pi * 440.0 * t)
        stereo = np.stack([mono, mono], axis=1).reshape(-1)
        rec._mic_chunks.append(_pcm16_bytes(stereo))

        audio, mic_c, loop_c = rec.read_live_audio_chunk(0, 0)
        self.assertIsNotNone(audio)
        self.assertEqual(audio.dtype, np.float32)
        self.assertEqual(audio.ndim, 1)
        self.assertAlmostEqual(len(audio), 8000, delta=4)
        self.assertEqual(mic_c, 1)
        self.assertEqual(loop_c, 0)

        # Calling again with updated cursor yields None until more chunks arrive
        audio2, mic_c2, loop_c2 = rec.read_live_audio_chunk(mic_c, loop_c)
        self.assertIsNone(audio2)
        self.assertEqual(mic_c2, 1)
        self.assertEqual(loop_c2, 0)

    def test_read_live_audio_chunk_both_mixes_mic_and_desktop(self):
        rec = AudioRecorder(target_sample_rate=16000)
        rec.mode = "both"
        rec._mic_info = {"maxInputChannels": 1, "defaultSampleRate": 16000}
        rec._loop_info = {"maxInputChannels": 2, "defaultSampleRate": 16000}

        mic_sig = np.full(1600, 0.4, dtype=np.float32)
        desk_mono = np.full(1600, 0.2, dtype=np.float32)
        desk_stereo = np.stack([desk_mono, desk_mono], axis=1).reshape(-1)

        rec._mic_chunks.append(_pcm16_bytes(mic_sig))
        rec._loop_chunks.append(_pcm16_bytes(desk_stereo))

        mixed, mic_c, loop_c = rec.read_live_audio_chunk(0, 0)
        self.assertIsNotNone(mixed)
        self.assertEqual(len(mixed), 1600)
        self.assertEqual(mic_c, 1)
        self.assertEqual(loop_c, 1)
        # 0.5 * 0.4 + 0.5 * 0.2 == 0.3
        self.assertAlmostEqual(float(np.mean(mixed)), 0.3, places=2)


class TestStreamingTranscriber(unittest.TestCase):
    def test_rolling_preview_pause_commit_and_final_flush(self):
        recorder = _FakeRecorder(target_sample_rate=16000)
        events: list[tuple[str, bool]] = []

        def fake_transcribe(audio: np.ndarray, sr: int) -> str:
            assert sr == 16000
            assert audio.ndim == 1
            dur_ms = int(round((len(audio) / float(sr)) * 1000))
            return f"utterance-{dur_ms}ms"

        stream = StreamingTranscriber(
            recorder=recorder,
            transcribe_fn=fake_transcribe,
            on_utterance_update=lambda text, is_final: events.append((text, is_final)),
            poll_interval_s=0.02,
            update_interval_s=0.25,
            min_preview_seconds=0.25,
            pause_commit_seconds=0.3,
            min_commit_seconds=0.1,
            silence_rms_threshold=0.005,
        )
        stream.start()

        # Utterance 1: 0.3s speech -> triggers a live preview (is_final=False)
        t1 = np.linspace(0, 0.3, 4800, endpoint=False, dtype=np.float32)
        recorder.push_audio(0.2 * np.sin(2 * np.pi * 300.0 * t1))

        deadline = time.time() + 2.0
        while len(events) < 1 and time.time() < deadline:
            time.sleep(0.02)
        self.assertEqual(events[0], ("utterance-300ms", False))

        # Pause of 0.35s -> commits Utterance 1 (is_final=True)
        recorder.push_audio(np.zeros(5600, dtype=np.float32))
        deadline = time.time() + 2.0
        while not any(is_final for _, is_final in events) and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(any(is_final and text == "utterance-650ms" for text, is_final in events))

        # Utterance 2: 0.25s speech then stop -> committed on final flush
        t2 = np.linspace(0, 0.25, 4000, endpoint=False, dtype=np.float32)
        recorder.push_audio(0.2 * np.sin(2 * np.pi * 400.0 * t2))
        recorder.is_recording = False

        result = stream.wait_for_completion(timeout=3.0)
        self.assertEqual(result["full_text"], "utterance-650ms utterance-250ms")
        self.assertEqual(len(result["segments"]), 2)
        self.assertGreater(result["segments"][1]["end"], result["segments"][0]["end"])

    def test_pure_silence_is_skipped(self):
        recorder = _FakeRecorder(target_sample_rate=16000)
        transcribe_calls = 0

        def fake_transcribe(audio: np.ndarray, sr: int) -> str:
            nonlocal transcribe_calls
            transcribe_calls += 1
            return "should not happen"

        stream = StreamingTranscriber(
            recorder=recorder,
            transcribe_fn=fake_transcribe,
            on_utterance_update=lambda text, is_final: None,
            poll_interval_s=0.02,
            update_interval_s=0.2,
            min_preview_seconds=0.2,
            pause_commit_seconds=0.3,
            min_commit_seconds=0.1,
            silence_rms_threshold=0.005,
        )
        stream.start()
        recorder.push_audio(np.zeros(16000, dtype=np.float32))
        time.sleep(0.1)
        recorder.is_recording = False
        result = stream.wait_for_completion(timeout=2.0)

        self.assertEqual(transcribe_calls, 0)
        self.assertEqual(result["full_text"], "")
        self.assertEqual(result["segments"], [])

    def test_parakeet_pipeline_integration_in_memory(self):
        class _FakeProc:
            feature_extractor = types.SimpleNamespace(sampling_rate=16000)
            tokenizer = None

            def __call__(self, audio, sampling_rate=16000):
                assert sampling_rate == 16000
                return {"input_features": np.asarray(audio, dtype=np.float32)}

            def decode(self, sequences, durations=None, skip_special_tokens=True):
                del sequences, durations, skip_special_tokens
                return "Parakeet live chunk"

        class _FakeModel:
            dtype = None

            def generate(self, **inputs):
                del inputs
                return types.SimpleNamespace(sequences=[[1, 2, 3]], durations=None)

        pipe = ParakeetTDTPipeline(model=_FakeModel(), processor=_FakeProc(), device="cpu")
        recorder = _FakeRecorder(target_sample_rate=16000)
        emitted: list[tuple[str, bool]] = []

        stream = StreamingTranscriber(
            recorder=recorder,
            transcribe_fn=lambda audio, sr: pipe(
                {"raw": audio, "sampling_rate": sr}, return_timestamps=False
            )["text"],
            on_utterance_update=lambda text, is_final: emitted.append((text, is_final)),
            poll_interval_s=0.02,
            update_interval_s=0.5,
            min_preview_seconds=0.5,
            min_commit_seconds=0.1,
        )
        stream.start()
        t = np.linspace(0, 0.3, 4800, endpoint=False, dtype=np.float32)
        recorder.push_audio(0.25 * np.sin(2 * np.pi * 330.0 * t))
        recorder.is_recording = False

        result = stream.wait_for_completion(timeout=15.0)
        self.assertEqual(emitted[-1], ("Parakeet live chunk", True))
        self.assertEqual(result["full_text"], "Parakeet live chunk")


class TestGuiThreadSafety(unittest.TestCase):
    def test_text_handler_defers_widget_updates_via_root_after(self):
        scheduled = []
        widget_calls = []

        class _FakeRoot:
            def after(self, delay, fn):
                scheduled.append((delay, fn))

        class _FakeWidget:
            def configure(self, **kwargs):
                widget_calls.append(("configure", kwargs))

            def insert(self, index, text):
                widget_calls.append(("insert", index, text))

            def see(self, index):
                widget_calls.append(("see", index))

        handler = TextHandler(_FakeWidget(), root=_FakeRoot())
        record = logging.LogRecord("test", logging.INFO, __file__, 1, "hello from worker", (), None)

        worker = threading.Thread(target=lambda: handler.emit(record))
        worker.start()
        worker.join()

        # Worker thread must NOT touch the widget directly
        self.assertEqual(widget_calls, [])
        self.assertEqual(len(scheduled), 1)
        self.assertEqual(scheduled[0][0], 0)

        # Executing the scheduled callback on main thread updates the widget
        scheduled[0][1]()
        self.assertEqual(len(widget_calls), 4)
        self.assertEqual(widget_calls[1][2], "hello from worker\n")


if __name__ == "__main__":
    unittest.main()
