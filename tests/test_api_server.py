import io
from pathlib import Path
import tempfile
import time
import unittest
import wave

from fastapi.testclient import TestClient
import numpy as np

from api_server import create_app
from transcription_service import TranscriptionService


def _make_wav_bytes(duration_s: float = 0.5, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_s, int(duration_s * sample_rate), endpoint=False, dtype=np.float32)
    samples = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(samples.tobytes())
    return buf.getvalue()


class _FakePipe:
    def __init__(self, text: str = "Hello from local transcription"):
        self.text = text
        self.calls = 0

    def __call__(self, audio_input, **kwargs):
        del audio_input
        self.calls += 1
        if kwargs.get("return_timestamps"):
            return {
                "text": self.text,
                "chunks": [{"text": self.text, "timestamp": (0.0, 0.5)}],
            }
        return {"text": self.text}


class _FakeServerRecorder:
    """In-memory AudioRecorder double that writes a real WAV file on stop."""

    def __init__(self, tmp_dir: Path, target_sample_rate: int = 16000):
        self.tmp_dir = tmp_dir
        self.target_sample_rate = target_sample_rate
        self.is_recording = False
        self.mode = "mic"
        self._chunks: list[np.ndarray] = []

    def start_recording(self, mode: str = "mic") -> None:
        self.mode = mode
        self._chunks = []
        self.is_recording = True

    def push_speech(self, duration_s: float = 0.4) -> None:
        t = np.linspace(0, duration_s, int(duration_s * self.target_sample_rate), endpoint=False, dtype=np.float32)
        self._chunks.append((0.25 * np.sin(2 * np.pi * 330.0 * t)).astype(np.float32))

    def read_live_audio_chunk(self, mic_cursor: int = 0, loop_cursor: int = 0):
        end = len(self._chunks)
        if end <= mic_cursor:
            return None, mic_cursor, loop_cursor
        merged = np.concatenate(self._chunks[mic_cursor:end])
        return merged, end, loop_cursor

    def stop_recording(self, filename_prefix: str = "test") -> dict:
        self.is_recording = False
        out_wav = self.tmp_dir / f"{filename_prefix}_mic.wav"
        out_wav.write_bytes(_make_wav_bytes(0.5, self.target_sample_rate))
        return {
            "mode": self.mode,
            "prefix": filename_prefix,
            "duration": 0.5,
            "audio_path": str(out_wav),
            "mixed_path": str(out_wav),
            "sample_rate": self.target_sample_rate,
        }


def _build_ready_service(text: str = "Hello from local transcription") -> TranscriptionService:
    svc = TranscriptionService(model_id="nvidia/parakeet-tdt-0.6b-v3", log=lambda _msg: None)
    svc.pipe = _FakePipe(text=text)
    svc.status = "ready"
    svc.device = "cpu"
    return svc


class TestApiServerNonStreaming(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.svc = _build_ready_service("Non-streaming note text.")
        self.rec = _FakeServerRecorder(Path(self._tmp.name))
        self.app = create_app(
            service=self.svc,
            recorder=self.rec,
            server_mode="non-streaming",
            preload_model=False,
            save_history=False,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self._tmp.cleanup()

    def test_health_and_models(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertTrue(body["ready"])
        self.assertEqual(body["server_mode"], "non-streaming")
        self.assertFalse(body["streaming_supported"])

        m = self.client.get("/v1/models")
        self.assertEqual(m.status_code, 200)
        self.assertEqual(m.json()["data"][0]["id"], "nvidia/parakeet-tdt-0.6b-v3")

    def test_openai_compatible_and_transcribe_upload(self):
        wav_bytes = _make_wav_bytes(0.5)

        r_json = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("note.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(r_json.status_code, 200)
        self.assertEqual(r_json.json(), {"text": "Non-streaming note text."})

        r_text = self.client.post(
            "/v1/audio/transcriptions",
            files={"file": ("note.wav", wav_bytes, "audio/wav")},
            data={"response_format": "text"},
        )
        self.assertEqual(r_text.status_code, 200)
        self.assertEqual(r_text.text, "Non-streaming note text.")

        r_full = self.client.post(
            "/transcribe",
            files={"file": ("note.wav", wav_bytes, "audio/wav")},
        )
        self.assertEqual(r_full.status_code, 200)
        data = r_full.json()
        self.assertEqual(data["text"], "Non-streaming note text.")
        self.assertEqual(len(data["segments"]), 1)

    def test_recording_start_stop_and_streaming_rejection(self):
        # Explicitly requesting streaming in non-streaming mode is rejected
        r_reject = self.client.post("/recording/start", json={"mode": "mic", "streaming": True})
        self.assertEqual(r_reject.status_code, 409)

        # SSE endpoint is rejected in non-streaming mode
        r_sse = self.client.get("/recording/stream")
        self.assertEqual(r_sse.status_code, 409)

        # Normal start/stop works
        r_start = self.client.post("/recording/start", json={"mode": "mic"})
        self.assertEqual(r_start.status_code, 200)
        self.assertFalse(r_start.json()["streaming"])

        r_stop = self.client.post("/recording/stop")
        self.assertEqual(r_stop.status_code, 200)
        body = r_stop.json()
        self.assertEqual(body["status"], "completed")
        self.assertEqual(body["text"], "Non-streaming note text.")
        self.assertFalse(body["streaming"])

    def test_websockets_rejected_in_non_streaming_mode(self):
        with self.client.websocket_connect("/ws/transcribe") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "error")
            self.assertIn("non-streaming", msg["detail"])

        with self.client.websocket_connect("/ws/recording") as ws:
            msg = ws.receive_json()
            self.assertEqual(msg["type"], "error")
            self.assertIn("non-streaming", msg["detail"])


class TestApiServerStreaming(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.svc = _build_ready_service("Live streamed note")
        self.rec = _FakeServerRecorder(Path(self._tmp.name))
        self.app = create_app(
            service=self.svc,
            recorder=self.rec,
            server_mode="streaming",
            preload_model=False,
            save_history=False,
        )
        self.client = TestClient(self.app)

    def tearDown(self):
        self.client.close()
        self._tmp.cleanup()

    def test_health_reports_streaming_mode(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json()["server_mode"], "streaming")
        self.assertTrue(r.json()["streaming_supported"])

    def test_recording_start_stop_streams_by_default(self):
        r_start = self.client.post("/recording/start", json={"mode": "mic"})
        self.assertEqual(r_start.status_code, 200)
        self.assertTrue(r_start.json()["streaming"])

        self.rec.push_speech(0.5)
        time.sleep(0.1)

        r_stop = self.client.post("/recording/stop")
        self.assertEqual(r_stop.status_code, 200)
        body = r_stop.json()
        self.assertEqual(body["status"], "completed")
        self.assertTrue(body["streaming"])
        self.assertEqual(body["text"], "Live streamed note")

    def test_ws_recording_remote_control_and_events(self):
        with self.client.websocket_connect("/ws/recording") as ws:
            initial = ws.receive_json()
            self.assertEqual(initial["type"], "status")
            self.assertFalse(initial["recording"])

            ws.send_json({"action": "start", "mode": "mic"})
            started = ws.receive_json()
            self.assertEqual(started["type"], "started")
            self.assertTrue(started["streaming"])

            self.rec.push_speech(0.5)
            time.sleep(0.1)

            ws.send_json({"action": "stop"})
            seen_types = []
            completed_event = None
            for _ in range(10):
                ev = ws.receive_json()
                seen_types.append(ev["type"])
                if ev["type"] == "completed":
                    completed_event = ev
                    break

            self.assertIsNotNone(completed_event)
            self.assertEqual(completed_event["text"], "Live streamed note")

    def test_ws_transcribe_client_pcm_stream(self):
        t = np.linspace(0, 0.5, 8000, endpoint=False, dtype=np.float32)
        pcm16 = (0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767.0).astype(np.int16).tobytes()

        with self.client.websocket_connect("/ws/transcribe?sample_rate=16000&encoding=pcm_s16le") as ws:
            ready = ws.receive_json()
            self.assertEqual(ready["type"], "ready")

            ws.send_bytes(pcm16)
            ws.send_json({"action": "stop"})

            completed = None
            for _ in range(10):
                ev = ws.receive_json()
                if ev["type"] == "completed":
                    completed = ev
                    break

            self.assertIsNotNone(completed)
            self.assertEqual(completed["text"], "Live streamed note")


if __name__ == "__main__":
    unittest.main()
