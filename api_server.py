"""Headless local HTTP / SSE / WebSocket transcription server.

Designed for local apps (note apps, Obsidian plugins, Electron/web tools, Python
scripts) to share one warm Parakeet TDT or Whisper model in memory over localhost.

Run modes:
    python api_server.py --mode non-streaming   (HTTP file upload + start/stop mic)
    python api_server.py --mode streaming       (adds live SSE & WebSocket streaming)
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
import json
import threading
from typing import Any, Literal, Optional

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
import numpy as np
from pydantic import BaseModel

from audio_recorder import AudioRecorder
from conversation_pipeline import process_conversation_transcription
from parakeet_pipeline import is_parakeet_tdt_model
from recording_history import history_manager
from streaming_transcriber import StreamingTranscriber
from transcription_service import TranscriptionService, load_app_config

ServerMode = Literal["non-streaming", "streaming"]


class _EventBus:
    """Thread-safe broadcast hub pushing dicts from worker threads to asyncio subscribers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = []

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._subscribers = [(lp, sub_q) for lp, sub_q in self._subscribers if sub_q is not q]

    def publish(self, event: dict[str, Any]) -> None:
        with self._lock:
            targets = list(self._subscribers)
        for loop, q in targets:
            if loop.is_closed():
                continue

            def _put(target_q: asyncio.Queue = q, payload: dict[str, Any] = event) -> None:
                if target_q.full():
                    try:
                        target_q.get_nowait()
                    except asyncio.QueueEmpty:
                        pass
                try:
                    target_q.put_nowait(payload)
                except asyncio.QueueFull:
                    pass

            try:
                loop.call_soon_threadsafe(_put)
            except RuntimeError:
                pass


class _ClientAudioBuffer:
    """Recorder-compatible in-memory buffer fed by a WebSocket client's binary PCM frames."""

    def __init__(
        self,
        input_sample_rate: int = 16000,
        encoding: str = "pcm_s16le",
        target_sample_rate: int = 16000,
    ) -> None:
        self.input_sample_rate = int(input_sample_rate)
        self.encoding = encoding
        self.target_sample_rate = int(target_sample_rate)
        self.is_recording = True
        self._chunks: list[np.ndarray] = []

    def push_bytes(self, data: bytes) -> None:
        if not data:
            return
        if self.encoding == "pcm_f32le":
            usable = (len(data) // 4) * 4
            if usable <= 0:
                return
            arr = np.frombuffer(data[:usable], dtype=np.float32).copy()
        else:
            usable = (len(data) // 2) * 2
            if usable <= 0:
                return
            arr = np.frombuffer(data[:usable], dtype=np.int16).astype(np.float32) / 32768.0

        if arr.size == 0:
            return
        if self.input_sample_rate != self.target_sample_rate:
            import scipy.signal

            arr = scipy.signal.resample_poly(
                arr, self.target_sample_rate, self.input_sample_rate
            ).astype(np.float32)
        self._chunks.append(np.ascontiguousarray(arr, dtype=np.float32))

    def read_live_audio_chunk(
        self,
        mic_cursor: int = 0,
        loop_cursor: int = 0,
    ) -> tuple[Optional[np.ndarray], int, int]:
        end = len(self._chunks)
        if end <= mic_cursor:
            return None, mic_cursor, loop_cursor
        merged = (
            self._chunks[mic_cursor]
            if end - mic_cursor == 1
            else np.concatenate(self._chunks[mic_cursor:end])
        )
        return merged, end, loop_cursor


class RecordingStartRequest(BaseModel):
    mode: Literal["mic", "desktop", "both"] = "mic"
    streaming: Optional[bool] = None
    save_history: bool = True


class ModelSwitchRequest(BaseModel):
    model: str


class RecordingController:
    """Coordinates local AudioRecorder + optional StreamingTranscriber for API clients."""

    def __init__(
        self,
        service: TranscriptionService,
        recorder: AudioRecorder,
        event_bus: _EventBus,
        *,
        server_mode: ServerMode = "non-streaming",
        default_save_history: bool = True,
        remote_speakers_count: int = 2,
    ) -> None:
        self.service = service
        self.recorder = recorder
        self.event_bus = event_bus
        self.server_mode: ServerMode = server_mode
        self.default_save_history = default_save_history
        self.remote_speakers_count = remote_speakers_count

        self._lock = threading.Lock()
        self._active_entry_id: Optional[str] = None
        self._active_mode: str = "mic"
        self._active_save_history: bool = default_save_history
        self._active_stream: Optional[StreamingTranscriber] = None
        self._committed_texts: list[str] = []
        self._active_partial: str = ""

    def _current_full_text_unlocked(self) -> str:
        parts = list(self._committed_texts)
        if self._active_partial:
            parts.append(self._active_partial)
        return " ".join(parts).strip()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "recording": bool(self.recorder.is_recording),
                "recording_id": self._active_entry_id,
                "mode": self._active_mode if self.recorder.is_recording else None,
                "streaming": self._active_stream is not None,
                "live_text": self._current_full_text_unlocked(),
            }

    def start(
        self,
        mode: str = "mic",
        streaming: Optional[bool] = None,
        save_history: Optional[bool] = None,
    ) -> dict[str, Any]:
        if mode not in ("mic", "desktop", "both"):
            raise HTTPException(status_code=400, detail="mode must be 'mic', 'desktop', or 'both'.")

        use_streaming = (self.server_mode == "streaming") if streaming is None else bool(streaming)
        if use_streaming and self.server_mode != "streaming":
            raise HTTPException(
                status_code=409,
                detail="Server is running in non-streaming mode. Restart with --mode streaming to enable live streaming.",
            )

        if not self.service.is_ready:
            raise HTTPException(
                status_code=503,
                detail=f"Transcription model is not ready yet (status: {self.service.status}).",
            )

        with self._lock:
            if self.recorder.is_recording:
                raise HTTPException(status_code=409, detail="A recording is already in progress.")

            entry_id = f"api_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"
            persist = self.default_save_history if save_history is None else bool(save_history)

            self._active_entry_id = entry_id
            self._active_mode = mode
            self._active_save_history = persist
            self._committed_texts = []
            self._active_partial = ""

            if persist:
                history_manager.add_entry(
                    entry_id=entry_id,
                    mode=mode,
                    duration=0,
                    audio_path="",
                    model=self.service.model_id,
                    status="recording",
                )

            try:
                self.recorder.start_recording(mode=mode)
            except Exception as exc:
                self._active_entry_id = None
                if persist:
                    history_manager.update_entry(entry_id, status="error", error=str(exc))
                raise HTTPException(status_code=500, detail=f"Failed to start recording: {exc}")

            self._active_stream = None
            if use_streaming:
                update_interval = 1.2 if is_parakeet_tdt_model(self.service.model_id) else 2.5

                def _on_update(text: str, is_final: bool, rid: str = entry_id) -> None:
                    cleaned = (text or "").strip()
                    with self._lock:
                        if is_final:
                            if cleaned:
                                self._committed_texts.append(cleaned)
                            self._active_partial = ""
                        elif cleaned:
                            self._active_partial = cleaned
                        full_text = self._current_full_text_unlocked()

                    self.event_bus.publish(
                        {
                            "type": "final" if is_final else "partial",
                            "recording_id": rid,
                            "text": cleaned,
                            "full_text": full_text,
                        }
                    )

                stream = StreamingTranscriber(
                    recorder=self.recorder,
                    transcribe_fn=lambda chunk, sr: self.service.transcribe_audio_array(
                        chunk, sample_rate=sr, return_timestamps=False
                    )["text"],
                    on_utterance_update=_on_update,
                    on_log=self.service._log,
                    update_interval_s=update_interval,
                )
                self._active_stream = stream
                stream.start()

            payload = {
                "status": "recording",
                "recording_id": entry_id,
                "mode": mode,
                "streaming": self._active_stream is not None,
                "model": self.service.model_id,
            }

        self.event_bus.publish({"type": "started", **payload})
        return payload

    def stop(self) -> dict[str, Any]:
        with self._lock:
            if not self.recorder.is_recording:
                raise HTTPException(status_code=409, detail="No active recording to stop.")

            entry_id = self._active_entry_id or f"api_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            mode = self._active_mode
            persist = self._active_save_history
            stream_session = self._active_stream

            self._active_stream = None
            self._active_entry_id = None

            rec_data = self.recorder.stop_recording(filename_prefix=entry_id)
            if stream_session is not None:
                stream_session.request_stop_and_flush(timeout=2.0)

        if not rec_data:
            if persist:
                history_manager.update_entry(entry_id, status="error", error="No audio captured.")
            raise HTTPException(status_code=422, detail="No audio captured.")

        duration = rec_data.get("duration", 0.0)
        mixed_path = rec_data.get("mixed_path") or rec_data.get("audio_path")
        mic_path = rec_data.get("mic_path")
        desktop_path = rec_data.get("desktop_path")

        if persist:
            history_manager.update_entry(
                entry_id,
                duration=duration,
                audio_path=mixed_path,
                mic_path=mic_path,
                desktop_path=desktop_path,
                status="transcribing",
            )

        try:
            if stream_session is not None:
                stream_result = stream_session.wait_for_completion(timeout=60.0)
                if mode == "both":
                    conv = process_conversation_transcription(
                        transcribe_fn=self.service.transcribe_to_segments,
                        mic_audio_path=mic_path,
                        desktop_audio_path=desktop_path,
                        remote_speaker_count=self.remote_speakers_count,
                        log=self.service._log,
                    )
                    full_text = conv["full_text"]
                    segments = conv["segments"]
                    speaker_map = conv["speaker_map"]
                else:
                    full_text = stream_result.get("full_text", "")
                    segments = stream_result.get("segments", [])
                    speaker_map = None
            else:
                if mode == "both":
                    conv = process_conversation_transcription(
                        transcribe_fn=self.service.transcribe_to_segments,
                        mic_audio_path=mic_path,
                        desktop_audio_path=desktop_path,
                        remote_speaker_count=self.remote_speakers_count,
                        log=self.service._log,
                    )
                    full_text = conv["full_text"]
                    segments = conv["segments"]
                    speaker_map = conv["speaker_map"]
                else:
                    result = self.service.transcribe_file(mixed_path, return_timestamps=True)
                    full_text = result.get("text", "")
                    segments = result.get("segments", [])
                    speaker_map = None

            if persist:
                history_manager.set_transcript_result(
                    entry_id,
                    segments=segments,
                    full_text=full_text,
                    speaker_map=speaker_map,
                    model_used=self.service.model_id,
                )

            response = {
                "status": "completed",
                "recording_id": entry_id,
                "mode": mode,
                "streaming": stream_session is not None,
                "text": full_text,
                "segments": segments,
                "duration": duration,
                "model": self.service.model_id,
            }
            self.event_bus.publish({"type": "completed", **response})
            return response
        except Exception as exc:
            if persist:
                history_manager.update_entry(entry_id, status="error", error=str(exc))
            self.event_bus.publish({"type": "error", "recording_id": entry_id, "detail": str(exc)})
            raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")


def create_app(
    *,
    service: Optional[TranscriptionService] = None,
    recorder: Optional[AudioRecorder] = None,
    server_mode: ServerMode = "non-streaming",
    model_id: Optional[str] = None,
    preload_model: bool = True,
    save_history: bool = True,
) -> FastAPI:
    """Create the local FastAPI application for headless transcription."""
    config = load_app_config()
    svc = service or TranscriptionService(model_id=model_id)
    rec = recorder or AudioRecorder(target_sample_rate=16000)
    bus = _EventBus()
    controller = RecordingController(
        service=svc,
        recorder=rec,
        event_bus=bus,
        server_mode=server_mode,
        default_save_history=save_history,
        remote_speakers_count=int(config.get("remote_speakers_count", 2)),
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if preload_model and not svc.is_ready:
            threading.Thread(
                target=lambda: _safe_load_model(svc),
                name="ModelLoader",
                daemon=True,
            ).start()
        yield
        if rec.is_recording:
            try:
                controller.stop()
            except Exception:
                pass

    def _safe_load_model(target_svc: TranscriptionService) -> None:
        try:
            target_svc.load_model()
        except Exception:
            pass

    app = FastAPI(
        title="Local Transcription Service",
        version="1.0.0",
        description=(
            "Local speech-to-text API backed by NVIDIA Parakeet TDT / OpenAI Whisper. "
            "Supports OpenAI-compatible audio uploads, remote-controlled mic recording, "
            "and (in streaming mode) live SSE & WebSocket dictation."
        ),
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose internals for debugging/tests
    app.state.service = svc
    app.state.recorder = rec
    app.state.controller = controller
    app.state.event_bus = bus
    app.state.server_mode = server_mode

    @app.get("/health")
    async def health() -> dict[str, Any]:
        rec_status = controller.status()
        return {
            "status": svc.status,
            "ready": svc.is_ready,
            "model": svc.model_id,
            "device": svc.device,
            "server_mode": server_mode,
            "streaming_supported": server_mode == "streaming",
            "recording": rec_status["recording"],
            "error": svc.last_error,
        }

    @app.get("/v1/models")
    async def list_models() -> dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": svc.model_id,
                    "object": "model",
                    "owned_by": "local",
                }
            ],
        }

    @app.post("/models/switch")
    async def switch_model(req: ModelSwitchRequest) -> dict[str, Any]:
        if rec.is_recording:
            raise HTTPException(status_code=409, detail="Stop active recording before switching models.")
        try:
            await asyncio.to_thread(svc.load_model, req.model)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Failed to load model '{req.model}': {exc}")
        return {"status": svc.status, "model": svc.model_id, "device": svc.device}

    @app.post("/v1/audio/transcriptions")
    async def openai_transcriptions(
        file: UploadFile = File(...),
        model: Optional[str] = Form(default=None),
        response_format: str = Form(default="json"),
        timestamps: bool = Form(default=False),
    ):
        """OpenAI Whisper API-compatible transcription endpoint."""
        del model  # Uses the active loaded local model
        if not svc.is_ready:
            raise HTTPException(
                status_code=503,
                detail=f"Transcription model is not ready yet (status: {svc.status}).",
            )
        raw_bytes = await file.read()
        want_timestamps = timestamps or response_format == "verbose_json"
        try:
            result = await asyncio.to_thread(
                svc.transcribe_bytes,
                raw_bytes,
                file.filename or "audio.wav",
                return_timestamps=want_timestamps,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")

        if response_format == "text":
            return PlainTextResponse(result["text"])
        if want_timestamps:
            return {
                "text": result["text"],
                "segments": result["segments"],
                "duration": result["duration"],
                "model": result["model"],
            }
        return {"text": result["text"]}

    @app.post("/transcribe")
    async def transcribe_upload(
        file: UploadFile = File(...),
        timestamps: bool = Form(default=True),
    ) -> dict[str, Any]:
        """Upload an audio file (WAV, MP3, WebM, OGG, M4A, FLAC) and receive full JSON transcript."""
        if not svc.is_ready:
            raise HTTPException(
                status_code=503,
                detail=f"Transcription model is not ready yet (status: {svc.status}).",
            )
        raw_bytes = await file.read()
        try:
            return await asyncio.to_thread(
                svc.transcribe_bytes,
                raw_bytes,
                file.filename or "audio.wav",
                return_timestamps=timestamps,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Transcription failed: {exc}")

    @app.get("/recording/status")
    async def recording_status() -> dict[str, Any]:
        return controller.status()

    @app.post("/recording/start")
    async def recording_start(req: Optional[RecordingStartRequest] = None) -> dict[str, Any]:
        body = req or RecordingStartRequest()
        return await asyncio.to_thread(
            controller.start,
            mode=body.mode,
            streaming=body.streaming,
            save_history=body.save_history,
        )

    @app.post("/recording/stop")
    async def recording_stop() -> dict[str, Any]:
        return await asyncio.to_thread(controller.stop)

    @app.get("/recording/stream")
    async def recording_stream_sse():
        """Server-Sent Events (SSE) stream of live transcription updates while recording."""
        if server_mode != "streaming":
            raise HTTPException(
                status_code=409,
                detail="Server is running in non-streaming mode. Restart with --mode streaming to use /recording/stream.",
            )

        loop = asyncio.get_running_loop()
        q = bus.subscribe(loop)

        async def _event_gen():
            try:
                initial = {"type": "status", **controller.status()}
                yield f"data: {json.dumps(initial)}\n\n"
                while True:
                    try:
                        event = await asyncio.wait_for(q.get(), timeout=15.0)
                        yield f"data: {json.dumps(event)}\n\n"
                    except asyncio.TimeoutError:
                        # Keep-alive SSE comment
                        yield ": keep-alive\n\n"
            finally:
                bus.unsubscribe(q)

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.websocket("/ws/recording")
    async def ws_recording(websocket: WebSocket):
        """WebSocket to remote-control local mic recording and receive live partial/final events."""
        await websocket.accept()
        if server_mode != "streaming":
            await websocket.send_json(
                {
                    "type": "error",
                    "detail": "Server is running in non-streaming mode. Restart with --mode streaming to use /ws/recording.",
                }
            )
            await websocket.close(code=1008)
            return

        loop = asyncio.get_running_loop()
        q = bus.subscribe(loop)

        async def _sender():
            while True:
                event = await q.get()
                await websocket.send_json(event)

        sender_task = asyncio.create_task(_sender())
        try:
            await websocket.send_json({"type": "status", **controller.status()})
            while True:
                raw_msg = await websocket.receive_text()
                try:
                    cmd = json.loads(raw_msg)
                except json.JSONDecodeError:
                    await websocket.send_json({"type": "error", "detail": "Invalid JSON message."})
                    continue

                action = str(cmd.get("action") or "").lower()
                try:
                    if action == "start":
                        await asyncio.to_thread(
                            controller.start,
                            mode=cmd.get("mode", "mic"),
                            streaming=True,
                            save_history=cmd.get("save_history"),
                        )
                    elif action == "stop":
                        await asyncio.to_thread(controller.stop)
                    elif action == "status":
                        await websocket.send_json({"type": "status", **controller.status()})
                    else:
                        await websocket.send_json(
                            {"type": "error", "detail": f"Unknown action: {action!r}"}
                        )
                except HTTPException as exc:
                    await websocket.send_json({"type": "error", "detail": exc.detail})
        except WebSocketDisconnect:
            pass
        finally:
            sender_task.cancel()
            bus.unsubscribe(q)

    @app.websocket("/ws/transcribe")
    async def ws_transcribe_client_audio(
        websocket: WebSocket,
        sample_rate: int = 16000,
        encoding: str = "pcm_s16le",
    ):
        """WebSocket where the note app streams its own raw PCM audio and receives live text."""
        await websocket.accept()
        if server_mode != "streaming":
            await websocket.send_json(
                {
                    "type": "error",
                    "detail": "Server is running in non-streaming mode. Restart with --mode streaming to use /ws/transcribe.",
                }
            )
            await websocket.close(code=1008)
            return

        if not svc.is_ready:
            await websocket.send_json(
                {
                    "type": "error",
                    "detail": f"Transcription model is not ready yet (status: {svc.status}).",
                }
            )
            await websocket.close(code=1013)
            return

        loop = asyncio.get_running_loop()
        out_q: asyncio.Queue = asyncio.Queue(maxsize=256)
        buf = _ClientAudioBuffer(
            input_sample_rate=sample_rate,
            encoding=encoding,
            target_sample_rate=16000,
        )
        committed: list[str] = []
        partial = ""
        text_lock = threading.Lock()

        def _push_event(payload: dict[str, Any]) -> None:
            if loop.is_closed():
                return
            try:
                loop.call_soon_threadsafe(out_q.put_nowait, payload)
            except Exception:
                pass

        def _on_update(text: str, is_final: bool) -> None:
            nonlocal partial
            cleaned = (text or "").strip()
            with text_lock:
                if is_final:
                    if cleaned:
                        committed.append(cleaned)
                    partial = ""
                elif cleaned:
                    partial = cleaned
                parts = list(committed) + ([partial] if partial else [])
                full_text = " ".join(parts).strip()

            _push_event(
                {
                    "type": "final" if is_final else "partial",
                    "text": cleaned,
                    "full_text": full_text,
                }
            )

        update_interval = 1.2 if is_parakeet_tdt_model(svc.model_id) else 2.5
        stream = StreamingTranscriber(
            recorder=buf,
            transcribe_fn=lambda chunk, sr: svc.transcribe_audio_array(
                chunk, sample_rate=sr, return_timestamps=False
            )["text"],
            on_utterance_update=_on_update,
            on_log=svc._log,
            update_interval_s=update_interval,
        )
        stream.start()

        async def _sender():
            while True:
                event = await out_q.get()
                if event is None:
                    break
                await websocket.send_json(event)

        sender_task = asyncio.create_task(_sender())
        try:
            await websocket.send_json(
                {
                    "type": "ready",
                    "model": svc.model_id,
                    "sample_rate": sample_rate,
                    "encoding": encoding,
                }
            )
            while True:
                message = await websocket.receive()
                if message.get("type") == "websocket.disconnect":
                    break
                if message.get("bytes") is not None:
                    buf.push_bytes(message["bytes"])
                elif message.get("text") is not None:
                    try:
                        cmd = json.loads(message["text"])
                    except json.JSONDecodeError:
                        continue
                    action = str(cmd.get("action") or "").lower()
                    if action == "stop":
                        buf.is_recording = False
                        result = await asyncio.to_thread(stream.wait_for_completion, 60.0)
                        _push_event(
                            {
                                "type": "completed",
                                "text": result["full_text"],
                                "segments": result["segments"],
                                "model": svc.model_id,
                            }
                        )
                        _push_event(None)
                        await sender_task
                        await websocket.close()
                        return
        except WebSocketDisconnect:
            pass
        finally:
            buf.is_recording = False
            stream.request_stop_and_flush(timeout=1.0)
            if not sender_task.done():
                _push_event(None)
                sender_task.cancel()

    return app


def _print_startup_banner(host: str, port: int, mode: ServerMode, model_id: str) -> None:
    base_http = f"http://{host}:{port}"
    base_ws = f"ws://{host}:{port}"
    print("=" * 64, flush=True)
    print(f"  Headless Transcription Server ({mode.upper()} mode)", flush=True)
    print("=" * 64, flush=True)
    print(f"  Model    : {model_id}", flush=True)
    print(f"  Base URL : {base_http}", flush=True)
    print(f"  API Docs : {base_http}/docs", flush=True)
    print("  Endpoints:", flush=True)
    print(f"    GET  {base_http}/health", flush=True)
    print(f"    POST {base_http}/v1/audio/transcriptions  (OpenAI-compatible upload)", flush=True)
    print(f"    POST {base_http}/transcribe               (Audio upload -> JSON)", flush=True)
    print(f"    POST {base_http}/recording/start          (Start local mic)", flush=True)
    print(f"    POST {base_http}/recording/stop           (Stop & get transcript)", flush=True)
    if mode == "streaming":
        print(f"    GET  {base_http}/recording/stream         (Live SSE transcript stream)", flush=True)
        print(f"    WS   {base_ws}/ws/recording               (Live mic control + events)", flush=True)
        print(f"    WS   {base_ws}/ws/transcribe              (Stream raw PCM audio -> live text)", flush=True)
    print("  Press Ctrl+C to stop the server.", flush=True)
    print("=" * 64, flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the headless local transcription server.")
    parser.add_argument(
        "--mode",
        choices=("non-streaming", "streaming"),
        default="non-streaming",
        help="Server mode: 'non-streaming' (HTTP batch/mic) or 'streaming' (adds live SSE/WebSocket).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument("--model", default=None, help="Override transcription model ID from config.json.")
    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Do not save remote-controlled API recordings to recordings/history.json.",
    )
    args = parser.parse_args()

    svc = TranscriptionService(model_id=args.model)
    _print_startup_banner(args.host, args.port, args.mode, svc.model_id)

    app = create_app(
        service=svc,
        server_mode=args.mode,
        preload_model=True,
        save_history=not args.no_history,
    )

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
