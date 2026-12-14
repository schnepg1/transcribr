"""GUI-independent speech-to-text service supporting Parakeet TDT and Whisper.

Shared by the headless HTTP/WebSocket server (`api_server.py`) and reusable by
any local Python caller without importing Tkinter or CustomTkinter.
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time
from typing import Any, Callable, Optional
import warnings

import numpy as np

from parakeet_pipeline import ParakeetTDTPipeline, is_parakeet_tdt_model

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_PATH = PROJECT_DIR / "config.json"
DEFAULT_MODEL_ID = "openai/whisper-large-v3"


def load_app_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load config.json safely, returning an empty dict if missing or invalid."""
    try:
        with open(config_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _to_mono_float32_16k(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 0 or arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim > 1:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=-1)
    if orig_sr != target_sr:
        import scipy.signal

        arr = scipy.signal.resample_poly(arr, target_sr, orig_sr).astype(np.float32)
    return np.ascontiguousarray(arr, dtype=np.float32)


def decode_audio_file_to_16k(audio_path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Decode WAV/FLAC/OGG/MP3/WebM/M4A files to mono float32 at target_sr."""
    path_str = str(audio_path)

    # 1. Fast path via soundfile (WAV, FLAC, OGG, etc.)
    try:
        import soundfile as sf

        data, sr = sf.read(path_str, dtype="float32", always_2d=False)
        return _to_mono_float32_16k(data, int(sr), target_sr=target_sr)
    except Exception:
        pass

    # 2. FFmpeg path (handles browser MediaRecorder WebM/Opus, M4A, MP4, MP3 cleanly)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        tmp_wav = None
        try:
            fd, tmp_wav = tempfile.mkstemp(prefix="ifw_decode_", suffix=".wav")
            os.close(fd)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    path_str,
                    "-ac",
                    "1",
                    "-ar",
                    str(target_sr),
                    "-f",
                    "wav",
                    tmp_wav,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                check=False,
            )
            if proc.returncode == 0 and os.path.isfile(tmp_wav):
                import soundfile as sf

                data, sr = sf.read(tmp_wav, dtype="float32", always_2d=False)
                return _to_mono_float32_16k(data, int(sr), target_sr=target_sr)
        finally:
            if tmp_wav and os.path.exists(tmp_wav):
                try:
                    os.remove(tmp_wav)
                except OSError:
                    pass

    # 3. Fallback via librosa / audioread
    import librosa

    data, sr = librosa.load(path_str, sr=target_sr, mono=True)
    return _to_mono_float32_16k(data, int(sr), target_sr=target_sr)


class TranscriptionService:
    """Thread-safe local ASR service holding a single warm model in memory."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        config_path: Path = DEFAULT_CONFIG_PATH,
        log: Optional[Callable[[str], None]] = None,
    ) -> None:
        config = load_app_config(config_path)
        self._model_id = model_id or config.get("transcription_model") or DEFAULT_MODEL_ID
        self._log_cb = log or (lambda msg: print(msg, flush=True))

        self.pipeline_lock = threading.RLock()
        self.pipe: Any = None
        self.device: str = "cpu"
        self.status: str = "unloaded"  # unloaded | loading | ready | error
        self.last_error: Optional[str] = None

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_ready(self) -> bool:
        return self.pipe is not None and self.status == "ready"

    def _log(self, message: str) -> None:
        try:
            self._log_cb(message)
        except Exception:
            pass

    def load_model(self, target_model_id: Optional[str] = None) -> None:
        """Load (or switch) the transcription model into memory."""
        with self.pipeline_lock:
            self.status = "loading"
            self.last_error = None
            chosen_model = target_model_id or self._model_id or DEFAULT_MODEL_ID
            self._model_id = chosen_model

            try:
                import torch
                from transformers import (
                    AutoModelForSpeechSeq2Seq,
                    AutoProcessor,
                    logging as tf_logging,
                    pipeline,
                )
                from transformers.utils import is_flash_attn_2_available

                if self.pipe is not None:
                    self.pipe = None
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

                device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
                self.device = device_str
                self._log(f"Loading model '{chosen_model}' on {device_str}...")
                if torch.cuda.is_available():
                    self._log(f"GPU: {torch.cuda.get_device_name(0)}")

                tf_logging.set_verbosity_error()
                warnings.filterwarnings("ignore", message=".*attention_mask.*")
                warnings.filterwarnings("ignore", message=".*sequentially on GPU.*")

                if chosen_model == "openai/whisper-large-v3":
                    whisper_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                    model_load_kwargs = {
                        "attn_implementation": "flash_attention_2" if is_flash_attn_2_available() else "sdpa",
                    }

                    def _load_whisper(local_only: bool):
                        try:
                            m = AutoModelForSpeechSeq2Seq.from_pretrained(
                                chosen_model,
                                local_files_only=local_only,
                                dtype=whisper_dtype,
                                **model_load_kwargs,
                            )
                        except TypeError:
                            m = AutoModelForSpeechSeq2Seq.from_pretrained(
                                chosen_model,
                                local_files_only=local_only,
                                torch_dtype=whisper_dtype,
                                **model_load_kwargs,
                            )
                        p = AutoProcessor.from_pretrained(chosen_model, local_files_only=local_only)
                        return m, p

                    try:
                        model, processor = _load_whisper(local_only=True)
                        self._log("Using cached Whisper model (offline).")
                    except OSError:
                        self._log("Downloading Whisper model...")
                        model, processor = _load_whisper(local_only=False)

                    self.pipe = pipeline(
                        "automatic-speech-recognition",
                        model=model,
                        tokenizer=processor.tokenizer,
                        feature_extractor=processor.feature_extractor,
                        device=device_str,
                    )
                elif is_parakeet_tdt_model(chosen_model):
                    self.pipe = ParakeetTDTPipeline.from_pretrained(
                        chosen_model,
                        device=device_str,
                        log=self._log,
                    )
                else:
                    other_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
                    try:
                        self.pipe = pipeline(
                            "automatic-speech-recognition",
                            model=chosen_model,
                            device=device_str,
                            dtype=other_dtype,
                        )
                    except TypeError:
                        self.pipe = pipeline(
                            "automatic-speech-recognition",
                            model=chosen_model,
                            device=device_str,
                            torch_dtype=other_dtype,
                        )

                self.status = "ready"
                self._log(f"Model '{chosen_model}' ready on {device_str}.")
            except Exception as exc:
                self._log(f"Error loading '{chosen_model}': {exc}")
                if chosen_model != DEFAULT_MODEL_ID:
                    self._log(f"Falling back to {DEFAULT_MODEL_ID}...")
                    self.load_model(DEFAULT_MODEL_ID)
                    return
                self.pipe = None
                self.status = "error"
                self.last_error = str(exc)
                raise

    def transcribe_audio_array(
        self,
        audio_16k: np.ndarray,
        sample_rate: int = 16000,
        *,
        return_timestamps: bool = False,
    ) -> dict[str, Any]:
        """Transcribe an in-memory mono float32 audio array."""
        arr = _to_mono_float32_16k(audio_16k, sample_rate, target_sr=16000)
        if arr.size == 0:
            return {"text": "", "segments": [], "duration": 0.0, "model": self._model_id}

        duration_s = round(len(arr) / 16000.0, 2)
        with self.pipeline_lock:
            if self.pipe is None:
                raise RuntimeError("Transcription model is not loaded yet.")
            audio_input = {"raw": arr, "sampling_rate": 16000}
            t0 = time.perf_counter()
            if return_timestamps:
                try:
                    raw = self.pipe(audio_input, return_timestamps=True, chunk_length_s=30, batch_size=1)
                except Exception:
                    raw = self.pipe(audio_input)
            else:
                try:
                    raw = self.pipe(audio_input, return_timestamps=False)
                except TypeError:
                    raw = self.pipe(audio_input)
            elapsed = round(time.perf_counter() - t0, 3)

        segments = self._normalize_segments(raw, fallback_duration=duration_s)
        text = (raw.get("text") or "").strip() if isinstance(raw, dict) else str(raw).strip()
        if not text and segments:
            text = " ".join(s["text"] for s in segments if s.get("text")).strip()
        return {
            "text": text,
            "segments": segments if return_timestamps else [],
            "duration": duration_s,
            "processing_time_s": elapsed,
            "model": self._model_id,
        }

    def transcribe_file(
        self,
        audio_path: str | Path,
        *,
        return_timestamps: bool = True,
    ) -> dict[str, Any]:
        """Decode and transcribe an audio file from disk."""
        audio_16k = decode_audio_file_to_16k(audio_path, target_sr=16000)
        return self.transcribe_audio_array(
            audio_16k,
            sample_rate=16000,
            return_timestamps=return_timestamps,
        )

    def transcribe_bytes(
        self,
        data: bytes,
        filename: str = "audio.wav",
        *,
        return_timestamps: bool = True,
    ) -> dict[str, Any]:
        """Transcribe uploaded audio bytes (WAV, MP3, WebM, OGG, M4A, FLAC)."""
        if not data:
            return {"text": "", "segments": [], "duration": 0.0, "model": self._model_id}

        suffix = Path(filename or "audio.wav").suffix or ".wav"
        tmp_path = None
        try:
            fd, tmp_path = tempfile.mkstemp(prefix="ifw_upload_", suffix=suffix)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            return self.transcribe_file(tmp_path, return_timestamps=return_timestamps)
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    def transcribe_to_segments(self, audio_path: str | Path) -> list[dict[str, Any]]:
        """Adapter matching `conversation_pipeline.process_conversation_transcription`."""
        result = self.transcribe_file(audio_path, return_timestamps=True)
        return result.get("segments", [])

    @staticmethod
    def _normalize_segments(raw: Any, fallback_duration: float) -> list[dict[str, Any]]:
        if not isinstance(raw, dict):
            text = str(raw).strip()
            return [{"start": 0.0, "end": fallback_duration, "text": text}] if text else []

        chunks = raw.get("chunks") or []
        segments: list[dict[str, Any]] = []
        for chunk in chunks:
            ts = chunk.get("timestamp")
            start = float(ts[0]) if (ts and ts[0] is not None) else 0.0
            end = (
                float(ts[1])
                if (ts and len(ts) > 1 and ts[1] is not None)
                else max(start, fallback_duration)
            )
            text = str(chunk.get("text") or "").strip()
            if text:
                segments.append({"start": round(start, 2), "end": round(end, 2), "text": text})

        if segments:
            return segments

        text = str(raw.get("text") or "").strip()
        return [{"start": 0.0, "end": fallback_duration, "text": text}] if text else []
