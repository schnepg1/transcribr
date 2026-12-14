"""Hugging Face Transformers Parakeet TDT wrapper with native duration timestamps.

Transformers v5's generic AutomaticSpeechRecognitionPipeline does not forward
TDT durations into ParakeetProcessor.decode(), causing return_timestamps=True
and return_timestamps="word" to fail or return invalid offsets.  This adapter
uses AutoModelForTDT + AutoProcessor directly and exposes the same callable
interface expected by main.py and subtitle_pipeline.py.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Sequence
import re

import numpy as np


_SENTENCE_END_RE = re.compile(r"[.!?…]+[\"'”’\)\]]*$")
_ATTACH_TO_PREVIOUS_TOKENS = {
    ".",
    ",",
    "!",
    "?",
    ";",
    ":",
    "%",
    "…",
    ")",
    "]",
    "}",
    "»",
    "”",
    "’",
    "'",
    "-",
    "/",
}


def is_parakeet_tdt_model(model_id: str | None) -> bool:
    """Return True if the model identifier refers to a Parakeet TDT checkpoint."""
    if not model_id:
        return False
    lowered = model_id.lower()
    return "parakeet" in lowered and "tdt" in lowered


def _to_mono_float32(audio: np.ndarray) -> np.ndarray:
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 0:
        return np.zeros(0, dtype=np.float32)
    if arr.ndim > 1:
        # Handle both (samples, channels) and (channels, samples)
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = arr.mean(axis=0)
        else:
            arr = arr.mean(axis=-1)
    return np.ascontiguousarray(arr, dtype=np.float32)


def load_audio_for_parakeet(audio_input: Any, target_sr: int = 16000) -> np.ndarray:
    """Normalize a path, pipeline dict, or ndarray to mono float32 at target_sr."""
    sr = target_sr
    if isinstance(audio_input, (str, Path)):
        path_str = str(audio_input)
        try:
            import soundfile as sf

            data, sr = sf.read(path_str, dtype="float32", always_2d=False)
            audio = _to_mono_float32(data)
        except Exception:
            import librosa

            audio, sr = librosa.load(path_str, sr=target_sr, mono=True)
            audio = _to_mono_float32(audio)
    elif isinstance(audio_input, dict):
        raw = audio_input.get("raw")
        if raw is None:
            raw = audio_input.get("array")
        if raw is None:
            raise ValueError("Audio input dict must contain a 'raw' or 'array' key.")
        sr = int(audio_input.get("sampling_rate") or target_sr)
        audio = _to_mono_float32(raw)
    elif isinstance(audio_input, np.ndarray):
        audio = _to_mono_float32(audio_input)
    else:
        raise TypeError(f"Unsupported audio input type for Parakeet TDT: {type(audio_input)!r}")

    if audio.size == 0:
        return audio

    if sr != target_sr:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=target_sr).astype(np.float32)
    return audio


def tokens_to_words(
    token_timestamps: Sequence[dict[str, Any]],
    raw_tokens: Sequence[str] | None = None,
    time_offset: float = 0.0,
) -> list[dict[str, Any]]:
    """Merge subword TDT token timestamps into word-level ASR pipeline chunks."""
    words: list[dict[str, Any]] = []
    current_text = ""
    current_start: float | None = None
    current_end: float | None = None

    use_raw = raw_tokens is not None and len(raw_tokens) == len(token_timestamps)

    for idx, entry in enumerate(token_timestamps):
        piece = str(entry.get("token", ""))
        if not piece:
            continue

        start = max(0.0, float(entry.get("start", 0.0)) + time_offset)
        end = max(start, float(entry.get("end", start)) + time_offset)

        raw = raw_tokens[idx] if use_raw else ""
        stripped = piece.strip()
        if not stripped:
            continue

        starts_with_boundary = (
            piece[0].isspace()
            or raw.startswith("\u2581")
            or raw.startswith(" ")
        )
        is_punctuation_attach = stripped in _ATTACH_TO_PREVIOUS_TOKENS

        if current_text and starts_with_boundary and not is_punctuation_attach:
            words.append(
                {
                    "text": current_text,
                    "timestamp": (current_start, max(current_start, current_end)),
                }
            )
            current_text = stripped
            current_start = start
            current_end = end
        elif not current_text:
            current_text = stripped
            current_start = start
            current_end = end
        else:
            current_text += stripped
            current_end = max(current_end, end)

    if current_text and current_start is not None and current_end is not None:
        words.append(
            {
                "text": current_text,
                "timestamp": (current_start, max(current_start, current_end)),
            }
        )

    return words


def words_to_segments(
    word_chunks: Sequence[dict[str, Any]],
    *,
    pause_threshold_s: float = 0.8,
    max_segment_duration_s: float = 12.0,
    max_words_per_segment: int = 28,
) -> list[dict[str, Any]]:
    """Group word-level chunks into natural sentence/utterance segments."""
    if not word_chunks:
        return []

    segments: list[dict[str, Any]] = []
    bucket: list[dict[str, Any]] = []

    def flush() -> None:
        if not bucket:
            return
        text = " ".join(str(item["text"]).strip() for item in bucket if str(item["text"]).strip())
        start = float(bucket[0]["timestamp"][0])
        end = float(bucket[-1]["timestamp"][1])
        if text:
            segments.append({"text": text, "timestamp": (start, max(start, end))})
        bucket.clear()

    for word in word_chunks:
        text = str(word.get("text", "")).strip()
        ts = word.get("timestamp")
        if not text or not ts or len(ts) != 2:
            continue
        start, end = float(ts[0]), float(ts[1])

        if bucket:
            prev_end = float(bucket[-1]["timestamp"][1])
            seg_start = float(bucket[0]["timestamp"][0])
            gap = start - prev_end
            if (
                gap >= pause_threshold_s
                or (end - seg_start) >= max_segment_duration_s
                or len(bucket) >= max_words_per_segment
            ):
                flush()

        bucket.append({"text": text, "timestamp": (start, max(start, end))})

        if _SENTENCE_END_RE.search(text):
            flush()

    flush()
    return segments


class ParakeetTDTPipeline:
    """Callable ASR pipeline wrapper around Hugging Face ParakeetForTDT."""

    def __init__(
        self,
        model: Any,
        processor: Any,
        device: str = "cpu",
        dtype: Any = None,
        default_chunk_length_s: float = 60.0,
    ) -> None:
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype if dtype is not None else getattr(model, "dtype", None)
        self.default_chunk_length_s = float(default_chunk_length_s)
        self.sampling_rate = int(
            getattr(getattr(processor, "feature_extractor", None), "sampling_rate", 16000)
        )

    @classmethod
    def from_pretrained(
        cls,
        model_id: str,
        device: str = "cpu",
        dtype: Any = None,
        log: Callable[[str], None] | None = None,
    ) -> "ParakeetTDTPipeline":
        import torch
        from transformers import AutoProcessor

        try:
            from transformers import AutoModelForTDT as model_cls
        except ImportError:
            from transformers import ParakeetForTDT as model_cls

        if dtype is None:
            if device.startswith("cuda") and torch.cuda.is_available():
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32

        def _load(local_only: bool):
            kwargs: dict[str, Any] = {"local_files_only": local_only}
            try:
                model = model_cls.from_pretrained(model_id, dtype=dtype, **kwargs)
            except TypeError:
                model = model_cls.from_pretrained(model_id, torch_dtype=dtype, **kwargs)
            processor = AutoProcessor.from_pretrained(model_id, **kwargs)
            return model, processor

        try:
            model, processor = _load(local_only=True)
            if log:
                log(f"Using cached {model_id} model (no internet connection required).")
        except OSError:
            if log:
                log(f"{model_id} is not fully cached; downloading it now...")
            model, processor = _load(local_only=False)

        model = model.to(device=device, dtype=dtype)
        model.eval()
        return cls(model=model, processor=processor, device=device, dtype=dtype)

    def _extract_raw_tokens(self, sequence_ids: Any) -> list[str]:
        tokenizer = getattr(self.processor, "tokenizer", None)
        if tokenizer is None:
            return []

        pad_id = getattr(tokenizer, "pad_token_id", None)
        blank_id = getattr(self.processor, "blank_token_id", None)
        skip_ids = {tid for tid in (pad_id, blank_id) if tid is not None}

        if hasattr(sequence_ids, "tolist"):
            ids = sequence_ids.tolist()
        else:
            ids = list(sequence_ids)

        kept_ids = [int(tid) for tid in ids if int(tid) not in skip_ids]
        if not kept_ids:
            return []
        return list(tokenizer.convert_ids_to_tokens(kept_ids))

    def _transcribe_slice(
        self,
        audio_slice: np.ndarray,
        return_timestamps: bool | str,
        time_offset: float,
    ) -> tuple[str, list[dict[str, Any]]]:
        import torch

        if audio_slice.size == 0:
            return "", []

        inputs = self.processor(
            audio_slice,
            sampling_rate=self.sampling_rate,
        )
        if hasattr(inputs, "to"):
            inputs = inputs.to(self.device, dtype=self.dtype)
        else:
            inputs = {
                k: v.to(self.device, dtype=self.dtype if v.is_floating_point() else v.dtype)
                if hasattr(v, "to")
                else v
                for k, v in inputs.items()
            }

        slice_duration_s = len(audio_slice) / float(self.sampling_rate)
        max_new_tokens = max(512, int(round(slice_duration_s * 20)))

        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                return_dict_in_generate=True,
                max_new_tokens=max_new_tokens,
            )

        sequences = output.sequences
        durations = getattr(output, "durations", None)

        if return_timestamps and durations is not None:
            decoded_text, proc_timestamps = self.processor.decode(
                sequences,
                durations=durations,
                skip_special_tokens=True,
            )
            if isinstance(decoded_text, list):
                text = " ".join(str(t).strip() for t in decoded_text if str(t).strip())
            else:
                text = str(decoded_text).strip()

            token_ts = proc_timestamps[0] if proc_timestamps else []
            seq_row = sequences[0] if len(sequences) > 0 else []
            raw_tokens = self._extract_raw_tokens(seq_row)
            word_chunks = tokens_to_words(token_ts, raw_tokens=raw_tokens, time_offset=time_offset)
            if return_timestamps == "word":
                return text, word_chunks
            return text, words_to_segments(word_chunks)

        decoded = self.processor.decode(sequences, skip_special_tokens=True)
        if isinstance(decoded, list):
            text = " ".join(str(t).strip() for t in decoded if str(t).strip())
        else:
            text = str(decoded).strip()

        if return_timestamps and text:
            duration = len(audio_slice) / float(self.sampling_rate)
            return text, [{"text": text, "timestamp": (time_offset, time_offset + duration)}]
        return text, []

    def __call__(
        self,
        inputs: Any,
        *,
        return_timestamps: bool | str = False,
        chunk_length_s: float | None = None,
        batch_size: int | None = None,  # accepted for Whisper pipeline API compatibility
        **kwargs: Any,
    ) -> dict[str, Any]:
        del batch_size, kwargs

        audio = load_audio_for_parakeet(inputs, target_sr=self.sampling_rate)
        if audio.size == 0:
            result: dict[str, Any] = {"text": ""}
            if return_timestamps:
                result["chunks"] = []
            return result

        effective_chunk_s = float(chunk_length_s) if chunk_length_s else self.default_chunk_length_s
        chunk_samples = max(1, int(round(effective_chunk_s * self.sampling_rate)))

        text_parts: list[str] = []
        all_chunks: list[dict[str, Any]] = []

        for start_sample in range(0, len(audio), chunk_samples):
            audio_slice = audio[start_sample : start_sample + chunk_samples]
            if audio_slice.size == 0:
                continue
            offset = start_sample / float(self.sampling_rate)
            slice_text, slice_chunks = self._transcribe_slice(
                audio_slice,
                return_timestamps=return_timestamps,
                time_offset=offset,
            )
            if slice_text:
                text_parts.append(slice_text)
            all_chunks.extend(slice_chunks)

        output_dict: dict[str, Any] = {"text": " ".join(text_parts).strip()}
        if return_timestamps:
            output_dict["chunks"] = all_chunks
        return output_dict
