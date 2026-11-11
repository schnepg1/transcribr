"""Hybrid transcript/waveform pause detection and timeline remapping."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import wave
from typing import Any, Mapping, Sequence

import numpy as np


Interval = tuple[float, float]


@dataclass(frozen=True)
class PauseCutSettings:
    enabled: bool = False
    minimum_pause_seconds: float = 0.80
    keep_padding_seconds: float = 0.12
    # A low manual floor lets the adaptive noise-floor calculation choose the
    # useful threshold for each recording. Raising it makes cuts more aggressive.
    silence_threshold_db: float = -60.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any] | None) -> "PauseCutSettings":
        if not value:
            return cls()
        allowed = cls.__dataclass_fields__.keys()
        return validate_pause_settings(
            cls(**{key: value[key] for key in allowed if key in value})
        )


@dataclass(frozen=True)
class PauseAnalysis:
    removal_intervals: tuple[Interval, ...]
    keep_intervals: tuple[Interval, ...]
    original_duration: float
    output_duration: float
    removed_seconds: float
    energy_threshold_db: float
    detected_quiet_seconds: float = 0.0
    timestamp_quality: str = "word"
    candidate_quiet_intervals: tuple[Interval, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_duration": round(self.original_duration, 6),
            "output_duration": round(self.output_duration, 6),
            "removed_seconds": round(self.removed_seconds, 6),
            "energy_threshold_db": round(self.energy_threshold_db, 3),
            "detected_quiet_seconds": round(self.detected_quiet_seconds, 6),
            "timestamp_quality": self.timestamp_quality,
            "candidate_quiet_intervals": [
                {"start": round(start, 6), "end": round(end, 6)}
                for start, end in self.candidate_quiet_intervals
            ],
            "removal_intervals": [
                {"start": round(start, 6), "end": round(end, 6)}
                for start, end in self.removal_intervals
            ],
            "keep_intervals": [
                {"start": round(start, 6), "end": round(end, 6)}
                for start, end in self.keep_intervals
            ],
        }


def coerce_pause_settings(
    value: PauseCutSettings | Mapping[str, Any] | None,
) -> PauseCutSettings:
    if value is None:
        return PauseCutSettings()
    if isinstance(value, PauseCutSettings):
        return validate_pause_settings(value)
    if isinstance(value, Mapping):
        return PauseCutSettings.from_dict(value)
    raise TypeError("Pause removal settings must be a PauseCutSettings, mapping, or None.")


def validate_pause_settings(settings: PauseCutSettings) -> PauseCutSettings:
    return replace(
        settings,
        enabled=bool(settings.enabled),
        minimum_pause_seconds=_clamp(
            settings.minimum_pause_seconds, 0.35, 5.0, 0.80
        ),
        keep_padding_seconds=_clamp(
            settings.keep_padding_seconds, 0.04, 0.60, 0.12
        ),
        silence_threshold_db=_clamp(
            settings.silence_threshold_db, -70.0, -10.0, -60.0
        ),
    )


def analyze_pauses(
    wav_path: str | Path,
    words: Sequence[Any],
    duration: float,
    settings: PauseCutSettings | Mapping[str, Any],
    timestamp_quality: str = "word",
) -> PauseAnalysis:
    """Find removable pauses exclusively from the audio waveform.

    Word timestamps are retained for subtitle timing, but are intentionally not
    used for pause cutting because inaccurate alignment can hide real silence.
    """
    settings = coerce_pause_settings(settings)
    duration = max(0.0, float(duration))
    timestamp_quality = _normalize_timestamp_quality(timestamp_quality)
    if not settings.enabled or duration <= 0:
        keep = ((0.0, duration),) if duration > 0 else ()
        return PauseAnalysis(
            (),
            keep,
            duration,
            duration,
            0.0,
            settings.silence_threshold_db,
            timestamp_quality=timestamp_quality,
        )

    frame_db, frame_seconds = waveform_energy(wav_path)
    return analyze_pause_energy(
        frame_db,
        frame_seconds,
        duration,
        settings,
        words,
        timestamp_quality=timestamp_quality,
    )


def analyze_pause_energy(
    frame_db: np.ndarray,
    frame_seconds: float,
    duration: float,
    settings: PauseCutSettings | Mapping[str, Any],
    words: Sequence[Any] = (),
    timestamp_quality: str = "word",
) -> PauseAnalysis:
    """Analyze already-decoded waveform energy for a fast interactive preview."""
    settings = coerce_pause_settings(settings)
    duration = max(0.0, float(duration))
    timestamp_quality = _normalize_timestamp_quality(timestamp_quality)
    if not settings.enabled or duration <= 0:
        keep = ((0.0, duration),) if duration > 0 else ()
        return PauseAnalysis(
            (), keep, duration, duration, 0.0, settings.silence_threshold_db,
            timestamp_quality=timestamp_quality,
        )

    adaptive_threshold = _adaptive_energy_threshold(frame_db)
    # The automatic value follows the recording's measured room tone and
    # speech level. The slider acts as a floor: moving it upward (towards 0 dB)
    # deliberately treats more low-level sound as removable silence.
    threshold = max(adaptive_threshold, settings.silence_threshold_db)
    quiet_mask = _smoothed_quiet_mask(frame_db, threshold)

    # Scan the complete waveform, including the leading and trailing edges.
    # Joining only tiny gaps prevents a click from splitting a long pause while
    # still preserving meaningful non-speech sounds.
    raw_quiet_runs = _quiet_runs(
        quiet_mask,
        frame_seconds,
        0.0,
        duration,
        minimum_duration=max(0.04, frame_seconds * 2),
    )
    raw_quiet_runs = _merge_intervals(raw_quiet_runs, join_gap=0.06)
    candidates = [
        (start, end)
        for start, end in raw_quiet_runs
        if end - start >= settings.minimum_pause_seconds
    ]

    removals: list[Interval] = []
    padding = settings.keep_padding_seconds
    boundary_tolerance = frame_seconds * 1.5
    for raw_start, raw_end in candidates:
        candidate_start = raw_start + (
            0.0 if raw_start <= boundary_tolerance else padding
        )
        candidate_end = raw_end - (
            0.0 if raw_end >= duration - boundary_tolerance else padding
        )
        if candidate_end - candidate_start >= 0.025:
            removals.append((candidate_start, candidate_end))

    merged_removals = tuple(_merge_intervals(removals, join_gap=0.025))
    keep_intervals = tuple(complement_intervals(merged_removals, duration))
    removed_seconds = sum(end - start for start, end in merged_removals)
    detected_quiet_seconds = sum(end - start for start, end in candidates)
    output_duration = max(0.0, duration - removed_seconds)
    return PauseAnalysis(
        merged_removals,
        keep_intervals,
        duration,
        output_duration,
        removed_seconds,
        threshold,
        detected_quiet_seconds,
        timestamp_quality,
        tuple(candidates),
    )


def complement_intervals(
    removals: Sequence[Interval], duration: float
) -> list[Interval]:
    cursor = 0.0
    keep: list[Interval] = []
    for start, end in _merge_intervals(removals):
        start = max(0.0, min(duration, start))
        end = max(start, min(duration, end))
        if start - cursor >= 0.025:
            keep.append((cursor, start))
        cursor = max(cursor, end)
    if duration - cursor >= 0.025:
        keep.append((cursor, duration))
    return keep


def remap_time(seconds: float, removals: Sequence[Interval]) -> float:
    """Map an original-media timestamp onto the cut timeline."""
    seconds = max(0.0, float(seconds))
    removed_before = 0.0
    for start, end in removals:
        if seconds >= end:
            removed_before += end - start
            continue
        if seconds > start:
            return max(0.0, start - removed_before)
        break
    return max(0.0, seconds - removed_before)


def remap_words(words: Sequence[Any], removals: Sequence[Interval]) -> list[Any]:
    remapped = []
    for word in words:
        start = remap_time(word.start, removals)
        end = max(start + 0.02, remap_time(word.end, removals))
        remapped.append(replace(word, start=start, end=end))
    return remapped


def remap_cues(cues: Sequence[Any], removals: Sequence[Interval]) -> list[Any]:
    remapped = []
    for cue in cues:
        words = remap_words(cue.words, removals)
        start = remap_time(cue.start, removals)
        end = max(words[-1].end if words else start + 0.02, remap_time(cue.end, removals))
        remapped.append(replace(cue, start=start, end=end, words=words))
    return remapped


def waveform_energy(
    wav_path: str | Path, frame_duration: float = 0.02
) -> tuple[np.ndarray, float]:
    with wave.open(str(wav_path), "rb") as source:
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        sample_rate = source.getframerate()
        frame_size = max(1, round(sample_rate * frame_duration))
        energy_chunks: list[np.ndarray] = []
        carry = np.empty(0, dtype=np.float32)
        while True:
            raw = source.readframes(frame_size * 2048)
            if not raw:
                break
            samples = _decode_pcm(raw, sample_width)
            if channels > 1:
                samples = samples[: len(samples) - len(samples) % channels]
                samples = samples.reshape(-1, channels).mean(axis=1)
            samples = samples.astype(np.float32, copy=False)
            if carry.size:
                samples = np.concatenate((carry, samples))
            complete_samples = (len(samples) // frame_size) * frame_size
            if complete_samples:
                frames = samples[:complete_samples].reshape(-1, frame_size)
                energy_chunks.append(np.sqrt(np.mean(frames * frames, axis=1)))
            carry = samples[complete_samples:].copy()
    if carry.size:
        padded = np.pad(carry, (0, frame_size - len(carry)))
        energy_chunks.append(
            np.sqrt(np.mean(padded.reshape(1, frame_size) ** 2, axis=1))
        )
    if not energy_chunks:
        return np.array([-120.0], dtype=np.float32), frame_size / sample_rate
    rms = np.concatenate(energy_chunks)
    db = 20.0 * np.log10(np.maximum(rms, 1e-7))
    return db.astype(np.float32), frame_size / sample_rate


def _decode_pcm(raw: bytes, sample_width: int) -> np.ndarray:
    if sample_width == 1:
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if sample_width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if sample_width == 3:
        values = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        combined = (
            values[:, 0].astype(np.int32)
            | (values[:, 1].astype(np.int32) << 8)
            | (values[:, 2].astype(np.int32) << 16)
        )
        signed = (combined ^ 0x800000) - 0x800000
        return signed.astype(np.float32) / 8388608.0
    if sample_width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    raise ValueError(f"Unsupported WAV sample width: {sample_width} bytes")


def _adaptive_energy_threshold(
    frame_db: np.ndarray,
) -> float:
    finite = frame_db[np.isfinite(frame_db)]
    if finite.size == 0:
        return -60.0

    noise_floor = float(np.percentile(finite, 20))
    speech_level = float(np.percentile(finite, 95))

    if speech_level <= noise_floor + 4.0:
        return speech_level - 6.0

    # Stay above the measured floor, but never demand more than 35 dB of
    # separation from speech. The latter handles files containing both digital
    # silence and ordinary room tone.
    threshold = max(noise_floor + 6.0, speech_level - 35.0)
    return min(speech_level - 6.0, threshold)


def _smoothed_quiet_mask(frame_db: np.ndarray, threshold: float) -> np.ndarray:
    active = frame_db >= threshold
    if len(active) < 5:
        return ~active
    active_votes = np.convolve(active.astype(np.int8), np.ones(5, dtype=np.int8), mode="same")
    return active_votes < 2


def _quiet_runs(
    quiet_mask: np.ndarray,
    frame_seconds: float,
    start: float,
    end: float,
    minimum_duration: float,
) -> list[Interval]:
    start_index = max(0, int(np.floor(start / frame_seconds)))
    end_index = min(len(quiet_mask), int(np.ceil(end / frame_seconds)))
    runs: list[Interval] = []
    run_start: int | None = None
    for index in range(start_index, end_index):
        if quiet_mask[index] and run_start is None:
            run_start = index
        if run_start is not None and (not quiet_mask[index] or index == end_index - 1):
            run_end = index if not quiet_mask[index] else index + 1
            quiet_start = max(start, run_start * frame_seconds)
            quiet_end = min(end, run_end * frame_seconds)
            if quiet_end - quiet_start >= minimum_duration:
                runs.append((quiet_start, quiet_end))
            run_start = None
    return runs


def _normalize_timestamp_quality(value: Any) -> str:
    normalized = str(value or "").strip().lower()
    if normalized in {"segment", "segment_estimated", "estimated"}:
        return "segment_estimated"
    if normalized == "waveform":
        return "waveform"
    return "word"


def _merge_intervals(
    intervals: Sequence[Interval], join_gap: float = 0.0
) -> list[Interval]:
    ordered = sorted(
        (float(start), float(end))
        for start, end in intervals
        if float(end) > float(start)
    )
    merged: list[list[float]] = []
    for start, end in ordered:
        if not merged or start > merged[-1][1] + join_gap:
            merged.append([start, end])
        else:
            merged[-1][1] = max(merged[-1][1], end)
    return [(start, end) for start, end in merged]


def _clamp(value: Any, low: float, high: float, fallback: float) -> float:
    try:
        return max(low, min(high, float(value)))
    except (TypeError, ValueError):
        return fallback
