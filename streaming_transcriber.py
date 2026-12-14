"""Live rolling-utterance streaming transcription for AudioRecorder.

Why rolling-utterance instead of fixed blind slicing:
- Models like NVIDIA Parakeet TDT and Whisper need conversational context and
  perform poorly when audio is chopped mid-word into tiny isolated 2-3s pieces.
- This streamer accumulates audio for the current utterance in memory (no temp
  WAV files), periodically sends the latest utterance buffer to the ASR model
  for live in-place UI updates (coalescing stale previews so slow models never
  lag behind), and commits the utterance cleanly on natural speech pauses,
  soft/hard duration limits, or recording stop.
"""

from __future__ import annotations

from collections import deque
import threading
from typing import Any, Callable, Optional

import numpy as np


def _audio_rms(audio: np.ndarray) -> float:
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))


class StreamingTranscriber:
    """Manages live rolling-context streaming for a single recording session."""

    def __init__(
        self,
        recorder: Any,
        transcribe_fn: Callable[[np.ndarray, int], str],
        on_utterance_update: Callable[[str, bool], None],
        on_log: Optional[Callable[[str], None]] = None,
        *,
        poll_interval_s: float = 0.2,
        update_interval_s: float = 1.2,
        min_preview_seconds: float = 1.0,
        pause_commit_seconds: float = 0.9,
        soft_max_utterance_seconds: float = 14.0,
        soft_pause_seconds: float = 0.25,
        max_utterance_seconds: float = 20.0,
        min_commit_seconds: float = 0.3,
        silence_rms_threshold: float = 0.005,
    ) -> None:
        self._recorder = recorder
        self._transcribe_fn = transcribe_fn
        self._on_utterance_update = on_utterance_update
        self._on_log = on_log

        self.sample_rate = int(getattr(recorder, "target_sample_rate", 16000))
        self.poll_interval_s = float(poll_interval_s)
        self.update_interval_s = float(update_interval_s)
        self.min_preview_seconds = float(min_preview_seconds)
        self.pause_commit_seconds = float(pause_commit_seconds)
        self.soft_max_utterance_seconds = float(soft_max_utterance_seconds)
        self.soft_pause_seconds = float(soft_pause_seconds)
        self.max_utterance_seconds = float(max_utterance_seconds)
        self.min_commit_seconds = float(min_commit_seconds)
        self.silence_rms_threshold = float(silence_rms_threshold)

        # Shared producer -> consumer work coordination:
        # - _final_jobs holds ordered utterances that MUST be transcribed & committed.
        # - _latest_preview holds only the most recent non-final snapshot (coalesced).
        self._work_cond = threading.Condition()
        self._final_jobs: deque[tuple[float, float, np.ndarray]] = deque()
        self._latest_preview: Optional[np.ndarray] = None
        self._producer_done = False

        self._stop_event = threading.Event()
        self._producer_thread: Optional[threading.Thread] = None
        self._consumer_thread: Optional[threading.Thread] = None

        self._result_lock = threading.Lock()
        self._segments: list[dict[str, Any]] = []
        self._texts: list[str] = []

    def _log(self, message: str) -> None:
        if self._on_log:
            try:
                self._on_log(message)
            except Exception:
                pass

    def start(self) -> None:
        """Start background producer and consumer threads."""
        if self._producer_thread is not None:
            return
        self._stop_event.clear()
        with self._work_cond:
            self._producer_done = False
        self._consumer_thread = threading.Thread(
            target=self._consumer_loop,
            name="StreamingConsumer",
            daemon=True,
        )
        self._producer_thread = threading.Thread(
            target=self._producer_loop,
            name="StreamingProducer",
            daemon=True,
        )
        self._consumer_thread.start()
        self._producer_thread.start()

    def request_stop_and_flush(self, timeout: float = 2.0) -> None:
        """Stop polling and wait for the producer to snapshot trailing audio.

        Only joins the lightweight memory-slicing producer thread (not GPU
        inference), so it returns in milliseconds and prevents races if a new
        recording starts immediately afterward.
        """
        self._stop_event.set()
        if self._producer_thread is not None and self._producer_thread.is_alive():
            self._producer_thread.join(timeout=timeout)

    def wait_for_completion(self, timeout: float = 60.0) -> dict[str, Any]:
        """Wait for all committed utterances to finish transcribing and return the result."""
        self.request_stop_and_flush(timeout=min(2.0, timeout))
        if self._consumer_thread is not None and self._consumer_thread.is_alive():
            self._consumer_thread.join(timeout=timeout)

        with self._result_lock:
            return {
                "full_text": " ".join(self._texts).strip(),
                "segments": list(self._segments),
            }

    def _enqueue_preview(self, audio_buf: np.ndarray) -> None:
        with self._work_cond:
            self._latest_preview = audio_buf
            self._work_cond.notify()

    def _enqueue_final(self, start_s: float, end_s: float, audio_buf: np.ndarray) -> None:
        with self._work_cond:
            self._latest_preview = None
            self._final_jobs.append((start_s, end_s, audio_buf))
            self._work_cond.notify()

    def _producer_loop(self) -> None:
        mic_cursor = 0
        loop_cursor = 0
        utterance_parts: list[np.ndarray] = []
        utterance_samples = 0
        utterance_start_samples = 0
        total_samples = 0
        has_speech = False
        quiet_run_samples = 0
        samples_since_preview = 0

        sr = self.sample_rate
        update_samples = max(1, int(round(self.update_interval_s * sr)))
        min_preview_samples = max(1, int(round(self.min_preview_seconds * sr)))
        pause_commit_samples = max(1, int(round(self.pause_commit_seconds * sr)))
        soft_max_samples = max(min_preview_samples, int(round(self.soft_max_utterance_seconds * sr)))
        soft_pause_samples = max(1, int(round(self.soft_pause_seconds * sr)))
        max_samples = max(soft_max_samples, int(round(self.max_utterance_seconds * sr)))
        min_commit_samples = max(1, int(round(self.min_commit_seconds * sr)))
        pre_roll_samples = int(round(0.35 * sr))

        def _merge_parts() -> np.ndarray:
            if len(utterance_parts) == 1:
                return utterance_parts[0]
            return np.concatenate(utterance_parts)

        def _reset_utterance(keep_tail_buf: Optional[np.ndarray] = None) -> None:
            nonlocal utterance_parts, utterance_samples, utterance_start_samples
            nonlocal has_speech, quiet_run_samples, samples_since_preview
            if keep_tail_buf is not None and keep_tail_buf.size > 0:
                utterance_parts = [keep_tail_buf]
                utterance_samples = int(keep_tail_buf.size)
                utterance_start_samples = max(0, total_samples - utterance_samples)
            else:
                utterance_parts = []
                utterance_samples = 0
                utterance_start_samples = total_samples
            has_speech = False
            quiet_run_samples = 0
            samples_since_preview = 0

        try:
            while not self._stop_event.is_set() and self._recorder.is_recording:
                audio_slice, mic_cursor, loop_cursor = self._recorder.read_live_audio_chunk(
                    mic_cursor=mic_cursor,
                    loop_cursor=loop_cursor,
                )
                if audio_slice is not None and audio_slice.size > 0:
                    slice_len = int(audio_slice.size)
                    total_samples += slice_len
                    utterance_parts.append(audio_slice)
                    utterance_samples += slice_len
                    samples_since_preview += slice_len

                    slice_is_speech = _audio_rms(audio_slice) >= self.silence_rms_threshold
                    if slice_is_speech:
                        has_speech = True
                        quiet_run_samples = 0
                    elif has_speech:
                        quiet_run_samples += slice_len
                    else:
                        # No speech yet: keep only a small pre-roll of room tone
                        if utterance_samples > pre_roll_samples:
                            buf = _merge_parts()
                            _reset_utterance(keep_tail_buf=buf[-pre_roll_samples:])

                    if has_speech:
                        should_commit = (
                            (quiet_run_samples >= pause_commit_samples and utterance_samples >= min_commit_samples)
                            or (utterance_samples >= soft_max_samples and quiet_run_samples >= soft_pause_samples)
                            or (utterance_samples >= max_samples)
                        )
                        if should_commit:
                            buf = _merge_parts()
                            start_s = utterance_start_samples / float(sr)
                            end_s = total_samples / float(sr)
                            self._enqueue_final(start_s, end_s, buf)
                            _reset_utterance()
                        elif (
                            utterance_samples >= min_preview_samples
                            and samples_since_preview >= update_samples
                        ):
                            buf = _merge_parts()
                            utterance_parts = [buf]
                            samples_since_preview = 0
                            self._enqueue_preview(buf)

                self._stop_event.wait(self.poll_interval_s)

            # Final flush of any remaining audio after stop_recording() finished
            audio_slice, mic_cursor, loop_cursor = self._recorder.read_live_audio_chunk(
                mic_cursor=mic_cursor,
                loop_cursor=loop_cursor,
            )
            if audio_slice is not None and audio_slice.size > 0:
                total_samples += int(audio_slice.size)
                utterance_parts.append(audio_slice)
                utterance_samples += int(audio_slice.size)
                if _audio_rms(audio_slice) >= self.silence_rms_threshold:
                    has_speech = True

            if has_speech and utterance_samples >= min_commit_samples and utterance_parts:
                buf = _merge_parts()
                if _audio_rms(buf) >= self.silence_rms_threshold:
                    start_s = utterance_start_samples / float(sr)
                    end_s = total_samples / float(sr)
                    self._enqueue_final(start_s, end_s, buf)
        except Exception as exc:
            self._log(f"Streaming capture error: {exc}")
        finally:
            with self._work_cond:
                self._producer_done = True
                self._work_cond.notify_all()

    def _consumer_loop(self) -> None:
        while True:
            is_final = False
            start_s = 0.0
            end_s = 0.0
            audio_buf: Optional[np.ndarray] = None

            with self._work_cond:
                while not self._final_jobs and self._latest_preview is None and not self._producer_done:
                    self._work_cond.wait()

                if self._final_jobs:
                    start_s, end_s, audio_buf = self._final_jobs.popleft()
                    is_final = True
                elif self._latest_preview is not None and not self._producer_done:
                    audio_buf = self._latest_preview
                    self._latest_preview = None
                    is_final = False
                elif self._producer_done:
                    break

            if audio_buf is None:
                continue

            try:
                text = (self._transcribe_fn(audio_buf, self.sample_rate) or "").strip()
                if is_final:
                    if text:
                        with self._result_lock:
                            self._texts.append(text)
                            self._segments.append(
                                {
                                    "start": round(start_s, 2),
                                    "end": round(end_s, 2),
                                    "text": text,
                                }
                            )
                    # Always notify on final so the UI finalizes/clears the active mark
                    self._on_utterance_update(text, True)
                elif text:
                    self._on_utterance_update(text, False)
            except Exception as exc:
                self._log(f"Streaming chunk transcription error: {exc}")
                if is_final:
                    try:
                        self._on_utterance_update("", True)
                    except Exception:
                        pass
