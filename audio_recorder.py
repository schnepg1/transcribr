import threading
import time
from pathlib import Path
from typing import Dict, Optional, Tuple, Any
import numpy as np
import scipy.signal
from scipy.io.wavfile import write as wavfile_write
import pyaudiowpatch as pyaudio

RECORDINGS_DIR = Path("recordings")

class AudioRecorder:
    """Handles high-performance audio recording for Microphone, Desktop (WASAPI Loopback),

    or Both (Conversation / Mediation mode with dual-track separation).
    """

    def __init__(self, target_sample_rate: int = 16000):
        self.target_sample_rate = target_sample_rate
        self.is_recording = False
        self.mode = "both"  # "mic", "desktop", "both"
        
        self._pa: Optional[pyaudio.PyAudio] = None
        self._mic_stream = None
        self._loop_stream = None
        self._silence_stream = None
        
        self._mic_chunks = []
        self._loop_chunks = []
        
        self._mic_info = None
        self._loop_info = None
        self._speaker_info = None
        
        self._lock = threading.Lock()
        self._silence_thread: Optional[threading.Thread] = None
        self._silence_active = False

    @staticmethod
    def get_devices() -> Dict[str, Any]:
        """Discover available WASAPI input and output devices."""
        p = pyaudio.PyAudio()
        results = {"mics": [], "speakers": [], "default_mic": None, "default_speaker": None, "default_loopback": None}
        try:
            try:
                wasapi_info = p.get_host_api_info_by_type(pyaudio.paWASAPI)
                wasapi_idx = wasapi_info["index"]
            except OSError:
                wasapi_idx = None

            for i in range(p.get_device_count()):
                dev = p.get_device_info_by_index(i)
                if wasapi_idx is not None and dev["hostApi"] != wasapi_idx:
                    continue
                
                is_loopback = dev.get("isLoopbackDevice", False)
                if dev["maxInputChannels"] > 0 and not is_loopback:
                    results["mics"].append({"index": i, "name": dev["name"], "channels": dev["maxInputChannels"], "rate": int(dev["defaultSampleRate"])})
                elif dev["maxOutputChannels"] > 0 and not is_loopback:
                    results["speakers"].append({"index": i, "name": dev["name"], "channels": dev["maxOutputChannels"], "rate": int(dev["defaultSampleRate"])})

            if wasapi_idx is not None:
                def_out_idx = wasapi_info.get("defaultOutputDevice")
                if def_out_idx is not None and def_out_idx >= 0:
                    speaker = p.get_device_info_by_index(def_out_idx)
                    results["default_speaker"] = {"index": def_out_idx, "name": speaker["name"]}
                    for loop in p.get_loopback_device_info_generator():
                        if speaker["name"] in loop["name"]:
                            results["default_loopback"] = {"index": loop["index"], "name": loop["name"], "channels": loop["maxInputChannels"], "rate": int(loop["defaultSampleRate"])}
                            break

                def_in_idx = wasapi_info.get("defaultInputDevice")
                if def_in_idx is not None and def_in_idx >= 0:
                    mic = p.get_device_info_by_index(def_in_idx)
                    results["default_mic"] = {"index": def_in_idx, "name": mic["name"], "channels": mic["maxInputChannels"], "rate": int(mic["defaultSampleRate"])}
        finally:
            p.terminate()

        return results

    def _resolve_devices(self):
        """Find default mic, speaker and loopback devices using PyAudio instance."""
        try:
            wasapi_info = self._pa.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError as e:
            raise RuntimeError(f"WASAPI is not available on this system: {e}")

        # Resolve speaker
        speaker_idx = wasapi_info.get("defaultOutputDevice")
        if speaker_idx is None or speaker_idx < 0:
            raise RuntimeError("No default audio output device found.")
        self._speaker_info = self._pa.get_device_info_by_index(speaker_idx)

        # Resolve loopback
        self._loop_info = None
        for loop in self._pa.get_loopback_device_info_generator():
            if self._speaker_info["name"] in loop["name"]:
                self._loop_info = loop
                break
        if not self._loop_info:
            for loop in self._pa.get_loopback_device_info_generator():
                self._loop_info = loop
                break
        if not self._loop_info and self.mode in ("desktop", "both"):
            raise RuntimeError("No WASAPI loopback device available to record computer audio.")

        # Resolve mic
        mic_idx = wasapi_info.get("defaultInputDevice")
        if mic_idx is not None and mic_idx >= 0:
            self._mic_info = self._pa.get_device_info_by_index(mic_idx)
        elif self.mode in ("mic", "both"):
            raise RuntimeError("No default microphone found.")

    def start_recording(self, mode: str = "both"):
        """Starts recording asynchronously.

        mode: 'mic', 'desktop', or 'both'
        """
        with self._lock:
            if self.is_recording:
                return

            self.mode = mode
            self._mic_chunks = []
            self._loop_chunks = []
            self._pa = pyaudio.PyAudio()

            self._resolve_devices()

            frames_per_buffer = 1024

            # Callback for Microphone
            def mic_callback(in_data, frame_count, time_info, status):
                if self.is_recording and in_data:
                    self._mic_chunks.append(in_data)
                return (None, pyaudio.paContinue)

            # Callback for Loopback (Desktop audio)
            def loop_callback(in_data, frame_count, time_info, status):
                if self.is_recording and in_data:
                    self._loop_chunks.append(in_data)
                return (None, pyaudio.paContinue)

            # Open streams based on mode
            if self.mode in ("mic", "both"):
                mic_sr = int(self._mic_info["defaultSampleRate"])
                mic_ch = int(self._mic_info["maxInputChannels"])
                self._mic_stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=mic_ch,
                    rate=mic_sr,
                    input=True,
                    input_device_index=self._mic_info["index"],
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=mic_callback,
                )

            if self.mode in ("desktop", "both"):
                loop_sr = int(self._loop_info["defaultSampleRate"])
                loop_ch = int(self._loop_info["maxInputChannels"])
                self._loop_stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=loop_ch,
                    rate=loop_sr,
                    input=True,
                    input_device_index=self._loop_info["index"],
                    frames_per_buffer=frames_per_buffer,
                    stream_callback=loop_callback,
                )

                # Keep-alive silent playback stream so Windows WASAPI loopback
                # clock continues delivering frames even during desktop silence
                speaker_ch = min(2, int(self._speaker_info["maxOutputChannels"]))
                speaker_sr = int(self._speaker_info["defaultSampleRate"])
                self._silence_stream = self._pa.open(
                    format=pyaudio.paInt16,
                    channels=speaker_ch,
                    rate=speaker_sr,
                    output=True,
                    output_device_index=self._speaker_info["index"],
                    frames_per_buffer=frames_per_buffer,
                )
                self._silence_active = True
                self._silence_thread = threading.Thread(
                    target=self._silence_worker,
                    args=(speaker_ch, frames_per_buffer),
                    daemon=True,
                )
                self._silence_thread.start()

            self.is_recording = True

            if self._mic_stream:
                self._mic_stream.start_stream()
            if self._loop_stream:
                self._loop_stream.start_stream()

    def _silence_worker(self, channels: int, frames: int):
        """Streams zeroes to the default output to keep WASAPI loopback active during silence."""
        silence_bytes = b"\x00" * (frames * channels * 2)
        while self._silence_active:
            try:
                if self._silence_stream and self._silence_stream.is_active():
                    self._silence_stream.write(silence_bytes, exception_on_underflow=False)
                else:
                    break
            except Exception:
                break
            time.sleep(0.01)

    def _convert_pcm_chunks_to_mono_16k(
        self,
        raw_chunks,
        channels: int,
        sample_rate: int,
        front_two_only: bool = False,
    ) -> Optional[np.ndarray]:
        """Convert raw int16 PCM byte chunks to mono float32 at target_sample_rate."""
        if not raw_chunks or channels <= 0 or sample_rate <= 0:
            return None

        raw_bytes = b"".join(raw_chunks)
        if not raw_bytes:
            return None

        frame_bytes = channels * 2  # int16 = 2 bytes per sample
        usable_bytes = (len(raw_bytes) // frame_bytes) * frame_bytes
        if usable_bytes <= 0:
            return None

        arr = np.frombuffer(raw_bytes[:usable_bytes], dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            arr = arr.reshape(-1, channels)
            if front_two_only:
                arr = arr[:, :2].mean(axis=1)
            else:
                arr = arr.mean(axis=1)

        if arr.size == 0:
            return None

        if sample_rate != self.target_sample_rate:
            arr = scipy.signal.resample_poly(arr, self.target_sample_rate, sample_rate).astype(np.float32)

        return np.ascontiguousarray(arr, dtype=np.float32)

    def read_live_audio_chunk(
        self,
        mic_cursor: int = 0,
        loop_cursor: int = 0,
    ) -> Tuple[Optional[np.ndarray], int, int]:
        """Non-blocking snapshot of newly recorded audio since the given chunk cursors.

        Returns (mono_16k_float32_or_None, next_mic_cursor, next_loop_cursor).
        Safe to call from a background streaming thread while recording is active
        or immediately after stop_recording() to flush trailing audio.
        """
        mic_list = self._mic_chunks
        loop_list = self._loop_chunks
        mic_info = self._mic_info
        loop_info = self._loop_info
        mode = self.mode

        next_mic_cursor = len(mic_list)
        next_loop_cursor = len(loop_list)

        mic_audio = None
        if mode in ("mic", "both") and mic_info and next_mic_cursor > mic_cursor:
            mic_slice = mic_list[mic_cursor:next_mic_cursor]
            mic_audio = self._convert_pcm_chunks_to_mono_16k(
                mic_slice,
                channels=int(mic_info["maxInputChannels"]),
                sample_rate=int(mic_info["defaultSampleRate"]),
                front_two_only=False,
            )

        desktop_audio = None
        if mode in ("desktop", "both") and loop_info and next_loop_cursor > loop_cursor:
            loop_slice = loop_list[loop_cursor:next_loop_cursor]
            desktop_audio = self._convert_pcm_chunks_to_mono_16k(
                loop_slice,
                channels=int(loop_info["maxInputChannels"]),
                sample_rate=int(loop_info["defaultSampleRate"]),
                front_two_only=True,
            )

        if mode == "mic":
            return mic_audio, next_mic_cursor, next_loop_cursor
        if mode == "desktop":
            return desktop_audio, next_mic_cursor, next_loop_cursor

        # mode == "both": mix available slices cleanly
        if mic_audio is None and desktop_audio is None:
            return None, next_mic_cursor, next_loop_cursor
        if mic_audio is None:
            return desktop_audio, next_mic_cursor, next_loop_cursor
        if desktop_audio is None:
            return mic_audio, next_mic_cursor, next_loop_cursor

        max_len = max(len(mic_audio), len(desktop_audio))
        if len(mic_audio) < max_len:
            mic_audio = np.pad(mic_audio, (0, max_len - len(mic_audio)))
        if len(desktop_audio) < max_len:
            desktop_audio = np.pad(desktop_audio, (0, max_len - len(desktop_audio)))
        mixed = np.clip(0.5 * mic_audio + 0.5 * desktop_audio, -1.0, 1.0).astype(np.float32)
        return mixed, next_mic_cursor, next_loop_cursor

    def stop_recording(self, filename_prefix: Optional[str] = None) -> Dict[str, Any]:
        """Stops recording, processes captured audio, resamples to target_sample_rate,

        and saves the resulting audio files to disk.
        Returns a dictionary with paths, duration, and channel metadata.
        """
        with self._lock:
            if not self.is_recording:
                return {}

            self.is_recording = False
            self._silence_active = False

            # Stop and close streams
            if self._mic_stream:
                try:
                    self._mic_stream.stop_stream()
                    self._mic_stream.close()
                except Exception:
                    pass
                self._mic_stream = None

            if self._loop_stream:
                try:
                    self._loop_stream.stop_stream()
                    self._loop_stream.close()
                except Exception:
                    pass
                self._loop_stream = None

            if self._silence_stream:
                try:
                    self._silence_stream.stop_stream()
                    self._silence_stream.close()
                except Exception:
                    pass
                self._silence_stream = None

            if self._pa:
                try:
                    self._pa.terminate()
                except Exception:
                    pass
                self._pa = None

            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            prefix = filename_prefix or f"rec_{timestamp}"

            mic_audio_16k = None
            desktop_audio_16k = None

            # Process Mic chunks
            if self._mic_chunks and self._mic_info:
                mic_audio_16k = self._convert_pcm_chunks_to_mono_16k(
                    self._mic_chunks,
                    channels=int(self._mic_info["maxInputChannels"]),
                    sample_rate=int(self._mic_info["defaultSampleRate"]),
                    front_two_only=False,
                )

            # Process Desktop loopback chunks
            if self._loop_chunks and self._loop_info:
                desktop_audio_16k = self._convert_pcm_chunks_to_mono_16k(
                    self._loop_chunks,
                    channels=int(self._loop_info["maxInputChannels"]),
                    sample_rate=int(self._loop_info["defaultSampleRate"]),
                    front_two_only=True,
                )

            # Handle outputs based on mode
            if self.mode == "both":
                if mic_audio_16k is None:
                    mic_audio_16k = np.zeros(1600, dtype=np.float32)
                if desktop_audio_16k is None:
                    desktop_audio_16k = np.zeros(1600, dtype=np.float32)

                # Match sample lengths for synchronized dual tracks
                min_len = min(len(mic_audio_16k), len(desktop_audio_16k))
                if min_len > 0:
                    mic_audio_16k = mic_audio_16k[:min_len]
                    desktop_audio_16k = desktop_audio_16k[:min_len]
                duration_sec = float(min_len) / self.target_sample_rate

                mic_path = RECORDINGS_DIR / f"{prefix}_mic.wav"
                desktop_path = RECORDINGS_DIR / f"{prefix}_desktop.wav"
                mixed_path = RECORDINGS_DIR / f"{prefix}_mixed.wav"

                # Save individual tracks
                mic_int16 = np.clip(mic_audio_16k * 32767.0, -32768, 32767).astype(np.int16)
                desktop_int16 = np.clip(desktop_audio_16k * 32767.0, -32768, 32767).astype(np.int16)
                
                # Create mixed playback track (balanced sum)
                mixed_audio = np.clip(0.5 * mic_audio_16k + 0.5 * desktop_audio_16k, -1.0, 1.0)
                mixed_int16 = np.clip(mixed_audio * 32767.0, -32768, 32767).astype(np.int16)

                wavfile_write(str(mic_path), self.target_sample_rate, mic_int16)
                wavfile_write(str(desktop_path), self.target_sample_rate, desktop_int16)
                wavfile_write(str(mixed_path), self.target_sample_rate, mixed_int16)

                return {
                    "mode": "both",
                    "prefix": prefix,
                    "duration": round(duration_sec, 2),
                    "mic_path": str(mic_path.resolve()),
                    "desktop_path": str(desktop_path.resolve()),
                    "mixed_path": str(mixed_path.resolve()),
                    "sample_rate": self.target_sample_rate,
                }

            elif self.mode == "mic":
                if mic_audio_16k is None:
                    mic_audio_16k = np.zeros(1600, dtype=np.float32)
                duration_sec = float(len(mic_audio_16k)) / self.target_sample_rate
                out_path = RECORDINGS_DIR / f"{prefix}_mic.wav"
                mic_int16 = np.clip(mic_audio_16k * 32767.0, -32768, 32767).astype(np.int16)
                wavfile_write(str(out_path), self.target_sample_rate, mic_int16)

                return {
                    "mode": "mic",
                    "prefix": prefix,
                    "duration": round(duration_sec, 2),
                    "audio_path": str(out_path.resolve()),
                    "mixed_path": str(out_path.resolve()),
                    "sample_rate": self.target_sample_rate,
                }

            elif self.mode == "desktop":
                if desktop_audio_16k is None:
                    desktop_audio_16k = np.zeros(1600, dtype=np.float32)
                duration_sec = float(len(desktop_audio_16k)) / self.target_sample_rate
                out_path = RECORDINGS_DIR / f"{prefix}_desktop.wav"
                desktop_int16 = np.clip(desktop_audio_16k * 32767.0, -32768, 32767).astype(np.int16)
                wavfile_write(str(out_path), self.target_sample_rate, desktop_int16)

                return {
                    "mode": "desktop",
                    "prefix": prefix,
                    "duration": round(duration_sec, 2),
                    "audio_path": str(out_path.resolve()),
                    "mixed_path": str(out_path.resolve()),
                    "sample_rate": self.target_sample_rate,
                }

            return {}
