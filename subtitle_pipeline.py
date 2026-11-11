"""Subtitle cue generation, sidecar export, and FFmpeg video rendering."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from typing import Callable, Iterable, Sequence
import wave

from pause_removal import (
    PauseAnalysis,
    PauseCutSettings,
    analyze_pauses,
    coerce_pause_settings,
    remap_cues,
    remap_words,
)
from subtitle_ass_renderer import write_ass
from subtitle_styles import SubtitleStyle, coerce_style


ProgressCallback = Callable[[int], None]
LogCallback = Callable[[str], None]


def transcribe_with_subtitle_timestamps(
    transcriber: Callable[..., dict],
    audio_path: str | Path,
    log: LogCallback | None = None,
    progress: ProgressCallback | None = None,
) -> dict:
    """Transcribe safely for subtitles, preferring exact word timestamps.

    Transformers' Whisper DTW word alignment can fail when chunk outputs have
    different attention widths.  A batch size of one avoids cross-item padding;
    segment timestamps provide a dependable fallback for affected audio.
    """
    common_options = {"chunk_length_s": 30, "batch_size": 1}
    def transcribe(timestamps: bool | str) -> dict:
        if progress is not None:
            return _transcribe_timestamped_chunks(
                transcriber,
                audio_path,
                timestamps,
                common_options,
                log=log,
                progress=progress,
            )
        return transcriber(
            audio_path,
            return_timestamps=timestamps,
            **common_options,
        )
    if not _supports_whisper_word_timestamps(transcriber):
        if log:
            log(
                "Using reliable segment timestamps because the installed "
                "Transformers version has a known Whisper word-alignment bug."
            )
        return _tag_timestamp_quality(
            transcribe(True),
            "segment_estimated",
        )
    try:
        return _tag_timestamp_quality(
            transcribe("word"),
            "word",
        )
    except RuntimeError as error:
        message = str(error).lower()
        alignment_error = (
            "expanded size of the tensor" in message
            or "sizes of tensors must match" in message
            or "out of memory" in message
        )
        if not alignment_error:
            raise
        if log:
            log(
                "Exact Whisper word timing is unavailable for this audio; "
                "continuing with segment timestamps and estimated word timing."
            )
        try:
            return _tag_timestamp_quality(
                transcribe(True),
                "segment_estimated",
            )
        except Exception as fallback_error:
            raise RuntimeError(
                "Whisper timestamp generation failed twice.\n\n"
                f"Word alignment error:\n{error}\n\n"
                f"Segment timestamp fallback error:\n{fallback_error}"
            ) from fallback_error


def _transcribe_timestamped_chunks(
    transcriber: Callable[..., dict],
    audio_path: str | Path,
    return_timestamps: bool | str,
    common_options: dict[str, int],
    *,
    log: LogCallback | None,
    progress: ProgressCallback,
) -> dict:
    """Run Whisper in explicit chunks so the subtitle UI can show progress."""
    audio, sample_rate = _load_subtitle_audio(audio_path)
    chunk_seconds = common_options["chunk_length_s"]
    chunk_samples = max(1, int(sample_rate * chunk_seconds))
    chunk_count = max(1, math.ceil(len(audio) / chunk_samples))
    if log:
        log(f"Processing timestamped audio in {chunk_count} chunks of {chunk_seconds} seconds.")

    combined_chunks: list[dict] = []
    text_parts: list[str] = []
    for index in range(chunk_count):
        start_sample = index * chunk_samples
        chunk_audio = audio[start_sample : start_sample + chunk_samples]
        result = transcriber(
            {"sampling_rate": sample_rate, "raw": chunk_audio},
            return_timestamps=return_timestamps,
            **common_options,
        )
        text = str(result.get("text", "")).strip()
        if text:
            text_parts.append(text)
        offset = start_sample / sample_rate
        for chunk in result.get("chunks") or []:
            shifted = dict(chunk)
            timestamp_key = "timestamp" if "timestamp" in shifted else "timestamps"
            timestamp = shifted.get(timestamp_key)
            if timestamp and len(timestamp) == 2:
                start, end = timestamp
                shifted[timestamp_key] = (
                    None if start is None else float(start) + offset,
                    None if end is None else float(end) + offset,
                )
            combined_chunks.append(shifted)
        completed = index + 1
        progress(int(completed / chunk_count * 100))
        if log:
            log(f"Timestamp chunk {completed}/{chunk_count} complete.")

    return {"text": " ".join(text_parts), "chunks": combined_chunks}


def _load_subtitle_audio(audio_path: str | Path):
    """Load the PCM WAV produced by :func:`extract_audio` for Whisper."""
    import numpy as np

    with wave.open(str(audio_path), "rb") as source:
        sample_rate = source.getframerate()
        channels = source.getnchannels()
        sample_width = source.getsampwidth()
        frames = source.readframes(source.getnframes())
    if sample_width != 2:
        raise RuntimeError("Timestamp transcription requires 16-bit PCM audio.")
    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    return audio, sample_rate


def _tag_timestamp_quality(result: dict, quality: str) -> dict:
    tagged = dict(result)
    tagged["_timestamp_quality"] = quality
    return tagged


def _supports_whisper_word_timestamps(transcriber: Callable[..., dict]) -> bool:
    """Avoid a known Transformers 4.52 Whisper word-alignment shape bug."""
    if not type(transcriber).__module__.startswith("transformers."):
        return True
    try:
        import transformers
        from packaging.version import Version

        return Version(transformers.__version__) >= Version("4.54.1")
    except (ImportError, ValueError):
        return True


@dataclass
class CaptionWord:
    text: str
    start: float
    end: float
    confidence: float | None = None


@dataclass
class CaptionCue:
    text: str
    start: float
    end: float
    words: list[CaptionWord]
    x: int | None = None
    y: int | None = None


@dataclass
class VideoInfo:
    width: int
    height: int
    duration: float
    fps: float


@dataclass
class SubtitleJobOptions:
    video_path: str
    output_dir: str
    preset: str = "Long-form"
    style: SubtitleStyle | dict | None = None
    pause_removal: PauseCutSettings | dict | None = None
    burn_in: bool = True
    export_srt: bool = True
    export_vtt: bool = True

    def __post_init__(self) -> None:
        self.style = coerce_style(self.style, self.preset)
        self.pause_removal = coerce_pause_settings(self.pause_removal)


def _run_hidden_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": subprocess.CREATE_NO_WINDOW}
    return {}


def require_ffmpeg() -> None:
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        raise RuntimeError("FFmpeg and FFprobe must be installed and available on PATH.")


def probe_video(video_path: str | Path) -> VideoInfo:
    require_ffmpeg()
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json", str(video_path),
    ]
    result = subprocess.run(
        command, capture_output=True, text=True, check=True, **_run_hidden_kwargs()
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise RuntimeError("The selected file does not contain a video stream.")
    stream = streams[0]
    rate = str(stream.get("r_frame_rate", "0/1"))
    numerator, denominator = (float(part) for part in rate.split("/", 1))
    fps = numerator / denominator if denominator else 0.0
    return VideoInfo(
        width=int(stream["width"]),
        height=int(stream["height"]),
        duration=float(payload.get("format", {}).get("duration") or 0.0),
        fps=fps,
    )


def extract_audio(video_path: str | Path, output_wav: str | Path) -> None:
    require_ffmpeg()
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-c:a", "pcm_s16le", str(output_wav),
    ]
    subprocess.run(command, check=True, capture_output=True, text=True, **_run_hidden_kwargs())


def words_from_pipeline_output(result: dict) -> list[CaptionWord]:
    words: list[CaptionWord] = []
    for chunk in result.get("chunks") or []:
        timestamp = chunk.get("timestamp") or chunk.get("timestamps")
        if not timestamp or len(timestamp) != 2 or timestamp[0] is None:
            continue
        start = max(0.0, float(timestamp[0]))
        end = float(timestamp[1]) if timestamp[1] is not None else start + 0.25
        text = str(chunk.get("text", "")).strip()
        if not text:
            continue
        confidence = _optional_float(chunk.get("confidence"))
        parts = re.findall(r"\S+", text)
        if len(parts) <= 1:
            words.append(
                CaptionWord(
                    text=text,
                    start=start,
                    end=max(start + 0.02, end),
                    confidence=confidence,
                )
            )
            continue

        # Segment-level fallback: apportion the segment duration by token length.
        # This is less exact than DTW alignment but preserves useful karaoke cues.
        duration = max(0.02 * len(parts), end - start)
        weights = [max(1, len(part.strip(".,;:!?"))) for part in parts]
        weight_total = sum(weights)
        elapsed = 0.0
        for index, (part, weight) in enumerate(zip(parts, weights)):
            word_start = start + duration * elapsed / weight_total
            elapsed += weight
            word_end = end if index == len(parts) - 1 else start + duration * elapsed / weight_total
            words.append(
                CaptionWord(
                    text=part,
                    start=word_start,
                    end=max(word_start + 0.02, word_end),
                    confidence=confidence,
                )
            )
    return words


def _optional_float(value) -> float | None:
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _join_words(words: Iterable[CaptionWord]) -> str:
    text = " ".join(word.text.strip() for word in words if word.text.strip())
    text = re.sub(r"\s+([,.;:!?%\)\]])", r"\1", text)
    text = re.sub(r"([\(\[])\s+", r"\1", text)
    text = re.sub(r"\s+(['’](?:s|t|re|ve|ll|d|m)\b)", r"\1", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def build_cues(words: Sequence[CaptionWord], preset: str) -> list[CaptionCue]:
    if not words:
        return []
    short_form = preset.lower().startswith("short")
    max_words = 4 if short_form else 9
    max_chars = 24 if short_form else 48
    max_duration = 2.2 if short_form else 5.5
    pause_break = 0.42 if short_form else 0.75
    min_duration = 0.55 if short_form else 0.85

    groups: list[list[CaptionWord]] = []
    current: list[CaptionWord] = []
    for word in words:
        if current:
            proposed = current + [word]
            pause = max(0.0, word.start - current[-1].end)
            duration = word.end - current[0].start
            sentence_break = bool(re.search(r"[.!?]$", current[-1].text.strip()))
            too_large = (
                len(proposed) > max_words
                or len(_join_words(proposed)) > max_chars
                or duration > max_duration
                or pause > pause_break
                or sentence_break
            )
            if too_large:
                groups.append(current)
                current = []
        current.append(word)
    if current:
        groups.append(current)

    cues: list[CaptionCue] = []
    for index, group in enumerate(groups):
        start = group[0].start
        natural_end = group[-1].end + (0.10 if short_form else 0.18)
        next_start = groups[index + 1][0].start if index + 1 < len(groups) else math.inf
        end = min(max(natural_end, start + min_duration), next_start - 0.02)
        end = max(group[-1].end, end)
        cues.append(CaptionCue(_join_words(group), start, end, list(group)))
    return cues


def place_short_cues_around_speaker(
    video_path: str | Path,
    cues: Sequence[CaptionCue],
    info: VideoInfo,
    log: LogCallback | None = None,
    style: SubtitleStyle | None = None,
) -> None:
    """Use OpenCV face detection when available, with deterministic safe fallbacks."""
    try:
        import cv2
    except ImportError:
        if log:
            log("OpenCV is unavailable; using alternating short-form safe zones.")
        _apply_fallback_positions(cues, info, style)
        return

    detector_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(detector_path))
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened() or detector.empty():
        _apply_fallback_positions(cues, info, style)
        return

    previous_face: tuple[int, int, int, int] | None = None
    try:
        for index, cue in enumerate(cues):
            midpoint_ms = ((cue.start + cue.end) / 2.0) * 1000.0
            capture.set(cv2.CAP_PROP_POS_MSEC, midpoint_ms)
            ok, frame = capture.read()
            face = None
            if ok:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                detected = detector.detectMultiScale(
                    gray, scaleFactor=1.12, minNeighbors=5,
                    minSize=(max(40, info.width // 16), max(40, info.height // 16)),
                )
                if len(detected):
                    face = tuple(int(value) for value in max(detected, key=lambda box: box[2] * box[3]))
                    previous_face = face
            _place_one_cue(cue, face or previous_face, info, index, style)
    finally:
        capture.release()


def _apply_fallback_positions(
    cues: Sequence[CaptionCue], info: VideoInfo, style: SubtitleStyle | None = None
) -> None:
    for index, cue in enumerate(cues):
        _place_one_cue(cue, None, info, index, style)


def _place_one_cue(
    cue: CaptionCue,
    face: tuple[int, int, int, int] | None,
    info: VideoInfo,
    index: int,
    style: SubtitleStyle | None = None,
) -> None:
    font_percent = style.font_size_percent if style else 6.0
    font_size = max(
        18,
        min(int(info.height * font_percent / 100), int(info.width * 0.12)),
    )
    text_width = min(int(info.width * 0.90), max(font_size * 2, int(len(cue.text) * font_size * 0.54)))
    text_height = int(font_size * 1.35)
    margin = max(30, int(info.width * 0.04))
    bottom_limit = int(info.height * 0.82)
    if face is None:
        fallback = [(0.25, 0.42), (0.75, 0.48), (0.50, 0.72)]
        x_ratio, y_ratio = fallback[index % len(fallback)]
        raw_x, raw_y = int(info.width * x_ratio), int(info.height * y_ratio)
        cue.x = max(margin + text_width // 2, min(info.width - margin - text_width // 2, raw_x))
        cue.y = max(margin + text_height // 2, min(bottom_limit - text_height // 2, raw_y))
        return

    fx, fy, fw, fh = face
    text_width = min(int(info.width * 0.62), text_width)
    gap = max(24, int(info.width * 0.025))
    face_center_y = fy + fh // 2

    candidates = [
        (fx - gap - text_width // 2, face_center_y, fx - margin, 1 if index % 2 == 0 else 0),
        (fx + fw + gap + text_width // 2, face_center_y, info.width - (fx + fw) - margin, 1 if index % 2 else 0),
        (fx + fw // 2, fy - gap - text_height // 2, fy - margin, 0),
        (fx + fw // 2, fy + fh + gap + text_height // 2, bottom_limit - (fy + fh), 0),
    ]
    viable = [candidate for candidate in candidates if candidate[2] >= (text_width if candidate in candidates[:2] else text_height)]
    chosen = max(viable or candidates, key=lambda item: item[2] + item[3] * info.width * 0.08)
    cue.x = max(margin + text_width // 2, min(info.width - margin - text_width // 2, chosen[0]))
    cue.y = max(margin + text_height // 2, min(bottom_limit - text_height // 2, chosen[1]))


def _srt_timestamp(seconds: float) -> str:
    milliseconds = max(0, round(seconds * 1000))
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _vtt_timestamp(seconds: float) -> str:
    return _srt_timestamp(seconds).replace(",", ".")


def write_srt(cues: Sequence[CaptionCue], path: str | Path) -> None:
    blocks = []
    for index, cue in enumerate(cues, start=1):
        blocks.append(
            f"{index}\n{_srt_timestamp(cue.start)} --> {_srt_timestamp(cue.end)}\n{cue.text}"
        )
    Path(path).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_vtt(cues: Sequence[CaptionCue], path: str | Path) -> None:
    blocks = ["WEBVTT"]
    for cue in cues:
        blocks.append(f"{_vtt_timestamp(cue.start)} --> {_vtt_timestamp(cue.end)}\n{cue.text}")
    Path(path).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def write_transcript_json(
    words: Sequence[CaptionWord], cues: Sequence[CaptionCue], path: str | Path,
    source: str, model: str = "openai/whisper-large-v3",
    layout_mode: str = "Long-form",
    style: SubtitleStyle | None = None,
    pause_analysis: PauseAnalysis | None = None,
    pause_settings: PauseCutSettings | None = None,
) -> None:
    payload = {
        "schema_version": 1,
        "source": str(source),
        "model": model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "layout_mode": layout_mode,
        "subtitle_style": style.to_dict() if style else None,
        "pause_removal": {
            "settings": pause_settings.to_dict() if pause_settings else None,
            "analysis": pause_analysis.to_dict() if pause_analysis else None,
        },
        "words": [asdict(word) for word in words],
        "cues": [asdict(cue) for cue in cues],
    }
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def unique_output_base(output_dir: str | Path, source_stem: str) -> Path:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base = output_dir / f"{source_stem}_subtitled"
    if not _subtitle_outputs_exist(base):
        return base
    counter = 2
    while True:
        candidate = output_dir / f"{source_stem}_subtitled_{counter}"
        if not _subtitle_outputs_exist(candidate):
            return candidate
        counter += 1


def _with_extension(base: Path, extension: str) -> Path:
    return Path(f"{base}{extension}")


def _caption_sidecar_path(base: Path, extension: str) -> Path:
    """Avoid a video-matching name, which media players auto-load as subtitles."""
    return Path(f"{base}_captions{extension}")


def _subtitle_outputs_exist(base: Path) -> bool:
    # Check the former sidecar names too, so an older export is not overwritten.
    return any(
        path.exists()
        for path in (
            _with_extension(base, ".mp4"),
            _with_extension(base, ".json"),
            _with_extension(base, ".srt"),
            _with_extension(base, ".vtt"),
            _caption_sidecar_path(base, ".srt"),
            _caption_sidecar_path(base, ".vtt"),
        )
    )


def burn_subtitles(
    video_path: str | Path, ass_path: str | Path, output_path: str | Path,
    duration: float, progress: ProgressCallback | None = None, log: LogCallback | None = None,
) -> None:
    render_video(
        video_path,
        output_path,
        duration,
        ass_path=ass_path,
        progress=progress,
        log=log,
    )


def render_video(
    video_path: str | Path,
    output_path: str | Path,
    duration: float,
    ass_path: str | Path | None = None,
    keep_intervals: Sequence[tuple[float, float]] | None = None,
    progress: ProgressCallback | None = None,
    log: LogCallback | None = None,
) -> None:
    """Render subtitles and/or timeline cuts in a single encoding pass."""
    require_ffmpeg()
    output_path = Path(output_path).resolve()
    input_path = Path(video_path).resolve()
    resolved_ass = Path(ass_path).resolve() if ass_path else None
    working_directory = resolved_ass.parent if resolved_ass else output_path.parent
    command_base = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y", "-i", str(input_path)
    ]
    filter_script: Path | None = None

    normalized_keep = [
        (max(0.0, float(start)), max(0.0, float(end)))
        for start, end in (keep_intervals or [])
        if float(end) - float(start) >= 0.025
    ]
    if normalized_keep:
        filter_script = working_directory / f".{output_path.stem}_filters.txt"
        graph, video_label, audio_label = _timeline_filter_graph(
            normalized_keep, resolved_ass.name if resolved_ass else None
        )
        filter_script.write_text(graph, encoding="utf-8")
        command_base.extend(
            [
                "-filter_complex_script",
                filter_script.name,
                "-map",
                f"[{video_label}]",
                "-map",
                f"[{audio_label}]",
            ]
        )
    elif resolved_ass:
        command_base.extend(
            [
                "-vf",
                f"ass={resolved_ass.name}",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
            ]
        )
    else:
        raise ValueError("Rendering requires subtitles or at least one keep interval.")

    command_base.extend(
        [
            "-map_metadata",
            "0",
            "-map_chapters",
            "0",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-progress",
            "pipe:1",
            "-nostats",
        ]
    )
    encoders = [
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "20", "-pix_fmt", "yuv420p"],
        ["-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p"],
    ]
    last_error = ""
    for attempt, encoder in enumerate(encoders):
        if attempt and log:
            log("NVENC render failed; retrying with the software H.264 encoder.")
        if progress:
            progress(0)
        output_lines: deque[str] = deque(maxlen=200)
        with subprocess.Popen(
            command_base + encoder + [str(output_path)],
            cwd=str(working_directory),
            stdout=subprocess.PIPE,
            # FFmpeg writes diagnostics to stderr and machine-readable progress
            # to stdout. Reading only stdout can deadlock once the stderr pipe
            # fills, leaving the UI stuck at the pre-render 58% marker.
            stderr=subprocess.STDOUT,
            text=True,
            **_run_hidden_kwargs(),
        ) as process:
            assert process.stdout is not None
            for line in process.stdout:
                output_lines.append(line.rstrip())
                if line.startswith("out_time_ms=") and progress and duration > 0:
                    raw_timestamp = line.split("=", 1)[1].strip()
                    try:
                        microseconds = int(raw_timestamp)
                    except ValueError:
                        # FFmpeg can emit out_time_ms=N/A while initializing.
                        continue
                    progress(min(100, int((microseconds / 1_000_000) / duration * 100)))
            return_code = process.wait()
        if return_code == 0:
            if progress:
                progress(100)
            if filter_script:
                filter_script.unlink(missing_ok=True)
            return
        last_error = "\n".join(output_lines).strip()
    if filter_script:
        filter_script.unlink(missing_ok=True)
    raise RuntimeError(f"FFmpeg could not render the edited video.\n{last_error[-2000:]}")


def _timeline_filter_graph(
    keep_intervals: Sequence[tuple[float, float]],
    ass_filename: str | None,
) -> tuple[str, str, str]:
    filters: list[str] = []
    stream_inputs: list[str] = []
    for index, (start, end) in enumerate(keep_intervals):
        filters.append(
            f"[0:v:0]trim=start={start:.6f}:end={end:.6f},"
            f"setpts=PTS-STARTPTS[v{index}]"
        )
        filters.append(
            f"[0:a:0]atrim=start={start:.6f}:end={end:.6f},"
            f"asetpts=PTS-STARTPTS[a{index}]"
        )
        stream_inputs.extend((f"[v{index}]", f"[a{index}]"))

    if len(keep_intervals) == 1:
        video_label, audio_label = "v0", "a0"
    else:
        video_label, audio_label = "vcat", "acat"
        filters.append(
            "".join(stream_inputs)
            + f"concat=n={len(keep_intervals)}:v=1:a=1"
            + f"[{video_label}][{audio_label}]"
        )
    if ass_filename:
        output_label = "vout"
        filters.append(f"[{video_label}]ass={ass_filename}[{output_label}]")
        video_label = output_label
    return ";\n".join(filters), video_label, audio_label


def create_subtitle_outputs(
    options: SubtitleJobOptions,
    transcribe: Callable[[str], dict],
    progress: ProgressCallback | None = None,
    log: LogCallback | None = None,
) -> list[Path]:
    video_path = Path(options.video_path).resolve()
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    output_dir = Path(options.output_dir or video_path.parent).resolve()
    base = unique_output_base(output_dir, video_path.stem)
    outputs: list[Path] = []

    if progress:
        progress(2)
    info = probe_video(video_path)
    if log:
        log(f"Video: {info.width}x{info.height}, {info.duration:.1f}s, {info.fps:.2f} fps")

    with tempfile.TemporaryDirectory(prefix="ifw_subtitles_") as temp_dir:
        temp_path = Path(temp_dir)
        audio_path = temp_path / "audio.wav"
        ass_path = temp_path / "captions.ass"
        if log:
            log("Extracting audio for timestamped transcription...")
        extract_audio(video_path, audio_path)
        if progress:
            progress(8)

        result = transcribe(str(audio_path))
        timestamp_quality = str(result.get("_timestamp_quality", "word"))
        words = words_from_pipeline_output(result)
        if not words:
            raise RuntimeError("No timestamped speech was found in the selected video.")
        cues = build_cues(words, options.preset)
        if options.preset.lower().startswith("short") and options.style.position == "auto":
            if log:
                log("Finding the speaker and placing short-form captions in nearby safe zones...")
            place_short_cues_around_speaker(video_path, cues, info, log, options.style)

        pause_analysis: PauseAnalysis | None = None
        if options.pause_removal.enabled:
            if log:
                log("Analyzing transcript gaps and waveform energy for removable pauses...")
            pause_analysis = analyze_pauses(
                audio_path,
                words,
                info.duration,
                options.pause_removal,
                timestamp_quality=timestamp_quality,
            )
            if log:
                timing_label = (
                    "estimated segment timing"
                    if pause_analysis.timestamp_quality == "segment_estimated"
                    else "exact word timing"
                )
                log(
                    f"Waveform found {pause_analysis.detected_quiet_seconds:.1f}s "
                    f"across {len(pause_analysis.candidate_quiet_intervals)} pauses "
                    f"using a {pause_analysis.energy_threshold_db:.1f} dB threshold "
                    f"with {timing_label}."
                )
            if pause_analysis.removed_seconds > 0.025:
                words = remap_words(words, pause_analysis.removal_intervals)
                cues = remap_cues(cues, pause_analysis.removal_intervals)
                if log:
                    log(
                        f"Pause edit will remove {pause_analysis.removed_seconds:.1f}s "
                        f"across {len(pause_analysis.removal_intervals)} quiet sections."
                    )
            elif log:
                log("No waveform-confirmed pauses matched the selected minimum length.")
        if progress:
            progress(58)
        write_ass(cues, ass_path, info, options.preset, options.style)

        transcript_path = _with_extension(base, ".json")
        write_transcript_json(
            words,
            cues,
            transcript_path,
            str(video_path),
            layout_mode=options.preset,
            style=options.style,
            pause_analysis=pause_analysis,
            pause_settings=options.pause_removal,
        )
        outputs.append(transcript_path)
        if options.export_srt:
            srt_path = _caption_sidecar_path(base, ".srt")
            write_srt(cues, srt_path)
            outputs.append(srt_path)
        if options.export_vtt:
            vtt_path = _caption_sidecar_path(base, ".vtt")
            write_vtt(cues, vtt_path)
            outputs.append(vtt_path)
        has_timeline_cuts = bool(
            pause_analysis and pause_analysis.removed_seconds > 0.025
        )
        if options.burn_in or has_timeline_cuts:
            video_output = _with_extension(base, ".mp4")
            if log:
                if has_timeline_cuts and options.burn_in:
                    log("Rendering pause cuts and burned-in captions in one pass...")
                elif has_timeline_cuts:
                    log("Rendering pause cuts...")
                else:
                    log("Rendering burned-in captions...")
            output_duration = (
                pause_analysis.output_duration if has_timeline_cuts else info.duration
            )
            render_video(
                video_path,
                video_output,
                output_duration,
                ass_path=ass_path if options.burn_in else None,
                keep_intervals=(
                    pause_analysis.keep_intervals if has_timeline_cuts else None
                ),
                progress=(
                    (lambda value: progress(60 + int(value * 0.4)))
                    if progress
                    else None
                ),
                log=log,
            )
            outputs.insert(0, video_output)
    if progress:
        progress(100)
    return outputs
