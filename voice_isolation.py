"""Clean recorded speech locally with the Inworld Voice Isolator."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Lock


MODEL_ID = "inworld/voice-isolator"


class VoiceCleaner:
    """Load the offline model on first use and reuse it for subsequent files."""

    def __init__(
        self, *, device: str | None = None, checkpoint: str | Path | None = None
    ) -> None:
        self._device = device
        self._model_source = MODEL_ID
        if checkpoint is not None:
            checkpoint_path = Path(checkpoint).expanduser().absolute()
            if not checkpoint_path.is_file() or checkpoint_path.suffix != ".safetensors":
                raise ValueError("The checkpoint must be a local .safetensors file.")
            self._model_source = str(checkpoint_path)
        self._model = None
        self._model_lock = Lock()

    def clean_file(
        self, input_path: str | Path, output_path: str | Path | None = None
    ) -> Path:
        """Write a new mono 48 kHz float WAV and return its absolute path."""
        source = Path(input_path).expanduser().absolute()
        if not source.is_file():
            raise FileNotFoundError(f"Input audio file does not exist: {source}")

        destination = (
            Path(output_path).expanduser().absolute()
            if output_path is not None
            else source.with_name(f"{source.stem}_cleaned.wav")
        )
        if destination.suffix.lower() != ".wav":
            raise ValueError("The output path must end in .wav.")
        if os.path.lexists(destination):
            raise FileExistsError(f"Output already exists: {destination}")
        if not destination.parent.is_dir():
            raise FileNotFoundError(f"Output directory does not exist: {destination.parent}")

        try:
            from inworld import voice_isolation as backend
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "Install the voice isolation dependencies with "
                "python -m pip install -r requirements-voice-isolation.txt"
            ) from error

        audio, sample_rate = _load_recording(source, backend.load_audio)
        if not audio.numel() or not audio.isfinite().all().item():
            raise ValueError("The recording must contain finite audio samples.")

        with TemporaryDirectory(prefix=".voice-isolation-", dir=destination.parent) as work_dir:
            staged = Path(work_dir) / "cleaned.wav"
            with self._model_lock:
                if self._model is None:
                    self._model = backend.VoiceIsolator(
                        self._model_source, device=self._device, mode="offline"
                    )
                voice = self._model.isolate(audio, sample_rate, output_sample_rate=backend.SR)
            if not voice.isfinite().all().item():
                raise RuntimeError("The model produced non-finite audio samples.")
            backend.save_audio(str(staged), voice, backend.SR, subtype="FLOAT")

            # A second process may have created the destination during inference.
            # On Windows rename refuses an existing target. On POSIX link does.
            try:
                if os.name == "nt":
                    staged.rename(destination)
                else:
                    os.link(staged, destination)
            except FileExistsError as error:
                raise FileExistsError(f"Output already exists: {destination}") from error

        return destination


def _load_recording(source: Path, load_audio):
    from soundfile import LibsndfileError

    try:
        return load_audio(str(source))
    except LibsndfileError as error:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise ValueError(
                f"Could not decode {source}. Install FFmpeg for additional formats."
            ) from error

    # libsndfile does not handle common recording containers such as M4A and WebM.
    with TemporaryDirectory(prefix="voice-isolation-decode-") as work_dir:
        decoded = Path(work_dir) / "decoded.wav"
        result = subprocess.run(
            [
                ffmpeg, "-nostdin", "-loglevel", "error", "-protocol_whitelist", "file",
                "-i", str(source), "-map", "0:a:0", "-c:a", "pcm_f32le", str(decoded),
            ],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if result.returncode:
            raise ValueError(f"Could not decode {source}: {result.stderr.strip()}")
        return load_audio(str(decoded))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m voice_isolation",
        description="Isolate foreground speech in a recording with Inworld Voice Isolator.",
    )
    parser.add_argument("input", type=Path, help="Local audio recording.")
    parser.add_argument(
        "output", type=Path, nargs="?", help="New WAV path (default: INPUT_cleaned.wav)."
    )
    parser.add_argument(
        "--device", help="PyTorch device, such as cpu, cuda, cuda:0 or mps (default: automatic)."
    )
    parser.add_argument("--checkpoint", type=Path, help="Use a local offline .safetensors checkpoint.")
    parser.add_argument("--json", action="store_true", help="Print the output path as JSON.")
    args = parser.parse_args(argv)

    try:
        cleaner = VoiceCleaner(device=args.device, checkpoint=args.checkpoint)
        output = cleaner.clean_file(args.input, args.output)
    except Exception as error:
        print(f"Voice isolation failed: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Voice isolation interrupted.", file=sys.stderr)
        return 130

    print(json.dumps({"output_path": str(output)}) if args.json else output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
