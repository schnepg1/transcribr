from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from voice_isolation import VoiceCleaner


class VoiceCleanerTests(unittest.TestCase):
    def test_rejects_input_as_output(self):
        with TemporaryDirectory() as directory:
            recording = Path(directory) / "recording.wav"
            recording.write_bytes(b"original recording")

            with self.assertRaisesRegex(FileExistsError, "Output already exists"):
                VoiceCleaner().clean_file(recording, recording)

            self.assertEqual(recording.read_bytes(), b"original recording")

    def test_preserves_output_created_during_inference(self):
        with TemporaryDirectory() as directory:
            recording = Path(directory) / "recording.wav"
            recording.touch()
            output = recording.with_name("recording_cleaned.wav")
            backend = Mock(SR=48000)

            def save_audio(path, audio, sample_rate, subtype):
                Path(path).write_bytes(b"cleaned recording")
                output.write_bytes(b"output from another process")

            backend.save_audio.side_effect = save_audio
            inworld = SimpleNamespace(voice_isolation=backend)
            with (
                patch.dict(sys.modules, {"inworld": inworld}),
                patch("voice_isolation._load_recording", return_value=(Mock(), 48000)),
                self.assertRaisesRegex(FileExistsError, "Output already exists"),
            ):
                VoiceCleaner().clean_file(recording)

            self.assertEqual(output.read_bytes(), b"output from another process")
            self.assertEqual(set(Path(directory).iterdir()), {recording, output})
