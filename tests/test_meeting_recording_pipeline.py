import unittest
import numpy as np
import tempfile
import json
from pathlib import Path

from audio_recorder import AudioRecorder
from recording_history import RecordingHistoryManager
from conversation_pipeline import (
    extract_voice_features,
    cluster_remote_speakers,
    format_conversation,
    process_conversation_transcription,
)

class TestMeetingRecordingPipeline(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.history_file = Path(self.temp_dir.name) / "test_history.json"
        self.history_mgr = RecordingHistoryManager(history_file=self.history_file)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_audio_recorder_device_discovery(self):
        devices = AudioRecorder.get_devices()
        self.assertIn("mics", devices)
        self.assertIn("speakers", devices)
        self.assertIn("default_mic", devices)
        self.assertIn("default_speaker", devices)
        self.assertIn("default_loopback", devices)

    def test_history_crud_and_speaker_rename(self):
        # 1. Add entry
        entry = self.history_mgr.add_entry(
            entry_id="rec_test_01",
            mode="both",
            duration=35.5,
            audio_path="/path/test_mixed.wav",
            mic_path="/path/test_mic.wav",
            desktop_path="/path/test_desktop.wav",
            model="openai/whisper-large-v3",
            status="recording",
        )
        self.assertEqual(entry["id"], "rec_test_01")
        self.assertEqual(entry["mode"], "both")

        # 2. Update status and set segments
        sample_segments = [
            {"speaker": "Mediator (You)", "start": 1.0, "end": 4.0, "text": "Welcome to mediation."},
            {"speaker": "Remote Speaker 1", "start": 4.5, "end": 8.0, "text": "Thank you, I'm ready."},
            {"speaker": "Remote Speaker 2", "start": 8.5, "end": 12.0, "text": "Thanks, let's begin."},
        ]
        full_text = (
            "[00:01] [Mediator (You)]: Welcome to mediation.\n"
            "[00:04] [Remote Speaker 1]: Thank you, I'm ready.\n"
            "[00:08] [Remote Speaker 2]: Thanks, let's begin."
        )
        self.history_mgr.set_transcript_result(
            entry_id="rec_test_01",
            segments=sample_segments,
            full_text=full_text,
            model_used="openai/whisper-large-v3",
        )

        updated = self.history_mgr.get("rec_test_01")
        self.assertEqual(updated["status"], "completed")
        self.assertEqual(len(updated["segments"]), 3)

        # 3. Rename Speaker 1 to "Alice (Tenant)"
        self.history_mgr.rename_speaker("rec_test_01", "Remote Speaker 1", "Alice (Tenant)")
        renamed = self.history_mgr.get("rec_test_01")
        self.assertEqual(renamed["segments"][1]["speaker"], "Alice (Tenant)")
        self.assertIn("[Alice (Tenant)]: Thank you, I'm ready.", renamed["full_text"])

        # 4. Export to TXT and SRT
        txt_path = self.history_mgr.export_transcript("rec_test_01", format_type="txt", output_dir=Path(self.temp_dir.name))
        self.assertTrue(txt_path.exists())
        self.assertIn("Alice (Tenant)", txt_path.read_text(encoding="utf-8"))

        srt_path = self.history_mgr.export_transcript("rec_test_01", format_type="srt", output_dir=Path(self.temp_dir.name))
        self.assertTrue(srt_path.exists())
        self.assertIn("00:00:01,000 --> 00:00:04,000", srt_path.read_text(encoding="utf-8"))

    def test_voice_features_and_clustering(self):
        sr = 16000
        # Generate two synthetic signals with distinct frequencies to represent two speakers
        t = np.linspace(0, 1.0, sr, endpoint=False)
        speaker_a_audio = (np.sin(2 * np.pi * 180 * t) * 0.5).astype(np.float32)  # 180 Hz voice
        speaker_b_audio = (np.sin(2 * np.pi * 350 * t) * 0.5).astype(np.float32)  # 350 Hz voice

        feat_a = extract_voice_features(speaker_a_audio, sr)
        feat_b = extract_voice_features(speaker_b_audio, sr)

        self.assertEqual(len(feat_a), 51)
        self.assertEqual(len(feat_b), 51)
        self.assertFalse(np.array_equal(feat_a, feat_b))

    def test_conversation_pipeline_chronological_merge(self):
        # Mock transcription function
        def mock_transcribe(audio_path: str):
            if "mic" in audio_path:
                return [
                    {"start": 0.5, "end": 2.5, "text": "Welcome to the meeting."},
                    {"start": 6.0, "end": 8.0, "text": "Let's review clause A."},
                ]
            else:
                return [
                    {"start": 3.0, "end": 5.5, "text": "Party A here, sounds good."},
                    {"start": 8.5, "end": 11.0, "text": "Party B here, we agree."},
                ]

        result = process_conversation_transcription(
            transcribe_fn=mock_transcribe,
            mic_audio_path="test_mic.wav",
            desktop_audio_path="test_desktop.wav",
            remote_speaker_count=1,
        )

        segments = result["segments"]
        self.assertEqual(len(segments), 4)
        # Verify chronological order
        starts = [s["start"] for s in segments]
        self.assertEqual(starts, sorted(starts))

        # Check speaker assignments
        self.assertEqual(segments[0]["speaker"], "Mediator (You)")
        self.assertEqual(segments[1]["speaker"], "Remote Speaker")
        self.assertEqual(segments[2]["speaker"], "Mediator (You)")
        self.assertEqual(segments[3]["speaker"], "Remote Speaker")

        # Check formatted full_text
        self.assertIn("[00:00] [Mediator (You)]: Welcome to the meeting.", result["full_text"])
        self.assertIn("[00:03] [Remote Speaker]: Party A here, sounds good.", result["full_text"])

if __name__ == "__main__":
    unittest.main()
