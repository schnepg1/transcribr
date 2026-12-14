import types
import unittest
import numpy as np

from parakeet_pipeline import (
    ParakeetTDTPipeline,
    is_parakeet_tdt_model,
    load_audio_for_parakeet,
    tokens_to_words,
    words_to_segments,
)


class _FakeTokenizer:
    pad_token_id = 2

    def __init__(self, id_to_token: dict[int, str]):
        self._id_to_token = id_to_token

    def convert_ids_to_tokens(self, ids):
        return [self._id_to_token[int(i)] for i in ids]


class _FakeProcessor:
    blank_token_id = 8192

    def __init__(self):
        self.feature_extractor = types.SimpleNamespace(sampling_rate=16000)
        self.tokenizer = _FakeTokenizer(
            {
                10: "\u2581Hello",
                11: ",",
                12: "\u2581wor",
                13: "ld",
                14: "!",
            }
        )
        self.seen_lengths: list[int] = []

    def __call__(self, audio, sampling_rate=16000):
        assert sampling_rate == 16000
        self.seen_lengths.append(len(audio))
        return {"input_features": np.asarray(audio, dtype=np.float32)}

    def decode(self, sequences, durations=None, skip_special_tokens=True):
        del sequences, skip_special_tokens
        text = "Hello, world!"
        if durations is None:
            return text
        tokens = [
            {"token": "Hello", "start": 0.1, "end": 0.4},
            {"token": ",", "start": 0.4, "end": 0.4},
            {"token": "wor", "start": 0.5, "end": 0.7},
            {"token": "ld", "start": 0.7, "end": 0.9},
            {"token": "!", "start": 0.9, "end": 0.9},
        ]
        return text, [tokens]


class _FakeModel:
    dtype = None

    def generate(self, **inputs):
        del inputs
        return types.SimpleNamespace(
            sequences=[[10, 11, 12, 13, 14, 2]],
            durations=[[1, 0, 1, 1, 0, 0]],
        )


class TestParakeetPipeline(unittest.TestCase):
    def test_is_parakeet_tdt_model(self):
        self.assertTrue(is_parakeet_tdt_model("nvidia/parakeet-tdt-0.6b-v3"))
        self.assertTrue(is_parakeet_tdt_model("NVIDIA/Parakeet-TDT-0.6B-v2"))
        self.assertFalse(is_parakeet_tdt_model("openai/whisper-large-v3"))
        self.assertFalse(is_parakeet_tdt_model("nvidia/parakeet-ctc-1.1b"))
        self.assertFalse(is_parakeet_tdt_model(None))

    def test_tokens_to_words_merges_subwords_and_punctuation(self):
        token_ts = [
            {"token": "m", "start": 0.24, "end": 0.48},
            {"token": "ister", "start": 0.48, "end": 0.64},
            {"token": "Qu", "start": 0.64, "end": 0.88},
            {"token": "il", "start": 0.88, "end": 1.12},
            {"token": "ter", "start": 1.12, "end": 1.36},
            {"token": ",", "start": 1.36, "end": 1.36},
            {"token": "yes", "start": 1.60, "end": 1.90},
            {"token": ".", "start": 1.90, "end": 1.90},
        ]
        raw_tokens = ["\u2581m", "ister", "\u2581Qu", "il", "ter", ",", "\u2581yes", "."]

        words = tokens_to_words(token_ts, raw_tokens=raw_tokens, time_offset=10.0)
        self.assertEqual(
            words,
            [
                {"text": "mister", "timestamp": (10.24, 10.64)},
                {"text": "Quilter,", "timestamp": (10.64, 11.36)},
                {"text": "yes.", "timestamp": (11.60, 11.90)},
            ],
        )

    def test_words_to_segments_splits_on_punctuation_and_pauses(self):
        words = [
            {"text": "Hello", "timestamp": (0.1, 0.4)},
            {"text": "world.", "timestamp": (0.4, 0.9)},
            {"text": "Next", "timestamp": (1.0, 1.3)},
            {"text": "part", "timestamp": (1.3, 1.6)},
            {"text": "later", "timestamp": (3.0, 3.4)},
        ]
        segments = words_to_segments(words, pause_threshold_s=0.8)
        self.assertEqual(
            segments,
            [
                {"text": "Hello world.", "timestamp": (0.1, 0.9)},
                {"text": "Next part", "timestamp": (1.0, 1.6)},
                {"text": "later", "timestamp": (3.0, 3.4)},
            ],
        )

    def test_load_audio_resamples_and_downmixes(self):
        stereo = np.ones((22050, 2), dtype=np.float32) * 0.5
        mono_16k = load_audio_for_parakeet({"sampling_rate": 22050, "raw": stereo}, target_sr=16000)
        self.assertEqual(mono_16k.ndim, 1)
        self.assertEqual(len(mono_16k), 16000)

    def test_pipeline_word_and_segment_timestamps_with_chunking(self):
        processor = _FakeProcessor()
        pipe = ParakeetTDTPipeline(model=_FakeModel(), processor=processor, device="cpu")
        audio = np.zeros(16000 * 3, dtype=np.float32)  # 3 seconds

        word_res = pipe({"sampling_rate": 16000, "raw": audio}, return_timestamps="word", chunk_length_s=2)
        self.assertEqual(word_res["text"], "Hello, world! Hello, world!")
        self.assertEqual(len(word_res["chunks"]), 4)
        self.assertEqual(word_res["chunks"][0], {"text": "Hello,", "timestamp": (0.1, 0.4)})
        self.assertEqual(word_res["chunks"][1], {"text": "world!", "timestamp": (0.5, 0.9)})
        # Second chunk starts at 2.0s offset
        self.assertAlmostEqual(word_res["chunks"][2]["timestamp"][0], 2.1, places=5)
        self.assertAlmostEqual(word_res["chunks"][3]["timestamp"][1], 2.9, places=5)

        seg_res = pipe({"sampling_rate": 16000, "raw": audio}, return_timestamps=True, chunk_length_s=2)
        self.assertEqual(len(seg_res["chunks"]), 2)
        self.assertEqual(seg_res["chunks"][0]["text"], "Hello, world!")
        self.assertEqual(seg_res["chunks"][1]["text"], "Hello, world!")

        plain_res = pipe({"sampling_rate": 16000, "raw": audio}, return_timestamps=False, chunk_length_s=5)
        self.assertEqual(plain_res, {"text": "Hello, world!"})


if __name__ == "__main__":
    unittest.main()
