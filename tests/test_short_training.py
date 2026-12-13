"""Speech boundaries and speaker isolation for the short-word transfer experiment."""

import importlib.util
import unittest

import numpy as np

from pitch_accent.acoustics import RATE
from pitch_accent.evaluate_short import compare_heads
from pitch_accent.local_model import predict
from pitch_accent.short_features import check_split, pause_spans, variation


class ShortFeaturesTests(unittest.TestCase):
    def test_whole_runs_share_pause_midpoints(self):
        """Retain natural edges and avoid slicing a single closure out of its word."""
        mora = [
            dict(kana="きょ", start=0.20, end=0.32),
            dict(kana="ー", start=0.32, end=0.45),
            dict(kana="き", start=0.75, end=0.91),
            dict(kana="っ", start=0.91, end=1.0),
            dict(kana="て", start=1.02, end=1.15),
        ]
        self.assertEqual(
            list(pause_spans(mora)),
            [(0, "きょー", 0, 0.60, 0.45), (2, "きって", 0.60, None, 1.15)],
        )
        # A long pause before て would leave an incomplete word and a lone mora.
        mora[-1].update(start=1.25, end=1.38)
        self.assertEqual(list(pause_spans(mora)), [(0, "きょー", 0, 0.60, 0.45)])

    def test_pause_threshold_at_different_word_offsets(self):
        """Identical 100 ms gaps split the same way on the 16 kHz sample clock."""
        for end in (0.5, 1.25):
            for gap, runs in [(0.1, 2), (0.095, 1)]:
                mora = [
                    dict(kana="あ", start=end - 0.3, end=end - 0.15),
                    dict(kana="め", start=end - 0.15, end=end),
                    dict(kana="ゆ", start=end + gap, end=end + gap + 0.1),
                    dict(kana="き", start=end + gap + 0.1, end=end + gap + 0.2),
                ]
                self.assertEqual(len(list(pause_spans(mora))), runs)

    def test_padding_preserves_weak_edges_and_varies_by_recording(self):
        """Only the silence inserted by short_words may be replaced."""
        samples = np.full(RATE // 4, 0.0001, np.float32)
        samples[800:-800] = 0.1
        padded = np.pad(samples, RATE // 5)
        first = variation(padded, "one", "margins", 42)
        second = variation(padded, "two", "margins", 42)
        for clip in [first, second]:
            np.testing.assert_array_equal(np.trim_zeros(clip), samples)
        self.assertFalse(np.array_equal(first, second))
        with self.assertRaises(ValueError):
            variation(padded[800:], "one", "channel", 42)

    def test_channel_is_reproducible_independent_of_processing_order(self):
        samples = np.sin(np.arange(RATE // 3) * 0.04).astype("f") * 0.1
        padded = np.pad(samples, RATE // 5)
        first = variation(padded, "one", "channel", 42)
        other = variation(padded, "one", "channel", 43)
        self.assertFalse(np.array_equal(first, other))
        np.testing.assert_array_equal(first, variation(padded, "one", "channel", 42))

    def test_relabelled_held_out_speakers_cannot_supply_training_crops(self):
        for speaker in ("jvs009", "jvs011"):
            with self.assertRaises(ValueError):
                check_split(dict(speaker=speaker, id="word", split="train"), "train")
        with self.assertRaises(ValueError):
            check_split(dict(speaker="JSUT", id="word", split="train"), "dev")
        for speaker in ("jvs001", "JSUT"):
            check_split(dict(speaker=speaker, id="word", split="train"), "train")


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
class ShortHeadTests(unittest.TestCase):
    def test_batched_scores_match_the_single_recording_decoder(self):
        """Changing a batch neighbour must not alter a short clip's edge frames."""
        import torch
        from pitch_accent.train_short import ShortHead

        rng = np.random.default_rng(13)
        lengths = [9, 22]
        clips = [rng.normal(size=(n, 3)).astype("f") for n in lengths]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.from_numpy(clip) for clip in clips], batch_first=True
        ).transpose(1, 2)
        for factors in [[1], [2, 4]]:
            shapes = [(3 * 5, 4)] + [(4 * 3, 4)] * (2 * len(factors)) + [(4, 6)]
            layers = [
                (
                    rng.normal(scale=0.15, size=(a, b)).astype("f"),
                    rng.uniform(0.1, 0.3, size=b).astype("f"),
                )
                for a, b in shapes
            ]
            with torch.no_grad():
                outputs = ShortHead(layers, factors)(x, torch.tensor(lengths))
            for clip, output in zip(clips, outputs, strict=True):
                expected = predict(clip, layers, stride=1, dilations=factors)
                np.testing.assert_allclose(
                    output[:, : len(clip)].T, expected, atol=1e-6
                )


class ShortDecoderTests(unittest.TestCase):
    def test_acoustic_alternative_requires_a_matching_lexical_candidate(self):
        """Only the unrestricted diagnostic may return kana outside the beam."""
        tokens = ["", "あ", "め", "ね", "こ"]
        language = np.zeros((5, 5, 5))
        rain = np.eye(5)[[1, 0, 2]] * 15
        cat = np.eye(5)[[3, 0, 4]] * 15
        for beam, expected in [
            ([("雨", 0)], "あめ"),
            ([("雨", 0), ("猫", -1)], "ねこ"),
            ([], "あめ"),
        ]:
            result = compare_heads(
                "あめ", "あめ", 0.45, beam, (rain, tokens, language), cat, {}
            )
            self.assertEqual(result["control"], "あめ")
            self.assertEqual(result["reranked"], expected)
            self.assertEqual(result["override"], "ねこ")

    def test_long_speech_or_either_long_reading_bypasses_specialist(self):
        """The original combined decision survives even a conflicting specialist."""
        tokens = ["", "あ", "め", "ね", "こ"]
        rain = np.eye(5)[[1, 0, 2]] * 15
        cat = np.eye(5)[[3, 0, 4]] * 15
        scores = rain, tokens, np.zeros((5, 5, 5))
        for seconds, baseline, acoustic in [
            (1.5, "あめ", "あめ"),
            (0.7, "あめあめあめあめ", "あめ"),
            (0.7, "あめ", "あめあめあめあめ"),
        ]:
            result = compare_heads(
                baseline, acoustic, seconds, [("猫", 0)], scores, cat, {}
            )
            for key in ("wide", "control", "reranked", "override"):
                self.assertEqual(result[key], baseline)
