"""Signal and frame contracts for the frozen phone encoder."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pitch_accent.zipa_features import fbank


class FeatureTests(unittest.TestCase):
    def test_high_frequency_band_and_gain(self):
        """A Nyquist cutoff moves 6 kHz down a band. Scaling should preserve its position."""
        # On the training grid 6 kHz is 73.90 mel steps above 20 Hz.
        # The first filter peaks one step from the lower edge.
        tone = np.sin(2 * np.pi * 6000 * np.arange(1600) / 16000).astype("f")
        loud = fbank(tone)[2:-2]
        quiet = fbank(0.5 * tone)[2:-2]
        for frames in (loud, quiet):
            np.testing.assert_array_equal(frames.argmax(axis=1), 73)
        np.testing.assert_allclose(loud[:, 73] - quiet[:, 73], np.log(4), atol=1e-5)

    def test_half_hop_rounding_and_dc(self):
        """Dropping partial frames loses speech at the edges of short takes."""
        for samples, frames in ((1679, 10), (1680, 11), (1760, 11)):
            features = fbank(np.full(samples, 0.125, dtype=np.float32))
            self.assertEqual(features.shape, (frames, 80))
            np.testing.assert_allclose(features, np.log(np.finfo(np.float32).eps))


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
class HeadTests(unittest.TestCase):
    def test_encoder_frames_survive_batching_and_export(self):
        """A second time reduction would silently halve the CTC alignment budget."""
        import torch
        from pitch_accent.local_model import load_mora_model, predict
        from pitch_accent.train_kokoro import TOKENS, batches, export
        from pitch_accent.train_zipa import BANDS, head

        with TemporaryDirectory() as temporary, torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            data = [(torch.randn(n, BANDS), torch.tensor([1, 2])) for n in (57, 78)]
            x, lengths, _, _ = next(batches(data, 2, False, stride=1))
            self.assertEqual(lengths.tolist(), [57, 78])
            prior = np.zeros((len(TOKENS),) * 3, dtype=np.float32)
            for width, factors in ((96, (1, 1, 1)), (64, (1, 2)), (80, (1, 1, 2, 4))):
                net = head(width, len(factors), dropout=0.1).eval()
                for layer, factor in zip(net[3:-1], factors, strict=True):
                    for conv in (layer.layers[0], layer.layers[4]):
                        conv.dilation = conv.padding = (factor,)
                path = Path(temporary) / f"head-{width}.npz"
                export(net, path, prior)
                _, layers, _ = load_mora_model(path, bands=BANDS)
                for clip, length in zip(x, lengths, strict=True):
                    frames = clip[:, :length]
                    expected = net(frames[None])[0].detach().T.numpy()
                    actual = predict(
                        frames.T.numpy(), layers, stride=1, dilations=factors
                    )
                    self.assertEqual(len(actual), length)
                    np.testing.assert_allclose(actual, expected, atol=2e-5)

    def test_recurrent_scores_follow_distinct_prefixes(self):
        """A blank or another path to the same prefix must not advance the LSTM."""
        import torch
        from pitch_accent.mora_lm import LanguageModel, PrefixScores
        from pitch_accent.train_kokoro import TOKENS
        from pitch_accent.train_mora_lm import MoraLSTM

        with torch.random.fork_rng(devices=[]), torch.no_grad():
            torch.manual_seed(9)
            net = MoraLSTM().eval()
            model = LanguageModel({k: v.numpy() for k, v in net.state_dict().items()})
            prior = np.zeros((len(TOKENS),) * 3, dtype=np.float32)
            active = PrefixScores(model, prior)
            active.extend([((), 0)])
            active.extend([((1,), 1), ((2,), 2)])
            active.extend([((1,), 0), ((1,), 1), ((2, 1), 1), ((1, 1), 1)])
            for prefix in ((), (1,), (2, 1), (1, 1)):
                expected = net(torch.tensor([[0, *prefix]])).log_softmax(-1)[0, -1]
                np.testing.assert_allclose(
                    active.scores[prefix], 0.5 * expected.numpy() + 3, atol=1e-6
                )


class SpellingTests(unittest.TestCase):
    def test_context_can_only_rewrite_a_compatible_vowel(self):
        """A strong spelling preference for せい must not change せかい or an unrelated vowel."""
        from pitch_accent.long_vowels import spell

        table = {"せ|": {"い": 500}}
        self.assertEqual(spell("せーかく", table), "せいかく")
        self.assertEqual(spell("せかい", table), "せかい")
        self.assertEqual(spell("せあぶら", table), "せあぶら")
        self.assertEqual(spell("せーかく", {"せ|": {"い": 50, "ー": 50}}), "せーかく")


class AlignmentScores(unittest.TestCase):
    def test_prompt_timing_distinguishes_substitution_from_missing_beat(self):
        """A different final sound can have a clear onset. Silence cannot supply it."""
        from pitch_accent.zipa_mora import prompt_alignment

        tokens = ["", "あ", "め", "が", "か"]
        logits = np.eye(5)[[0, 1, 0, 2, 0, 4, 0]] * 9
        logits[5, 3] = 3
        logits[5, 0] = 8
        for blank, expected in [(False, set()), (True, {2})]:
            if blank:
                logits[5] = [9, 0, 0, 3, 0]
            path, scores = prompt_alignment(logits, tokens, list("あめが"), ())
            self.assertEqual(path.uncertain, expected)
            self.assertEqual(len(scores), 3)
            self.assertLess(scores[2][0], 0.1)

    def test_short_prompt_retry_needs_stable_onsets_and_explained_speech(self):
        """Grid shifts may resolve a weak が but cannot conceal an extra word."""
        from pitch_accent.zipa_mora import prompt_alignment

        tokens = ["", "あ", "め", "が", "か"]
        original = np.eye(5)[[0, 1, 0, 2, 0, 4, 0, 0, 0, 0]] * 12
        original[5, 3] = 1
        clearer = original.copy()
        clearer[5, 3] = 11
        shifted = np.roll(clearer, 1, axis=0)
        moved = clearer.copy()
        moved[[5, 9]] = moved[[9, 5]]
        extra = original.copy()
        extra[8] = [0, 0, 0, 0, 12]
        for base, last, accepted in [
            (original, shifted, True),
            (original, moved, False),
            (extra, shifted, False),
        ]:
            path, scores = prompt_alignment(
                base, tokens, list("あめが"), (original, clearer, last)
            )
            self.assertEqual(bool(scores), accepted)
            np.testing.assert_array_equal(path.starts, [1, 3, 5])

    def test_one_shared_sound_cannot_rescue_two_mora(self):
        """A matching あ alone must not validate あか over a conflicting second beat."""
        from pitch_accent.zipa_mora import prompt_alignment

        tokens = ["", "あ", "か", "め"]
        base = np.eye(4)[[0, 1, 0, 3, 0]] * 10
        base[3, 2] = 2
        clearer = base.copy()
        clearer[3, 2] = 9
        _, scores = prompt_alignment(base, tokens, list("あか"), (base, clearer, base))
        self.assertFalse(scores)

    def test_padding_is_removed_before_clipping_to_the_recording(self):
        """The same emission at frame six spans 110–130 ms before edge extension."""
        from pitch_accent.local_model import mora_spans

        logits = np.tile([10.0, 0.0], (16, 1))
        logits[6] = [0, 10]
        for origin, expected in [
            (0, [0.02, 0.22]),
            (-0.07, [0, 0.15]),
            (0.1, [0.12, 0.3]),
        ]:
            _, spans, _, _ = mora_spans(
                logits, ["", "あ"], None, None, 0.3, heard="あ", frame_origin=origin
            )
            np.testing.assert_allclose(spans[0], expected)

    def test_rescoring_sums_paths_for_repeated_and_empty_readings(self):
        """Brute-force CTC paths catch missing blanks and incorrect repeated-token skips."""
        from itertools import groupby, product
        from pitch_accent.zipa_mora import sequence_scores

        probs = np.array([[0.2, 0.7, 0.1], [0.4, 0.2, 0.4], [0.3, 0.1, 0.6]])
        candidates = [(), (1,), (1, 1), (1, 2), (2, 2, 2)]
        expected = dict.fromkeys(candidates, 0.0)
        for path in product(range(3), repeat=3):
            reading = tuple(k for k, _ in groupby(path) if k)
            if reading in expected:
                expected[reading] += np.prod(probs[np.arange(3), path])
        for batch in (candidates, [()], [(2, 2, 2), (1, 2)]):
            actual = sequence_scores(np.log(probs), batch)
            np.testing.assert_allclose(np.exp(actual), [expected[k] for k in batch])
