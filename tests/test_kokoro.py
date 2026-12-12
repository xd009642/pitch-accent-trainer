"""Corpus conversion and alignment tests using explicit phone and CTC sequences."""

import importlib.util
import json
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pitch_accent.local_model import BANDS, load_mora_model, mora_spans, predict
from pitch_accent.prepare_kokoro import phone_reading


class KokoroTests(unittest.TestCase):
    def test_phone_readings_preserve_beat_count_and_loan_sounds(self):
        """One onset with a glide takes one beat, and a long nucleus takes another."""
        self.assertEqual(
            phone_reading("ch u: m o N _ m o , i: _ d e s u _ k a ?"),
            "ちゅーもんもいーですか",
        )
        self.assertEqual(
            phone_reading("m a q _ ch a _ j a _ n a i ."), "まっちゃじゃない"
        )
        self.assertEqual(phone_reading("k o: _ h i: _ sh o q p u"), "こーひーしょっぷ")
        self.assertEqual(phone_reading("t i: _ sh a ts u"), "てぃーしゃつ")
        for broken in ["a r", "a g h a", "a k _ a", "x a"]:
            with self.assertRaises(ValueError):
                phone_reading(broken)

    def test_yoon_takes_one_emission_and_identical_mora_need_a_blank(self):
        """Long silences remain unassigned without losing the recording offset."""
        tokens = ["", "ちゅ", "ー", "い"]
        lm = np.full((4, 4, 4), -np.log(4))
        logits = np.eye(4)[[0, 1, 1, 0, 2] + [0] * 24 + [3, 3, 0, 3, 0]] * 14
        mora, spans, heard, warning = mora_spans(logits, tokens, lm, None, 0.68, 0.7)
        self.assertEqual(mora, ["ちゅ", "ー", "い", "い"])
        self.assertEqual(heard, "ちゅーいい")
        self.assertIsNone(warning)
        self.assertGreaterEqual(spans[0, 0], 0.70)
        self.assertLessEqual(spans[-1, 1], 1.38)
        self.assertGreater(spans[2, 0] - spans[1, 1], 0.25)
        self.assertTrue(np.all(spans[:, 1] > spans[:, 0]))

    def test_extra_speech_makes_a_matching_substring_unsafe_for_feedback(self):
        """A shorter prompt omitting が should lose evidence for that emission."""
        tokens = ["", "あ", "め", "が"]
        lm = np.full((4, 4, 4), -np.log(4))
        logits = np.eye(4)[[0, 1, 0, 2, 0, 3, 0]] * 15
        for reading in ["あめ", "あめが"]:
            _, _, heard, warning = mora_spans(logits, tokens, lm, reading, 0.14)
            self.assertEqual(heard, "あめが")
            self.assertEqual(warning is None, reading == "あめが")

    def test_weak_open_transcription_is_visible_but_ungraded(self):
        """Near-tied scores can yield grammatical kana without usable acoustic evidence."""
        tokens = ["", "あ", "め", "が"]
        lm = np.full((4, 4, 4), -np.log(4))
        logits = np.eye(4)[[1, 2, 3]]
        _, _, heard, warning = mora_spans(logits, tokens, lm, None, 0.06)
        self.assertEqual(heard, "あめが")
        self.assertIsNotNone(warning)
        _, _, _, warning = mora_spans(logits * 10, tokens, lm, None, 0.06)
        self.assertIsNone(warning)

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "requires the training extra"
    )
    def test_export_matches_pytorch_for_even_and_odd_frame_counts(self):
        """Check flattened kernel order, folded normalization, padding and stride."""
        import torch
        from pitch_accent.adapt_mora import restore
        from pitch_accent.train_kokoro import TOKENS, export, language_model, network

        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.manual_seed(29)
            model = network()
            with torch.no_grad():
                model(torch.randn(4, BANDS, 64))
            model.eval()
            path = Path(folder) / "mora.npz"
            manifest = Path(folder) / "train.jsonl"
            manifest.write_text(
                json.dumps(dict(id="one", split="train", reading="あめが")) + "\n"
            )
            language = language_model(manifest)
            export(model, path, language)
            tokens, layers, actual = load_mora_model(path)
            restored, prior = restore(path)
            np.testing.assert_array_equal(prior, language)
            self.assertEqual(tokens, TOKENS)
            np.testing.assert_array_equal(actual, language)
            for length in (30, 81):
                x = torch.randn(1, BANDS, length)
                with torch.no_grad():
                    reference = model(x)[0].T.numpy()
                    np.testing.assert_allclose(
                        restored(x)[0].T.numpy(), reference, atol=2e-5
                    )
                np.testing.assert_allclose(
                    predict(x[0].T.numpy(), layers), reference, atol=2e-5
                )

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "requires the training extra"
    )
    def test_adaptation_excludes_held_out_repetitions(self):
        """A third take cannot leak through the same reading or a relabeled split."""
        from pitch_accent.adapt_mora import examples
        from pitch_accent.collection import plan

        with TemporaryDirectory() as folder:
            manifest = Path(folder) / "manifest.jsonl"
            rows = [
                dict(p, audio=p["id"] + ".wav") for p in plan() if p["prompt"] == "雨が"
            ]
            for row in rows:
                copyfile(
                    Path(__file__).parents[1] / "japanese.wav",
                    manifest.parent / row["audio"],
                )
            manifest.write_text("".join(json.dumps(r) + "\n" for r in rows[:2]))
            first, second = list(examples(manifest))
            self.assertEqual(first[1].tolist(), second[1].tolist())
            for invalid in (
                rows[2],
                dict(rows[2], split="dev", round=1),
                dict(rows[0], audio=rows[2]["audio"]),
            ):
                manifest.write_text(json.dumps(invalid) + "\n")
                with self.assertRaisesRegex(ValueError, "development take"):
                    list(examples(manifest))
