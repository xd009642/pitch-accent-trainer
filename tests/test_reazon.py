"""Transducer decoding and errors measured on the complete ZIPA comparison set."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pitch_accent.reazon import advance, compare, load_transducer, rerank, summarize


class TransducerTests(unittest.TestCase):
    @unittest.skipUnless(
        importlib.util.find_spec("onnxruntime"), "requires ONNX Runtime"
    )
    def test_unfetched_lfs_weights_explain_how_to_install(self):
        """A clone with smudging disabled needs a download, not an ONNX parse error."""
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "tokens.txt").write_text("<blk>\t0\n")
            (root / "encoder-epoch-99-avg-1.int8.onnx").write_text(
                "version https://git-lfs.github.com/spec/v1\n"
                f"oid sha256:{'a' * 64}\nsize 12345\n"
            )
            with self.assertRaisesRegex(RuntimeError, "git lfs pull"):
                load_transducer(root)

    def test_homophones_pool_before_comparing_pronunciations(self):
        """Neither spelling wins on its own. Their shared reading has 60% support."""
        guesses = [("猫", np.log(0.4)), ("雨", np.log(0.35)), ("飴", np.log(0.25))]
        for order in (guesses, reversed(guesses)):
            self.assertEqual(rerank(order, "いぬ"), ("あめ", False))

    def test_agreement_can_resolve_a_close_call_but_cannot_supply_a_new_word(self):
        """The two endings differ by one mora even with the contracted sound しゃ."""
        for margin, expected in [(0.5, "でんしゃが"), (2.0, "でんしゃか")]:
            guesses = [("電車か", -0.5), ("電車が", -0.5 - margin)]
            self.assertEqual(rerank(guesses, "でんしゃが"), (expected, False))
        self.assertEqual(rerank([("猫", -8)], "でんしゃが"), ("ねこ", False))

    def test_unreadable_first_choice_does_not_discard_the_rest_of_the_beam(self):
        """Try a readable alternative or an IPADIC letter before using the fallback."""
        self.assertEqual(rerank([("", -1), ("雨", -2)], "いぬ"), ("あめ", False))
        self.assertEqual(rerank([("C", -1)], "いぬ"), ("しー", False))
        self.assertEqual(rerank([("", -1)], "いぬ"), ("いぬ", True))

    def test_repeat_after_emission_and_alternate_blank_paths(self):
        """Two emissions of the same character are legal even without a blank."""
        for width in (1, 3):
            first = advance({(): 0.0}, np.log([[0.3, 0.6, 0.1]]), width, {0, 2})
            logits = np.tile(np.log([0.2, 0.7, 0.1]), (len(first), 1))
            second = advance(first, logits, width, {0, 2})
            self.assertAlmostEqual(np.exp(second[(1, 1)]), 0.6 * 0.7)
            if width == 3:
                # Blank and unknown both preserve the existing prefix.
                self.assertAlmostEqual(np.exp(second[(1,)]), 0.4 * 0.7 + 0.6 * 0.3)
                self.assertAlmostEqual(np.exp(second[()]), 0.4 * 0.3)

    def test_empty_and_overlong_transcripts_stay_in_the_denominator(self):
        """A fallback can recover an empty guess but cannot hide ASR insertions."""
        row = dict(id="rain", reading="あめおみた")
        baseline = dict(mora=5, dictionary="あめおみた", dictionary_edits=0)
        exact, empty, long = (
            compare(row, text, baseline)
            for text in ("雨を見た。", "", "雨を見た。" * 10)
        )
        self.assertEqual(exact["edits"], 0)
        self.assertEqual(empty["edits"], 5)
        self.assertEqual(empty["hybrid_edits"], 0)
        self.assertEqual(long["edits"], 45)
        total = summarize([empty, long, exact])
        self.assertEqual(total["mora"], 15)
        self.assertEqual(total["fallbacks"], 1)
        self.assertEqual(total["hybrid_edits"], 45)
