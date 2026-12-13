"""Transducer decoding and errors measured on the complete ZIPA comparison set."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pitch_accent.guide import pitch_plan
from pitch_accent.reazon import (
    _select_reading,
    advance,
    compare,
    disambiguate,
    load_transducer,
    rerank,
    summarize,
)
from pitch_accent.reference import tokenize_mora


@unittest.skipUnless(importlib.util.find_spec("unidic_lite"), "requires UniDic")
class ReadingTests(unittest.TestCase):
    def test_guide_uses_the_accent_of_the_selected_reading(self):
        """UniDic gives 七 accent 1 for なな and 2 for しち. が exposes both drops."""
        from unidic_lite import DICDIR

        for reading, expected in [("", "HLL"), ("しちが", "LHL"), ("ななが", "HLL")]:
            plan = pitch_plan(prompt="七が", reading=reading, dictionary_dir=DICDIR)
            self.assertEqual(plan["target"], expected)
            self.assertEqual("".join(plan["mora"]), reading or "ななが")

    def test_read_only_the_winning_word(self):
        """Clear mora can resolve a lexical ambiguity, never supply a different word."""
        for text, default, spoken, expected in (
            ("七", "なな", "しち", "しち"),
            ("七", "なな", "なな", "なな"),
            ("７が", "ななが", "しちが", "しちが"),
            ("9", "きゅー", "く", "く"),
            ("四", "よん", "し", "し"),
            ("今日。", "きょー", "こんにち", "こんにち"),
            ("雨が", "あめが", "あまが", "あめが"),
            ("七時", "ななじ", "しちじ", "ななじ"),
        ):
            with self.subTest(text=text, spoken=spoken):
                units = tokenize_mora(spoken)
                tokens = ["", *sorted(set(units + tokenize_mora(default)))]
                path = [0]
                for unit in units:
                    path.extend([tokens.index(unit), 0])
                logits = np.eye(len(tokens))[path] * 15
                self.assertEqual(disambiguate(text, default, logits, tokens), expected)

    def test_weak_or_impossible_evidence_keeps_the_dictionary_reading(self):
        """なな requires a blank between copies. Too few frames cannot prove しち."""
        tokens = ["", "な", "し", "ち"]
        for frames in (1, 2, 8):
            logits = np.zeros((frames, len(tokens)))
            self.assertEqual(disambiguate("七", "なな", logits, tokens), "なな")

    def test_shortening_requires_clear_evidence(self):
        """A clipped vowel can give く a small lead even on a きゅー recording."""
        tokens = ["", "きゅ", "ー", "く"]
        for strength, expected in [(4, "きゅー"), (15, "く")]:
            logits = np.zeros((5, len(tokens)))
            logits[::2, 0] = 5
            logits[1, 3] = strength
            self.assertEqual(disambiguate("九", "きゅー", logits, tokens), expected)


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

    def test_sentence_audio_breaks_a_close_tie_between_lexical_readings(self):
        """Both particles differ from ZIPA's も. Only が has frame support."""
        units = tokenize_mora("でんしゃもきます")
        tokens = ["", "で", "ん", "しゃ", "が", "き", "ま", "す", "か"]
        # Seven frames leave exactly one alignment for each seven-mora reading.
        logits = np.eye(len(tokens))[1:8] * 15
        for margin, expected in [(0.5, "でんしゃがきます"), (4, "でんしゃかきます")]:
            guesses = [("電車か来ます", -1), ("電車が来ます", -1 - margin)]
            with self.subTest(margin=margin):
                self.assertEqual(
                    _select_reading(guesses, units, (logits, tokens, None)), expected
                )

    def test_unscorable_shortlist_preserves_agreement(self):
        """Too few frames or an incomplete model vocabulary leave the text vote intact."""
        guesses = [("電車か来ます", -1), ("電車が来ます", -1.5)]
        units = tokenize_mora("でんしゃがきます")
        for frames, tokens in [(6, ["", *units, "か"]), (8, ["", *units])]:
            with self.subTest(frames=frames):
                scores = (np.zeros((frames, len(tokens))), tokens, None)
                self.assertEqual(
                    _select_reading(guesses, units, scores), "でんしゃがきます"
                )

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
