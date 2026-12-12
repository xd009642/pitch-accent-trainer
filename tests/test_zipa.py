import unittest

import numpy as np

from pitch_accent.reference import split_mora
from pitch_accent.zipa import decode_phone_trace, phone_spans


class ZipaTests(unittest.TestCase):
    def test_long_vowel_and_nasal_survive_affricate_normalization(self):
        """ちゅーもん has four mora even with a combined affricate and an assimilated nasal."""
        mora = split_mora("ちゅーもん")
        tokens = [" ", "t͡ɕ", "ɯᵝ", "ː", "m", "o", "ŋ"]
        times = [0.00, 0.10, 0.20, 0.34, 0.40, 0.47, 0.56]
        spans = phone_spans(mora, tokens, times, duration=0.65, offset=1.0)
        np.testing.assert_allclose(
            spans,
            [
                [1.10, 1.30],
                [1.30, 1.40],
                [1.40, 1.56],
                [1.56, 1.65],
            ],
        )
        # Some IPA vocabularies conflate the vowel and length in one token.
        spans = phone_spans(
            mora,
            ["t", "ɕ", "ɯː", "m", "o", "ɴ"],
            [0.10, 0.10, 0.20, 0.40, 0.47, 0.56],
            duration=0.65,
        )
        np.testing.assert_allclose(
            spans,
            [
                [0.10, 0.30],
                [0.30, 0.40],
                [0.40, 0.56],
                [0.56, 0.65],
            ],
        )

    def test_missing_closure_keeps_the_audible_onset_on_cha(self):
        """An omitted っ cannot claim the following affricate; a separate closure can."""
        mora = split_mora("まっちゃ")
        spans = phone_spans(
            mora, ["m", "a", "tɕ", "a"], [0.05, 0.10, 0.27, 0.37], duration=0.65
        )
        np.testing.assert_allclose(spans[1], [0.27, 0.27])
        self.assertAlmostEqual(spans[2, 0], 0.27)
        spans = phone_spans(
            mora,
            ["m", "a", "t", "tɕ", "a"],
            [0.05, 0.10, 0.22, 0.27, 0.37],
            duration=0.65,
        )
        np.testing.assert_allclose(spans[1], [0.22, 0.27])
        self.assertAlmostEqual(spans[2, 0], 0.27)

    def test_unrecognized_vowels_do_not_borrow_timing(self):
        """An omitted vowel stays unanchored, while a held repeated vowel can split."""
        mora = split_mora("あいう")
        spans = phone_spans(mora, ["a", "u"], [0.05, 0.29], duration=0.48)
        np.testing.assert_allclose(spans[1], [0.29, 0.29])
        repeated = split_mora("いい")
        spans = phone_spans(repeated, ["i"], [0.04], duration=0.22)
        np.testing.assert_allclose(spans, [[0.04, 0.22], [0.22, 0.22]])
        spans = phone_spans(repeated, ["iː"], [0.04], duration=0.22)
        np.testing.assert_allclose(spans, [[0.04, 0.13], [0.13, 0.22]])

    def test_no_alignment_when_phones_or_timestamps_are_incompatible(self):
        mora = split_mora("すし")
        with self.assertRaisesRegex(ValueError, "Too few recognized phones"):
            phone_spans(mora, ["b", "a"], [0.05, 0.17], duration=0.3)
        with self.assertRaisesRegex(ValueError, "invalid phone timestamps"):
            phone_spans(mora, ["s", "u"], [0.05, 0.44], duration=0.3)


class OpenZipaTests(unittest.TestCase):
    def test_open_prompt_recovers_palatal_mora_vowel_length_and_nasal(self):
        """A combined affricate and length mark still produce four timed mora."""
        mora, spans = decode_phone_trace(
            [" ", "t͡ɕ", "ɯᵝ", "ː", "m", "o", "ŋ"],
            [0, 0.10, 0.20, 0.34, 0.40, 0.47, 0.56],
            duration=0.65,
            offset=1.0,
        )
        self.assertEqual(mora, ["ちゅ", "ー", "も", "ん"])
        np.testing.assert_allclose(
            spans,
            [
                [1.10, 1.30],
                [1.30, 1.40],
                [1.40, 1.56],
                [1.56, 1.65],
            ],
        )

    def test_open_prompt_keeps_consonant_length_distinct_from_vowel_length(self):
        """A long affricate contributes a closure mora, followed by the CV mora."""
        mora, spans = decode_phone_trace(
            ["m", "a", "tɕ", "ː", "a"],
            [0.05, 0.10, 0.22, 0.27, 0.37],
            duration=0.48,
        )
        self.assertEqual(mora, ["ま", "っ", "ちゃ"])
        np.testing.assert_allclose(spans[1], [0.22, 0.27])
        mora, spans = decode_phone_trace(
            ["m", "a", "tɕː", "a"],
            [0.05, 0.10, 0.22, 0.37],
            duration=0.48,
        )
        self.assertEqual(mora, ["ま", "っ", "ちゃ"])
        np.testing.assert_allclose(spans[1], [0.22, 0.22])

    def test_open_prompt_uses_nasals_as_onsets_when_a_vowel_follows(self):
        """な stays an onset-vowel pair, while the assimilated nasal of さんば is ん."""
        mora, _ = decode_phone_trace(
            ["n", "a", "s", "a", "m", "b", "a"],
            [0.07, 0.15, 0.23, 0.29, 0.36, 0.44, 0.51],
            duration=0.6,
        )
        self.assertEqual(mora, ["な", "さ", "ん", "ば"])
        with self.assertRaisesRegex(ValueError, "Could not map"):
            decode_phone_trace(["s", "k"], [0.02, 0.09], duration=0.18)
