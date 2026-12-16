"""Pitch judgments use measured movement within a phrase."""

import unittest

import numpy as np

from pitch_accent.analysis import pitch_feedback


def grade(mora, target, tracks, **kwargs):
    """Each row represents one aligned mora on a 10 ms grid."""
    t = np.arange(sum(map(len, tracks))) / 100
    edges = np.cumsum([0] + list(map(len, tracks))) / 100
    spans = np.column_stack((edges[:-1], edges[1:]))
    pitches = [np.median(v) if np.any(v) else None for v in tracks]
    return pitch_feedback(
        target,
        list(mora),
        pitches,
        t,
        np.concatenate(tracks),
        spans,
        kwargs.get("boundaries", {0}),
        kwargs.get("excluded", set()),
    )


class ContourTests(unittest.TestCase):
    def test_glide_can_exceed_the_threshold_when_its_medians_do_not(self):
        """The same sound must report the same direction for opposite targets."""
        for hz in (110, 240):
            for factor, heard in ((0.90, "fall"), (1.10, "rise")):
                glide = np.linspace(hz, hz * factor, 20)
                for target in ("HL", "LH"):
                    (pair,) = grade("ひー", target, np.split(glide, 2))
                    self.assertEqual(pair["heard"], heard)
                    self.assertEqual(
                        pair["match"], (target == "HL") == (heard == "fall")
                    )

    def test_glide_requires_a_sustained_signal_through_the_boundary(self):
        """Two separated vowels or a single high frame do not establish a fall."""
        for first in ([200] + [150] * 9, [170] * 3 + [150] * 6 + [0]):
            (pair,) = grade("ひー", "HL", [first, [150] * 10])
            self.assertFalse(pair["match"])
        self.assertIsNone(grade("ひー", "HL", [[170] * 10, [0] * 10])[0]["match"])

    def test_fall_inside_the_postaccented_mora(self):
        """A peak delayed into the low beat must come back down within that beat."""
        for hz in (95, 220):
            high = np.full(14, hz)
            after = np.r_[np.full(7, hz * 1.04), np.linspace(hz * 1.04, hz * 0.8, 7)]
            (fall,) = grade("あめ", "HL", [high, after])
            self.assertTrue(fall["match"])
            self.assertFalse(grade("あめ", "HL", [high, after[::-1]])[0]["match"])

    def test_late_peak_is_ambiguous_only_with_a_rising_approach_and_a_local_fall(self):
        """A sustained low followed by high and low is still the wrong accent for 雨が."""
        tracks = [np.linspace(135, 174, 16), [180] * 16, [140] * 16]
        for kwargs in ({}, {"excluded": {2}}, {"boundaries": {2}}):
            pairs = grade("あめが", "HLL", tracks, **kwargs)
            if kwargs:
                self.assertFalse(pairs[0]["match"])
            else:
                self.assertEqual([p["match"] for p in pairs], [None, None])
        for first in ([136] * 16, [130] * 15 + [180]):
            wrong = grade("あめが", "HLL", [first, *tracks[1:]])
            self.assertFalse(wrong[0]["match"])
        self.assertFalse(grade("あめが", "HLL", tracks[:2] + [[180] * 16])[0]["match"])

    def test_low_continuation_needs_a_preceding_fall_and_a_descending_low(self):
        """A declining tail can stay low. A new step after a plateau still matters."""
        low = np.linspace(165, 139, 12)
        tracks = [[200] * 12, low, [128] * 12]
        self.assertTrue(grade("あめが", "HLL", tracks)[1]["match"])
        self.assertFalse(
            grade("あめが", "HLL", [[200] * 12, [155] * 12, tracks[2]])[1]["match"]
        )
        self.assertFalse(grade("あめが", "HLL", tracks, boundaries={0, 1})[0]["match"])
        self.assertFalse(grade("あめが", "HLL", [*tracks[:2], [200] * 12])[1]["match"])

    def test_final_rise_is_separate_from_lexical_pitch(self):
        """A low landing must be audible before a sentence-ending upswing."""
        tail = np.r_[[130] * 6, np.linspace(130, 190, 12)]
        pair = grade("かな", "LL", [[132] * 12, tail])[0]
        self.assertTrue(pair["match"])
        self.assertEqual(pair["reason"], "final_rise")
        self.assertFalse(grade("かな", "LL", [[132] * 12, [170] * 18])[0]["match"])
        self.assertFalse(grade("かな", "HL", [[132] * 12, tail])[0]["match"])
        self.assertFalse(
            grade("かなも", "LLL", [[132] * 12, tail, [175] * 12])[0]["match"]
        )
