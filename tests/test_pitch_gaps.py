"""Boundary evidence for late vowels in slowly spoken prompts."""

import unittest

import numpy as np

from pitch_accent.analysis import aligned_pitches


class GapTests(unittest.TestCase):
    def test_late_vowel_overlaps_the_start_of_an_unassigned_gap(self):
        """In きま the vowel of き can start just before the CTC cut."""
        time = np.arange(60) / 100
        for hz, gap in ((90, 0.10), (205, 0.08)):
            with self.subTest(hz=hz):
                spans = np.array([[0, 0.20], [0.20 + gap, 0.55]])
                mid = 0.20 + gap / 2
                track = np.where(time >= mid, 145, 0)
                track[(time >= 0.19) & (time < mid)] = hz
                result = aligned_pitches(time, track, spans, list("きま"), {})
                self.assertEqual(result, [hz, 145])
                self.assertGreater(spans[0, 1], 0.20)
                self.assertLessEqual(spans[0, 1], mid)
                self.assertEqual(spans[1, 0], 0.20 + gap)

    def test_a_pause_devoicing_or_phrase_reset_cannot_supply_pitch(self):
        """A later voiced sound is insufficient without continuity through the cut."""
        time = np.arange(70) / 100
        for gap, onset, initial, boundaries, reduced in (
            (0.20, 0.19, 120, set(), {}),
            (0.10, 0.19, 120, {1}, {}),
            (0.10, 0.19, 120, set(), {1: "てま"}),
            (0.10, 0.20, 120, set(), {}),
            (0.10, 0.19, 0, set(), {}),
            (0.10, 0.19, 210, set(), {}),
        ):
            spans = np.array([[0, 0.20], [0.20 + gap, 0.65]])
            track = np.where(time >= onset, 120, 0)
            track[20] = initial
            result = aligned_pitches(
                time, track, spans, list("して"), reduced, boundaries
            )
            self.assertIsNone(result[0])
            self.assertEqual(spans[0, 1], 0.20)
