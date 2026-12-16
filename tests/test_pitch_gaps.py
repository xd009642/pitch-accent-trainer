"""Boundary evidence for late vowels in slowly spoken prompts."""

import unittest

import numpy as np

from pitch_accent.acoustics import (
    RATE,
    _recover_edges,
    pitch_track,
    short_vowel_pitches,
)
from pitch_accent.analysis import aligned_pitches


class GapTests(unittest.TestCase):
    def test_short_sustained_vowel_keeps_both_beats(self):
        """Eleven voiced frames across a cut suffice even after a long consonant."""
        time = np.arange(32) / 100
        for hz in (115, 210):
            track = np.zeros_like(time)
            track[12:23] = hz
            spans = np.array([[0, 0.14], [0.14, 0.25]])
            pair = aligned_pitches(time, track, spans, ["しゅ", "ー"], {})
            self.assertEqual(pair, [hz, hz])
            self.assertLess(0.14, spans[0, 1])
            self.assertEqual(spans[0, 1], spans[1, 0])

    def test_frication_can_leave_a_pitch_before_the_long_vowel(self):
        """Earlier voicing must not flatten a later glide across ヒー."""
        times = np.arange(40) / 100
        for start, stop in ((260, 226), (100, 130)):
            f0 = np.zeros_like(times)
            f0[:11] = 234
            f0[13:28] = np.linspace(start, stop, 15)
            filled = _recover_edges(f0, np.full_like(times, 234))
            for boundaries, track in (({1}, f0), (set(), f0), (set(), filled)):
                spans = np.array([[0.0, 0.16], [0.16, 0.28]])
                first, last = aligned_pitches(
                    times, track, spans, list("ひー"), {}, boundaries, primary=f0
                )
                if boundaries:
                    self.assertEqual(spans[0, 1], 0.16)
                else:
                    self.assertGreater(spans[0, 1], 0.18)
                    self.assertEqual(spans[0, 1], spans[1, 0])
                    self.assertGreater((last - first) * np.sign(stop - start), 10)

    def test_terminal_vowel_extends_only_along_attached_voicing(self):
        """Retain the rise after the estimated end of な, but stop before another sound."""
        times = np.arange(50) / 100
        for gap in (False, True):
            f0 = np.full_like(times, 140)
            f0[18:25] = np.linspace(150, 190, 7)
            f0[25:28] = 0
            if gap:
                f0[18:21] = 0
            spans = np.array([[0.0, 0.2]])
            aligned_pitches(times, f0, spans, ["な"], {})
            if gap:
                self.assertEqual(spans[0, 1], 0.2)
            else:
                self.assertGreater(spans[0, 1], 0.24)
                self.assertLess(spans[0, 1], 0.28)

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


class ShortVowelTests(unittest.TestCase):
    def test_one_missing_beat_can_move_the_shared_boundary_in_either_direction(self):
        """A falling glide can leave only two frames on either side of the cut."""
        time = np.arange(40) / 100
        for start, stop, cut in [(16, 22, 0.19), (18, 26, 0.21)]:
            with self.subTest(start=start):
                track = np.zeros_like(time)
                track[start:stop] = 123 - 3 * np.arange(stop - start)
                spans = np.array([[0.05, 0.20], [0.20, 0.29]])
                pitches = aligned_pitches(
                    time, track, spans, ["きょ", "ー"], {}, audio=np.zeros(RATE)
                )
                self.assertEqual(pitches, [120, 111])
                np.testing.assert_allclose(spans, [[0.05, cut], [cut, 0.29]])

    def test_failed_or_ineligible_recovery_keeps_the_measured_beat(self):
        """An incomplete pair is preferable to losing a valid Hz value or bridging a gap."""
        time = np.arange(40) / 100
        for stop, mora, boundaries, reduced in [
            (20, ["きょ", "ー"], set(), {}),
            (22, ["きょ", "ー"], {1}, {}),
            (22, ["きょ", "ー"], set(), {1: "ー"}),
            (22, ["きょ", "り"], set(), {}),
        ]:
            track = np.zeros_like(time)
            track[16:stop] = 110
            spans = np.array([[0.05, 0.20], [0.20, 0.29]])
            pitches = aligned_pitches(
                time, track, spans, mora, reduced, boundaries, audio=np.zeros(RATE)
            )
            self.assertEqual(pitches, [110, None])
            self.assertEqual(spans[0, 1], 0.20)

    def test_a_brief_glide_across_the_cut_preserves_direction(self):
        """The early and late measurements must follow the signal, including a rise."""
        for duration, start, end in (
            (0.06, 125, 93),
            (0.08, 90, 115),
            (0.08, 105, 105),
            (0.08, 215, 180),
        ):
            with self.subTest(start=start, end=end):
                t = np.arange(round(RATE * duration)) / RATE
                phase = 2 * np.pi * (start * t + (end - start) * t**2 / (2 * duration))
                vowel = np.sqrt(np.sin(np.pi * t / duration)) * (
                    0.2 * np.sin(phase) + 0.35 * np.sin(4 * phase)
                )
                audio = np.pad(vowel, round((0.2 - duration / 2) * RATE))
                time, track = pitch_track(audio)
                spans = np.array([[0.05, 0.20], [0.20, 0.35]])
                first, last = short_vowel_pitches(audio, time, track, spans)
                self.assertIsNotNone(first)
                self.assertIsNotNone(last)
                self.assertAlmostEqual(spans[0, 1], spans[1, 0])
                if start == end:
                    self.assertAlmostEqual(first, start, delta=2)
                    self.assertAlmostEqual(last, end, delta=2)
                else:
                    self.assertGreater((first - last) * np.sign(start - end), 4)

    def test_discontinuous_or_insufficient_evidence_is_not_a_pitch_move(self):
        """A missing middle, register jump or isolated estimates cannot support both halves."""
        audio = np.zeros(RATE)
        time, silent = pitch_track(audio)
        for values in (
            [110, 110, 0, 0, 98, 98],
            [110] * 3 + [220] * 3,
            [0, 0, 110, 105, 100, 0],
        ):
            with self.subTest(values=values):
                spans = np.array([[0.05, 0.20], [0.20, 0.35]])
                track = silent.copy()
                track[17:23] = values
                original = track.copy()
                self.assertEqual(
                    short_vowel_pitches(audio, time, track, spans), [None, None]
                )
                np.testing.assert_array_equal(original, track)
                self.assertEqual(spans[0, 1], 0.20)
