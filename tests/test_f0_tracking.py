"""Known-frequency checks for the practice pitch tracker."""

import unittest

import numpy as np

from pitch_accent.acoustics import RATE, _recover_edges, pitch_track


class SequencePitchTests(unittest.TestCase):
    def test_praat_support_stops_at_the_original_voiced_region(self):
        """Only nearby measured pitches can support recovery, even in a long gap."""
        for hz in (100, 230):
            with self.subTest(hz=hz):
                original = np.zeros(12)
                original[4:6] = hz
                other = np.full(12, hz * 1.03)
                other[2] = hz * 1.12
                other[7] = 0
                recovered = _recover_edges(original, other)
                expected = np.zeros(12)
                expected[4:6] = hz
                expected[[1, 3, 6, 8]] = hz * 1.03
                np.testing.assert_array_equal(recovered, expected)

    def test_brief_dominant_harmonic_does_not_create_an_accent(self):
        """The same vowel can change timbre in the middle of a long beat."""
        t = np.arange(RATE) / RATE
        strength = np.clip(1 - abs(t - 0.5) * 12, 0, 1)
        for hz, harmonic in [(95, 2), (120, 3), (140, 3)]:
            with self.subTest(hz=hz, harmonic=harmonic):
                phase = 2 * np.pi * hz * t
                audio = 0.05 * np.sin(phase) + 0.5 * strength * np.sin(harmonic * phase)
                time, f0 = pitch_track(audio)
                middle = f0[(time >= 0.46) & (time <= 0.54)]
                self.assertGreaterEqual(np.count_nonzero(middle), 7)
                np.testing.assert_allclose(middle[middle > 0], hz, atol=2)

    def test_sustained_high_pitch_survives_a_low_speaker_median(self):
        """Continuity must yield to a genuine rise, even without a pause."""
        t = np.arange(RATE) / RATE
        for high in (196, 330):
            with self.subTest(high=high):
                frequency = np.where(t < 0.75, 98, high)
                phase = 2 * np.pi * np.cumsum(frequency) / RATE
                time, f0 = pitch_track(0.2 * np.sin(phase))
                self.assertAlmostEqual(np.median(f0[time < 0.70]), 98, delta=1)
                self.assertAlmostEqual(np.median(f0[time > 0.80]), high, delta=1)

    def test_no_periodicity_across_a_pause_or_in_an_empty_take(self):
        """Similar pitches on both sides of a gap cannot justify filling it."""
        t = np.arange(RATE) / RATE
        for amplitude in (0.0, 0.2):
            with self.subTest(amplitude=amplitude):
                audio = amplitude * np.sin(2 * np.pi * 125 * t)
                audio[(t >= 0.35) & (t < 0.65)] = 0
                time, f0 = pitch_track(audio)
                self.assertFalse(f0[(time > 0.4) & (time < 0.6)].any())
                if amplitude:
                    self.assertGreater(np.count_nonzero(f0), 50)
                else:
                    self.assertFalse(f0.any())

    def test_noisy_short_fall_keeps_voicing_on_both_sides_of_the_cut(self):
        """A short きょー can fit almost entirely inside a few analysis windows."""
        t = np.arange(6400) / RATE
        phase = np.cumsum(103 - 310 * (t - 0.2)) * 2 * np.pi / RATE
        noise = np.random.default_rng(11).standard_normal(len(t))
        for duration in (0.07, 0.10):
            with self.subTest(duration=duration):
                envelope = np.clip((duration / 2 - abs(t - 0.2)) / 0.005, 0, 1)
                audio = 0.1 * envelope * (np.sin(phase) + 1.1 * noise)
                time, f0 = pitch_track(audio)
                before = f0[(time >= 0.17) & (time <= 0.20) & (f0 > 0)]
                after = f0[(time > 0.20) & (time <= 0.23) & (f0 > 0)]
                self.assertGreaterEqual(len(before), 2)
                self.assertGreaterEqual(len(after), 2)
                self.assertGreater(np.median(before), np.median(after))
