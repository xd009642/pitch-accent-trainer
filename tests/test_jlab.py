"""Check the separation of practice material and local ASR training data."""

import unittest

import numpy as np

from pitch_accent.acoustics import RATE
from pitch_accent.prepare_jlab import persistent_tone, reading_key, rejection


class DialogueTests(unittest.TestCase):
    def test_changing_pitch_and_a_sustained_backing_note(self):
        """A centered backing note can survive a stereo difference check."""
        t = np.arange(2 * RATE) / RATE
        for base in (110, 220):
            voice = np.sin(2 * np.pi * (base * t + 70 * t**2))
            chord = sum(np.sin(2 * np.pi * f * t) for f in (440, 550, 660))
            self.assertFalse(persistent_tone(voice))
            for amplitude in (0.2, 0.03):
                self.assertTrue(persistent_tone(voice + amplitude * chord))

    def test_reserve_the_reading_across_long_vowel_spellings(self):
        """A different spelling of a held-out prompt must stay out of training."""
        row = dict(
            reading="がっこーにいく",
            side_db=-35,
            contrast_db=29,
            peak=0.6,
            duration=1.4,
            span=8,
            rate=7,
            voiced=0.6,
            hz=120,
        )
        guess = dict(reading="がっこうにいく", zipa=row["reading"], fallback=False)
        for hz in (110, 230):
            self.assertIsNone(rejection(dict(row, hz=hz), guess, set()))
        self.assertIsNotNone(rejection(row, guess, {reading_key("がっこうにいく")}))
        self.assertIsNotNone(
            rejection(row, dict(guess, reading="がっこうにいる"), set())
        )
        self.assertIsNotNone(rejection(row, dict(guess, fallback=True), set()))
        self.assertIsNotNone(rejection(dict(row, side_db=-10), guess, set()))
        self.assertIsNotNone(rejection(dict(row, hz=395), guess, set()))
