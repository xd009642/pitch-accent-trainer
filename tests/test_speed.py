"""Waveform changes should preserve transcripts across both training sample rates."""

import importlib.util
import shutil
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
class SpeedTests(unittest.TestCase):
    @unittest.skipUnless(shutil.which("sox"), "requires SoX")
    def test_pitch_and_duration_are_independently_controllable(self):
        """Check SoX units and output rate using an independent spectrum measurement."""
        from pitch_accent.train_speed import perturb

        for rate in (16000, 24000):
            tone = 0.6 * np.sin(2 * np.pi * 150 * np.arange(rate * 2) / rate)
            for effect in ("pitch", "tempo", "speed"):
                for factor in (0.9, 1.1):
                    with self.subTest(rate=rate, effect=effect, factor=factor):
                        audio = perturb(tone.astype(np.float32), rate, effect, factor)
                        length = 2 if effect == "pitch" else 2 / factor
                        frequency = 150 if effect == "tempo" else 150 * factor
                        self.assertAlmostEqual(len(audio) / rate, length, delta=0.005)
                        # Inspect one second away from overlap-add edges.
                        middle = audio[rate // 2 : 3 * rate // 2]
                        peak = np.argmax(np.abs(np.fft.rfft(middle)))
                        self.assertAlmostEqual(peak, frequency, delta=1)

    def test_three_pass_budget_preserves_each_original(self):
        """Changing the seed may reorder views, but cannot skip a direction or a clip."""
        from pitch_accent.train_speed import schedule

        for seed in (1, 42):
            speeds = list(schedule("speed", seed, 8))
            separate = list(schedule("separate", seed, 8))
            self.assertEqual(len(speeds), 8)
            self.assertEqual(len(separate), 8)
            for views in speeds:
                self.assertCountEqual(views, [None, ("speed", 0.9), ("speed", 1.1)])
            for views in separate:
                self.assertCountEqual(
                    [v and v[0] for v in views], [None, "tempo", "pitch"]
                )
