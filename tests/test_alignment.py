"""Check timing against known sound sequences and the DTW objective."""

from itertools import pairwise
import unittest

import numpy as np

from pitch_accent.acoustics import (
    RATE,
    STEP,
    align,
    lag_differences,
    resample_template,
    warp,
)
from pitch_accent.reference import split_mora, template


class AlignmentTests(unittest.TestCase):
    def test_adjacent_vowel_can_start_a_long_mora(self):
        """Kokoro's 'n o _ o: ...' needs three beats, even with no word separator."""
        for reading in ["のおー", "たあー", "おお", "おー"]:
            with self.subTest(reading=reading):
                _, _, edges = template(split_mora(reading))
                self.assertEqual(len(edges), len(reading) + 1)
                self.assertTrue(all(b > a for a, b in pairwise(edges)))

    def test_warp_minimizes_path_cost_across_repetitions_and_omissions(self):
        """Enumerate short paths independently to check the asymmetric move costs."""

        def paths(i, j):
            if i == 0 and j == 0:
                yield [(0, 0)]
            for a, b in [(1, 0), (1, 1), (0, 1)]:
                if i >= a and j >= b:
                    for prefix in paths(i - a, j - b):
                        yield prefix + [(i, j)]

        def cost(path):
            total = distances[0, 0]
            for (p, q), (i, j) in pairwise(path):
                distance = distances[i, j]
                if i == p:
                    total += 0.65 * distance + 0.65
                elif j == q:
                    total += 0.85 * distance + 1.1
                else:
                    total += distance
            return total

        rng = np.random.default_rng(42)
        for n, m in [(3, 5), (5, 3), (4, 4), (1, 3), (3, 1)]:
            for _ in range(10):
                a, b = rng.normal(size=(n, 2)), rng.normal(size=(m, 2))
                distances = np.linalg.norm(a[:, None] - b, axis=2)
                best = min(paths(n - 1, m - 1), key=cost)
                expected = [min(j for i, j in best if i == k) for k in range(n)]
                np.testing.assert_allclose(warp(a, b), np.array(expected) * STEP)

    def test_long_pause_does_not_consume_the_final_mora_of_a_phrase(self):
        """Known clip joins stay at the て / よ boundary as the reader pauses longer."""

        def clip(text):
            wave, rate, edges = template(split_mora(text))
            return resample_template(wave, rate)[: round(edges[-1] * RATE)]

        before = clip("そして")
        after = clip("よるでもひるでも")
        for pause in (0.38, 0.90):
            recording = np.r_[before, np.zeros(round(RATE * pause)), after]
            spans, _ = align(recording, split_mora("そしてよるでもひるでも"))
            self.assertLess(spans[2, 0], spans[2, 1])
            self.assertAlmostEqual(spans[2, 1], len(before) / RATE, delta=0.07)
            self.assertAlmostEqual(spans[3, 0], len(before) / RATE + pause, delta=0.07)

    def test_fft_differences_use_only_the_overlapping_window(self):
        """Circular wrap or a one-sample shift changes the YIN minimum."""
        rng = np.random.default_rng(42)
        for width, comparison in [(59, 35), (64, 44), (630, 384)]:
            x = rng.normal(size=(4, width))
            expected = np.stack(
                [
                    ((x[:, :comparison] - x[:, lag : lag + comparison]) ** 2).sum(
                        axis=1
                    )
                    for lag in range(1, width - comparison + 1)
                ],
                axis=1,
            )
            np.testing.assert_allclose(lag_differences(x, comparison), expected)
