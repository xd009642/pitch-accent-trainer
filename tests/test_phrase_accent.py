"""Pitch data and inference contracts for internal accent drops."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np

from pitch_accent.acoustics import contour
from pitch_accent.phrase_data import jsut_phrases
from pitch_accent.prepare_jsut import jsut_split

SAMPLE = Path(__file__).resolve().parents[1] / "japanese.wav"


class PhraseTests(unittest.TestCase):
    def test_phrase_end_is_not_an_internal_drop(self):
        """Only an accent that has a following mora in its own phrase yields a positive class."""
        reading = "すみませんちゅーもんもいいですか"
        kana = "す み ま せ ん ちゅ ー も ん も い い で す か".split()
        row = dict(
            id="fixture",
            audio=str(SAMPLE),
            speaker="JSUT",
            reading=reading,
            split=jsut_split(reading),
            mora=[
                dict(kana=k, start=i / 5, end=(i + 1) / 5) for i, k in enumerate(kana)
            ],
            phrases=[
                dict(mora_offset=0, mora_count=5, hts_accent=0),
                dict(mora_offset=5, mora_count=5, hts_accent=5),
                dict(mora_offset=10, mora_count=5, hts_accent=4),
            ],
        )
        phrases = jsut_phrases(row)
        self.assertEqual([r["internal_drop"] for r in phrases], [0, 0, 4])
        self.assertEqual(
            [r["reading"] for r in phrases],
            ["すみません", "ちゅーもんも", "いいですか"],
        )

    def test_no_interpolation_through_unvoiced_bins_or_pauses(self):
        """A high frame in a gap must enter neither mora, even at the left mora's end time."""
        row = contour(
            np.arange(10) / 100,
            np.array([120, 120, 0, 0, 333, 333, 111, 110, 110, 115]),
            [(0, 0.04), (0.06, 0.1)],
            [None, 110],
        )
        self.assertEqual(row["bins"], [[120, 120, None, None], [111, 110, 110, 115]])


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
class AccentModelTests(unittest.TestCase):
    def test_register_invariance_and_impossible_boundaries(self):
        """Changing speaker register must preserve the contour and padding must get zero votes."""
        from pitch_accent.accent_model import AccentNet, inputs
        import torch

        rows = [
            dict(
                bins=[[120 * k, None, 120 * k, 120 * k], [100 * k] * 4],
                durations=[0.10, 0.13],
            )
            for k in (1, 2)
        ]
        rows.append(dict(bins=[[None] * 4] * 9, durations=[0.10] * 9))
        x = inputs(rows)
        np.testing.assert_array_equal(x[0], x[1])
        self.assertGreater(x[0, 0, 0], x[0, 1, 0])
        with torch.no_grad(), torch.random.fork_rng(devices=[]):
            logits = AccentNet().eval()(x)
        self.assertEqual(torch.isfinite(logits).sum(dim=1).tolist(), [2, 2, 9])
        self.assertTrue(torch.isfinite(logits[0, :2]).all())

    def test_practice_needs_a_particle_to_resolve_flat_vs_final(self):
        """A last high mora permits both categories. A following high が resolves them."""
        from pitch_accent.accent_model import interpret_drop

        self.assertEqual(interpret_drop(0, 0.99, 2, False)["candidates"], [0, 2])
        self.assertEqual(interpret_drop(0, 0.99, 3, True)["candidates"], [0])
        self.assertEqual(interpret_drop(2, 0.99, 3, True)["levels"], "LHL")
        self.assertIsNone(interpret_drop(2, 0.6, 3, True))

    def test_screening_keeps_uncertain_or_conflicting_items_unlabeled(self):
        """Preserve flat and positive suggestions, including disagreements, without generating gold."""
        from pitch_accent.train_accent import screening_result

        row = dict(
            id="take", word="端が", reading="はしが", source_start=0.1, source_end=0.4
        )
        for options, guess, score, expected in [
            ([0], 0, 0.95, 0),
            ([2], 2, 0.95, 2),
            ([2], 0, 0.95, None),
            ([2, 0], 0, 0.95, None),
            ([0], 0, 0.7, None),
        ]:
            result = screening_result(
                dict(row, dictionary_accents=options), guess, score
            )
            self.assertEqual(result.get("provisional_accent"), expected)
            self.assertNotIn("observed_accent", result)
            self.assertEqual(result["dictionary_accents"], options)
