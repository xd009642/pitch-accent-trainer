"""Listener judgments stay independent of model predictions."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pitch_accent.listening import prepare, report


class ListeningTests(unittest.TestCase):
    def test_page_only_contains_blinded_audio(self):
        """Changing the prompt, file name or model must not disclose any of them."""
        sample = Path(__file__).resolve().parents[1] / "japanese.wav"
        result = dict(
            prompt="非公開",
            method="private-model",
            alignment_warning=None,
            mora=[dict(pronunciation=dict(score=37)), dict(pronunciation=None)],
            feedback=[],
        )
        with TemporaryDirectory() as directory:
            folder = Path(directory) / "study"
            prepare(folder, [("hidden-speaker", sample, result)])
            page = (folder / "listen.html").read_text()
            key = json.loads((folder / "private.json").read_text())
            (clip,) = key["clips"]
            self.assertIn(clip, page)
            self.assertIn("UklGR", page)  # RIFF header in base64
            for hidden in [
                sample.name,
                "hidden-speaker",
                result["prompt"],
                result["method"],
                "mean_support",
            ]:
                self.assertNotIn(hidden, page)
            self.assertEqual(key["clips"][clip]["mean_support"], 37)

    def test_listener_order_abstentions_ties_and_duplicate_files(self):
        """Reordering is expected. A skipped vote must never count as a zero."""
        key = dict(
            study="A",
            clips={
                c: dict(mean_support=x, pitch_match=None)
                for c, x in zip("abcd", [80, 80, 37, 12])
            },
        )

        def ballot(name, order, values):
            return dict(
                study="A",
                listener=name,
                ratings={c: dict(score=s) for c, s in zip(order, values, strict=True)},
            )

        one = ballot("one", "cbad", [1, 4, 3, None])
        two = ballot("two", "abcd", [5, None, 3, None])
        summary = report(key, [one, two])
        self.assertEqual([row["mos"] for row in summary["clips"]], [4, 4, 2, None])
        self.assertEqual([row["n"] for row in summary["clips"]], [2, 1, 2, 0])
        self.assertAlmostEqual(summary["comparisons"]["mean_support"]["spearman"], 1.0)
        self.assertIsNone(summary["comparisons"]["pitch_match"]["spearman"])
        for bad in [
            one,
            dict(two, study="B"),
            ballot("two", "abc", [2, 3, 4]),
            ballot("two", "abcd", [1, 4, 0, 2]),
        ]:
            with self.assertRaises(ValueError):
                report(key, [one, bad])
