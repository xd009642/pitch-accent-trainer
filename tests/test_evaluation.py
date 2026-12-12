import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pitch_accent.evaluate import evaluate, score_take, summarize
from pitch_accent.prepare_jsut import parse_timings

SAMPLE = Path(__file__).resolve().parents[1] / "japanese.wav"


class CorpusTests(unittest.TestCase):
    def test_parser_merges_phones_within_mora_and_preserves_phrase_restarts(self):
        """The A counter restarts on the next phrase, including after a breath pause."""
        labels = [
            "0 1000000 x^x-sil+n=x",
            "1000000 1500000 x^x-n+u=x/A:-1+1+2/F:2_2#0_xx@1_2",
            "1500000 2000000 x^x-u+N=x/A:-1+1+2/F:2_2#0_xx@1_2",
            "2000000 3000000 x^x-N+a=x/A:0+2+1/F:2_2#0_xx@1_2",
            "3000000 4000000 x^x-a+pau=x/A:0+1+1/F:1_0#0_xx@2_1",
            "4000000 6000000 x^x-pau+a=x",
            "6000000 7000000 x^x-a+sil=x/A:0+1+1/F:1_0#0_xx@1_1",
        ]
        mora, phrases = parse_timings(labels)
        self.assertEqual(
            mora,
            [
                {"start": 0.10, "end": 0.20, "phones": ["n", "u"]},
                {"start": 0.20, "end": 0.30, "phones": ["N"]},
                {"start": 0.30, "end": 0.40, "phones": ["a"]},
                {"start": 0.60, "end": 0.70, "phones": ["a"]},
            ],
        )
        self.assertEqual([p["mora_offset"] for p in phrases], [0, 2, 3])
        self.assertEqual([p["hts_accent"] for p in phrases], [2, 0, 0])
        with self.assertRaisesRegex(ValueError, "incomplete accent phrase"):
            parse_timings(labels[:3] + labels[4:])


class EvaluationTests(unittest.TestCase):
    def test_coverage_exposes_an_unanchored_mora_without_penalizing_its_fake_time(self):
        expected = {
            "mora": [
                {"kana": "あ", "start": 0.10, "end": 0.24},
                {"kana": "め", "start": 0.24, "end": 0.40},
            ],
            "timing_source": "manual",
            "observed_accent": 0,
        }
        result = {
            "duration": 0.50,
            "recognized": "あめ",
            "mora": [
                {"kana": "あ", "start": 0.12, "end": 0.20, "hz": 110},
                {"kana": "め", "start": 0.40, "end": 0.40, "hz": None},
            ],
            "f0": [[i / 100, 110 if i < 24 else 146] for i in range(51)],
            "accent": None,
        }
        score = score_take(expected, ["あ", "め"], result)
        report = summarize([score])
        self.assertEqual(
            report["timing"],
            {
                "reference_boundaries": 4,
                "scored_boundaries": 2,
                "median_ms": 30.0,
                "p90_ms": 38.0,
            },
        )
        self.assertEqual(
            report["coverage"], dict(reference_mora=2, timed_mora=1, pitched_mora=1)
        )
        self.assertEqual(report["accent"]["abstained"], 1)
        self.assertEqual(report["accent_with_reference_timing"]["ambiguous"], 1)
        self.assertEqual(report["timing_by_source"]["manual"], report["timing"])

        # A different recognized reading must still contribute to recognition
        # error while suppressing forced guesses for the reference boundaries.
        result["recognized"] = "あめい"
        result["mora"].append({"kana": "い", "start": 0.41, "end": 0.48})
        score = score_take(expected, ["あ", "め"], result)
        self.assertEqual(score["kana"], [1, 2])
        self.assertEqual(score["mora"], [1, 2])
        self.assertEqual(score["accent"], "reading_mismatch")
        self.assertEqual(score["boundary_errors_ms"], [])
        self.assertEqual(score["timed_mora"], 0)
        self.assertEqual(score["pitched_mora"], 0)

    def test_recording_without_gold_labels_is_scored_only_as_a_smoke_test(self):
        with TemporaryDirectory() as directory:
            manifest = Path(directory) / "test.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "id": "sample",
                        "audio": str(SAMPLE),
                        "reading": "すみませんちゅーもんもいいですか",
                    },
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            result = evaluate(manifest)
        report = result["summary"]
        self.assertEqual(report["successful"], 1)
        self.assertEqual(report["timing"]["reference_boundaries"], 0)
        self.assertIsNone(report["timing"]["median_ms"])
        self.assertIsNone(report["kana"]["error_rate"])
        self.assertEqual(report["accent"]["labeled_takes"], 0)
