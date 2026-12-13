"""Listener judgments stay independent of model predictions."""

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pitch_accent.acoustics import decode
from pitch_accent.archive import save_analysis, save_audio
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

    def test_hearing_and_scale_specific_votes(self):
        """A different reading is evidence to review. It must not remove any votes."""
        item = dict(reading="きょー", mean_support=80, pitch_match=1, articulation=6)
        key = dict(study="a", sampling={}, clips={"clip": item})

        def ballot(name, heard, score, pitch):
            return dict(
                study="a",
                listener=name,
                ratings={
                    "clip": dict(
                        heard=heard, score=score, sounds=4, pitch=pitch, timing=None
                    )
                },
            )

        votes = [
            ballot("a", "今日", 5, 5),
            ballot("b", "きょう", 4, None),
            ballot("c", "きよー", 1, 1),
            ballot("d", "", 2, None),
            ballot("e", None, None, None),
        ]
        result = report(key, votes)
        (row,) = result["clips"]
        self.assertEqual(row["mos"], 3)
        self.assertEqual(row["sounds"]["n"], 5)
        self.assertEqual(row["pitch"]["scores"], [5, 1])
        self.assertIsNone(row["timing"]["mos"])
        self.assertEqual(result["comparisons"]["timing_vs_rate"]["paired_clips"], 0)
        self.assertEqual(
            row["transcription_counts"],
            dict(match=2, review=1, unintelligible=1, skip=1),
        )
        by_listener = {r["listener"]: r for r in row["responses"]}
        self.assertEqual(by_listener["c"]["transcription"]["text"], "きよー")
        self.assertEqual(by_listener["c"]["pitch"], 1)
        self.assertEqual(result["listener_means"]["b"]["score"], 4)
        for bad in [True, 0, 6, "3"]:
            with self.assertRaises(ValueError):
                report(key, [ballot("a", "今日", 5, bad)])
        del votes[0]["ratings"]["clip"]["pitch"]
        with self.assertRaises(ValueError):
            report(key, votes)

    def test_sample_grows_between_rounds_and_preserves_failures(self):
        """Fresh rounds should include new recordings, never revisions as extra clips."""
        audio = decode(
            (Path(__file__).resolve().parents[1] / "japanese.wav").read_bytes()
        )
        with TemporaryDirectory() as temp:
            root = Path(temp)

            def add(n, prompt, native=None):
                folder = save_audio(root / "practice-v1", f"{n:032x}", audio)
                save_analysis(
                    folder,
                    dict(prompt="非公開"),
                    {"error": "first"},
                    native_speaker=native,
                )
                save_analysis(
                    folder,
                    dict(prompt=prompt),
                    {"error": "failed alignment"},
                    native_speaker=native,
                )

            def build(name, count):
                folder = root / name
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pitch_accent.listening",
                        "sample",
                        folder,
                        "--archive",
                        root,
                        "--count",
                        str(count),
                        "--seed",
                        "23",
                    ],
                    check=True,
                    capture_output=True,
                )
                return json.loads((folder / "private.json").read_text())

            add(1, "今日")
            add(2, "今日")
            drills = root / "learner-v1"
            drills.mkdir()
            shutil.copyfile(
                root / "practice-v1" / f"{1:032x}" / "audio.wav", drills / "rain.wav"
            )
            record = dict(
                id="hidden-id",
                audio="rain.wav",
                prompt="雨が",
                reading="あめが",
                particle=True,
                native_speaker=False,
            )
            (drills / "manifest.jsonl").write_text(json.dumps(record) + "\n")
            first = build("first", 2)
            self.assertEqual(first["sampling"]["population"], 3)
            self.assertEqual(
                {t["prompt"] for t in first["clips"].values()}, {"今日", "雨が"}
            )
            add(3, "駅", native=True)
            second = build("second", 8)
            self.assertEqual(len(second["clips"]), 4)
            self.assertEqual(len({t["take"] for t in second["clips"].values()}), 4)
            native = [
                t["prompt"] for t in second["clips"].values() if t.get("native_speaker")
            ]
            self.assertEqual(native, ["駅"])
            drill = next(
                t for t in second["clips"].values() if t["take"] == "hidden-id"
            )
            self.assertIs(drill["native_speaker"], False)
            self.assertEqual(
                {t["warning"] for t in second["clips"].values()},
                {"No saved analysis", "failed alignment"},
            )
            page = (root / "second" / "listen.html").read_text()
            for hidden in [
                "hidden-id",
                "今日",
                "雨が",
                "failed alignment",
                "pitch_match",
                "native_speaker",
            ]:
                self.assertNotIn(hidden, page)
            self.assertEqual(
                json.loads((root / "first" / "private.json").read_text()), first
            )

    def test_listener_page_export(self):
        """Shuffling the clips and diagnostic questions must preserve the answer keys."""
        if (
            not shutil.which("node")
            or subprocess.run(
                ["node", "-e", "require.resolve('jsdom')"], stderr=subprocess.DEVNULL
            ).returncode
        ):
            self.skipTest("requires Node and jsdom (see docs/validation.md)")
        with TemporaryDirectory() as temp:
            root = Path(temp)
            audio = decode(
                (Path(__file__).resolve().parents[1] / "japanese.wav").read_bytes()
            )
            for i in range(3):
                save_audio(root, f"{i:032x}", audio)
            study = root / "study"
            cmd = [sys.executable, "-m", "pitch_accent.listening"]
            subprocess.run(
                [*cmd, "sample", study, "--archive", root],
                check=True,
                capture_output=True,
            )
            response = subprocess.check_output(
                [
                    "node",
                    Path(__file__).with_name("listening.cjs"),
                    study / "listen.html",
                ]
            )
            (study / "responses" / "ratings-test.json").write_bytes(response)
            summary = json.loads(subprocess.check_output([*cmd, "report", study]))
            self.assertEqual(summary["listeners"], 1)
            self.assertEqual(len(summary["clips"]), 3)
            for field in ("pitch", "sounds", "timing"):
                self.assertEqual(
                    sorted(row[field]["mos"] for row in summary["clips"]), [1, 2, 3]
                )
