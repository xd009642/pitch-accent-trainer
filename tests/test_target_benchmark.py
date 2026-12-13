import unittest

from benchmarks.target_audio import summarize
from benchmarks.targets import Plan, mecari_plan, paired, pitch_scores, reading_edits


class TargetBenchmarkTests(unittest.TestCase):
    def test_boundary_matters_even_with_the_same_pitch_levels(self):
        """The second phrase restarts high. The same H/L string can also be one phrase."""
        ref = Plan.from_groups([("あめ", "LH"), ("はし", "HL")])
        joined = Plan.from_groups([("あめはし", "LHHL")])
        scores = pitch_scores([(ref, joined)])
        self.assertEqual(scores["hl_accuracy"], 1)
        self.assertEqual(scores["exact"], 0)
        self.assertEqual(scores["boundaries"]["reference"], 1)
        self.assertEqual(scores["boundaries"]["predicted"], 0)
        self.assertEqual(scores["boundaries"]["f1"], 0)
        self.assertIsNone(scores["drop_accuracy"])

    def test_mecari_downstep_is_local_to_a_part(self):
        """A token split inside a phrase must not move the drop or restart pitch."""

        # The Mecari web demo gives 東京都 as ^とーきょ!ーと.
        def part(kana, start, drop):
            return dict(
                surface=kana, pronunciation=kana, phraseStart=start, accentType=drop
            )

        whole = mecari_plan([part("とーきょーと", True, 3)])
        split = mecari_plan([part("とー", True, 0), part("きょーと", False, 1)])
        self.assertEqual(whole, split)
        self.assertEqual(split.phrases, {(0, 5): "LHHLL"})
        self.assertEqual(split.mora, ["と", "ー", "きょ", "ー", "と"])

    def test_quoted_speech_can_start_a_new_part_with_sokuon(self):
        """いいって can split before って without losing the closure or the new boundary."""
        parts = [
            dict(surface="いい", pronunciation="いー", phraseStart=True, accentType=1),
            dict(surface="って", pronunciation="って", phraseStart=False, accentType=0),
        ]
        self.assertEqual(mecari_plan(parts).phrases, {(0, 4): "HLLL"})
        parts[1]["phraseStart"] = True
        plan = mecari_plan(parts)
        self.assertEqual(plan.mora, ["い", "ー", "っ", "て"])
        self.assertEqual(plan.phrases, {(0, 2): "HL", (2, 4): "LH"})

    def test_agreement_does_not_imply_correctness(self):
        """Retain agreements on incorrect readings while scoring pitch on shared readings."""
        today = Plan.from_groups([(["きょ", "ー"], "HL")])
        spelling = Plan.from_groups([(["きょ", "う"], "HL")])
        misread = Plan.from_groups([(["き", "よ", "ー"], "HLL")])
        missing = Plan.from_groups([])
        result = paired(
            [today] * 3, [today, misread, missing], [spelling, misread, today]
        )
        self.assertEqual(result["same_plan"], 2)
        self.assertEqual(result["same_plan_correct"], 1)
        self.assertEqual(result["mecari_only_exact"], 1)
        self.assertEqual(result["shared_readings"]["mecari"]["sentences"], 1)
        self.assertEqual(reading_edits(["きょ", "ー", "も"], spelling.mora), 1)
        self.assertEqual(reading_edits(today.mora, missing.mora), 2)

    def test_only_aligned_clips_with_shared_measurements_contribute(self):
        """A lost pitch track must not count as an incorrect vote for either predictor."""
        rows = [
            ("scored", [("rise", "fall", "level"), ("fall", "fall", "fall")]),
            ("scored", []),
            ("warning", []),
            ("scored", [("level", "rise", "rise")]),
        ]
        result = summarize(reversed(rows))
        self.assertEqual(
            result["status"], {"scored": 2, "no shared measurements": 1, "warning": 1}
        )
        counts = result["movements"]
        self.assertEqual(counts["measured"], 3)
        self.assertEqual(counts["disagree"], 2)
        self.assertEqual(counts["neither"], 1)
        self.assertEqual(counts["mecari_only"], 1)
        self.assertEqual(counts["open_jtalk_only"], 0)
        self.assertEqual(counts["mecari"], 2)
        self.assertEqual(counts["open_jtalk"], 1)
