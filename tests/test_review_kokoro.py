"""Corpus anchoring tests with explicitly segmented MeCab fields."""

import unittest
from pitch_accent.review_kokoro import suggestions


class ReviewTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            id="take",
            audio="take.flac",
            reading="きょーわはなびらが",
            text="今日は花弁が",
        )
        self.tokens = [
            ("今日", "キョー", "名詞", "", "1"),
            ("は", "ワ", "助詞", "", ""),
            ("花弁", "ハナビラ", "名詞", "", "3,0,4"),
            ("が", "ガ", "助詞", "", ""),
        ]

    def test_competing_accents_are_suggestions_at_the_correct_mora(self):
        """きょ takes one position. Either long-vowel spelling must place 花 at index 3."""
        for prefix in ("きょー", "きょう"):
            self.row["reading"] = prefix + "わはなびらが"
            (item,) = suggestions(self.row, self.tokens)
            self.assertEqual(item["mora_offset"], 3)
            self.assertEqual(item["reading"], "はなびらが")
            self.assertEqual(item["dictionary_accents"], [3, 0, 4])
            self.assertNotIn("observed_accent", item)

    def test_disagreeing_readings_cannot_anchor_a_matching_suffix(self):
        """A missing or misread earlier token makes a later word unsafe to slice."""
        for prefix in ("きょ", "きゃー"):
            self.row["reading"] = prefix + "わはなびらが"
            self.assertEqual(suggestions(self.row, self.tokens), [])

    def test_particle_must_follow_the_identified_noun_directly(self):
        """A punctuation break and a homophone written only in kana both disqualify a target."""
        self.assertEqual(
            suggestions(
                self.row,
                self.tokens[:-1] + [("、", "、", "補助記号", "", ""), self.tokens[-1]],
            ),
            [],
        )
        for surface in ("はなびら", "ハナビラ"):
            self.tokens[2] = (surface, "ハナビラ", "名詞", "", "3")
            self.assertEqual(suggestions(self.row, self.tokens), [])
