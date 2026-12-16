"""Acoustic scores use audio evidence independently of transcription and pitch."""

from collections import defaultdict
from itertools import groupby, product
import unittest

import numpy as np

from pitch_accent.analysis import targets
from pitch_accent.coaching import (
    alternatives,
    pace,
    pronunciation,
    spoken_form,
    support,
    uncertain_lengths,
)
from pitch_accent.words import has_frontend


class AcousticTests(unittest.TestCase):
    def test_single_edit_likelihoods_include_repeats_and_edge_deletions(self):
        """Count CTC paths directly. Deleting the middle い in あいあ needs a blank."""
        weights = np.array(
            [[1, 0.5, 0.2], [0.4, 1, 0.1], [0.7, 0.3, 1], [1, 0.9, 0.2], [0.3, 1, 0.2]]
        )
        paths = defaultdict(float)
        for path in product(range(3), repeat=len(weights)):
            reading = tuple(k for k, _ in groupby(path) if k)
            paths[reading] += np.prod(weights[np.arange(len(path)), path])
        for ids in [(1,), (1, 1), (1, 2, 1)]:
            expected = [
                [
                    paths[ids[:i] + replacement + ids[i + 1 :]]
                    for replacement in [(), (1,), (2,)]
                ]
                for i in range(len(ids))
            ]
            actual = alternatives(np.log(weights), ids)
            np.testing.assert_allclose(np.exp(actual), expected)

    def test_long_vowel_onset_pools_spellings_before_normalizing(self):
        """An いー emission supports いい. A short い only loses length, not its vowel."""
        tokens = ["", "い", "ー", "っ", "か"]
        for path in ([1, 0, 2, 4], [1, 0, 1, 4], [1, 0, 0, 4], [1, 0, 3, 4]):
            logits = np.eye(len(tokens))[path] * 12
            for spelling in ("いいか", "いーか"):
                onset, length, _ = support(list(spelling), tokens, logits)
                if path[2] in (1, 2):
                    self.assertGreater(onset[0], 0.99)
                    self.assertGreater(length[0], 0.99)
                else:
                    self.assertLess(length[0], 0.01)
                    self.assertEqual(length[1], tokens[path[2]] or None)

    def test_long_vowel_onset_compares_whole_sequences(self):
        """Enumerate complete CTC paths, including a suffix sharing the length label."""
        tokens = ["", "い", "ー", "き"]
        weights = np.random.default_rng(23).uniform(0.1, 1, (6, 4))
        mass = np.zeros(4)
        for path in product(range(4), repeat=len(weights)):
            seq = [k for k, _ in groupby(path) if k]
            if len(seq) == 3 and seq[1] in (1, 2) and seq[2] == 1:
                mass[seq[0]] += np.prod(weights[np.arange(len(path)), path])
            if seq in ([1, 1], [2, 1]):
                mass[0] += np.prod(weights[np.arange(len(path)), path])
        for reading in ("きいい", "きーい"):
            first, *_ = support(list(reading), tokens, np.log(weights))
            self.assertAlmostEqual(first[0], mass[3] / mass.sum())

    def test_sustained_vowel_conflicts_with_a_weak_closure_guess(self):
        """A voiced second beat can contradict っ. A real interruption still matters."""
        times = np.arange(70) / 100
        spans = np.array([[0, 0.13], [0.13, 0.26], [0.26, 0.40], [0.40, 0.57]])
        for spelling in ("いいかも", "いーかも"):
            for stop, score, other, expected in [
                (26, 0.43, "っ", {1}),
                (16, 0.43, "っ", set()),
                (26, 0.02, "っ", set()),
                (26, 0.43, "き", set()),
            ]:
                f0 = np.where(times < stop / 100, 180, 0)
                evidence = {0: (0.99, None), 1: (score, other)}
                for boundaries in (set(), {1}):
                    unsure = uncertain_lengths(
                        list(spelling), evidence, times, f0, spans, boundaries, set()
                    )
                    self.assertEqual(unsure, set() if boundaries else expected)

    def test_weak_mora_and_long_vowel_alias(self):
        """A clear き must beat り. こー and こう share length evidence."""
        tokens = ["", "き", "り", "こ", "う", "ー"]
        logits = np.eye(len(tokens))[[1, 0, 3, 0, 5]] * 12
        first, _, last = support(["り", "こ", "う"], tokens, logits)
        self.assertLess(first[0], 0.01)
        self.assertEqual(first[1], "き")
        self.assertGreater(last[0], 0.99)

    def test_offsets_average_probabilities_and_the_competing_sound(self):
        """An extra blank frame or a constant logit shift cannot change a view's weight."""
        tokens = ["", "き", "り", "し"]
        first = np.log([[0.01, 0.60, 0.35, 0.04]])
        other = np.log([[0.05, 0.10, 0.10, 0.75]])
        later = np.vstack(([100, 0, 0, 0], other))
        for views in [(first, other, later, other + 20), (later, first, other, other)]:
            ((value, competitor),) = support(["き"], tokens, *views)
            self.assertAlmostEqual(value, (0.60 + 3 * 0.10) / 4)
            self.assertEqual(competitor, "し")

    def test_reduction_requires_acoustic_evidence(self):
        """Both みている and みてる are possible. Only the short form loses a beat."""
        tokens = ["", "み", "て", "い", "る"]
        for path, anchors in [
            ([1, 0, 2, 0, 3, 0, 4], [0, 1, 2, 3]),
            ([1, 0, 2, 0, 4], [0, 1, 3]),
        ]:
            logits = np.eye(len(tokens))[path] * 10
            units, positions, reduced = spoken_form(list("みている"), logits, tokens)
            self.assertEqual(positions, anchors)
            self.assertEqual(units, [tokens[i] for i in path if i])
            self.assertEqual(bool(reduced), 3 == len(anchors))

    def test_devoicing_and_missing_pitch_are_separate_from_mora_identity(self):
        """A weak す in すき may be devoiced. Missing F0 never erases a clear き."""
        for pitches in ([None, None], [None, 120]):
            result = pronunciation(
                list("すき"), pitches, [(0.02, None), (0.96, "し")], {}
            )
            self.assertIsNone(result[0]["score"])
            self.assertEqual(result[1]["score"], 96)
        self.assertEqual(
            pronunciation(["ら"], [None], [(0.1, "だ")], {})[0]["score"], 10
        )

    def test_speed_excludes_only_long_pauses_and_collapsed_beats(self):
        """Three beats cover 600 ms with a short gap and 300 ms of internal silence."""
        for offset in [0, 2.1]:
            spans = np.array([[0, 0.08], [0.08, 0.08], [0.1, 0.2], [0.5, 0.6]]) + offset
            result = pace(spans)
            self.assertEqual(result["mora"], 3)
            self.assertEqual(result["overall"], 5)
            self.assertEqual(result["articulation"], 10)
            self.assertIsNone(result["reference"])


@unittest.skipUnless(has_frontend(), "requires pyopenjtalk-plus")
class TargetTests(unittest.TestCase):
    def test_dictionary_contrasts_survive_phrase_resets(self):
        """Tokyo rain, candy and bridge have different drops before the same が."""
        text = "雨が、飴が、橋が。"
        mora = list("あめがあめがはしが")
        pattern, _, _, groups = targets(text, mora, "", None, [])
        self.assertEqual(pattern, "HLLLHHLHL")
        self.assertEqual([g["offset"] for g in groups], [0, 3, 6])
        self.assertFalse(targets(text, list("あめがあめがねこが"), "", None, [])[0])
        self.assertEqual(targets(text, mora, "L" * 9, None, [])[0], "L" * 9)
