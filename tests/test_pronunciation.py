"""Check the audio interventions and separation of tuning from evaluation."""

from shutil import which
import subprocess
import unittest

import numpy as np

from pitch_accent.acoustics import RATE
from pitch_accent.analysis import MOVEMENT_THRESHOLD
from pitch_accent.pronunciation_edits import (
    candidates,
    shift_pitch,
    shorten,
    transplant,
)
from pitch_accent.pronunciation_study import auc, thresholds
from pitch_accent.pronunciation_model import FEATURES, context, fit_probe, probe_scores


class PronunciationStudyTests(unittest.TestCase):
    def test_duration_and_transplant_preserve_outside_samples(self):
        """The next mora must shift in time without changing its waveform."""
        audio = np.random.default_rng(4).normal(size=RATE).astype("f")
        unit = dict(start=0.1, end=0.3)
        for modified, removed in [
            (shorten(audio, unit, 0.7), 2240),
            (transplant(audio, unit, audio[8000:10400]), 800),
        ]:
            self.assertEqual(len(modified), RATE - removed)
            np.testing.assert_array_equal(modified[:1600], audio[:1600])
            np.testing.assert_array_equal(modified[4800 - removed :], audio[4800:])

    @unittest.skipUnless(
        which("ffmpeg")
        and b" rubberband "
        in subprocess.check_output(["ffmpeg", "-hide_banner", "-filters"]),
        "FFmpeg rubberband filter required",
    )
    def test_pitch_shift_uses_semitones_and_preserves_timing(self):
        """Measure the tone independently of the tracker used by the experiment."""
        for hz, shift in [(110, 5), (220, -5), (110, -5), (220, 5)]:
            audio = 0.1 * np.sin(2 * np.pi * hz * np.arange(RATE) / RATE).astype("f")
            out = shift_pitch(audio, dict(start=0.3, end=0.7), shift)
            np.testing.assert_array_equal(out[:4800], audio[:4800])
            np.testing.assert_array_equal(out[11200:], audio[11200:])
            segment = out[5600:10400]
            peak = (
                np.argmax(
                    np.abs(np.fft.rfft(segment * np.hanning(len(segment)), 4 * RATE))
                )
                / 4
            )
            # Evaluate error in the same units at both registers. The edit
            # must stay within a quarter of the feedback movement threshold.
            self.assertAlmostEqual(
                12 * np.log2(peak / hz), shift, delta=MOVEMENT_THRESHOLD / 4
            )

    def test_donors_stay_within_voice_and_split(self):
        """The same speaker may have takes in other splits. Neither key alone suffices."""

        def row(name, speaker, split, kana):
            return dict(
                id=name,
                speaker=speaker,
                split=split,
                mora=[dict(kana=kana, start=0, end=0.10, phones=["a"])],
                phrases=[dict(mora_offset=0, mora_count=1, hts_accent=1)],
            )

        rows = [
            row("a", "A", "test", "ら"),
            row("b", "A", "test", "ら"),
            row("c", "B", "test", "だ"),
            row("d", "A", "train", "だ"),
        ]
        self.assertEqual(list(candidates(rows)), [])
        rows.append(row("e", "A", "test", "だ"))
        for seed in (0, 42):
            edits = list(candidates(rows, seed))
            self.assertEqual(len(edits), 2)
            for t in edits:
                sham, swap = t["edit"]
                self.assertEqual({sham[0], t["id"]}, {"a", "b"})
                self.assertEqual(swap[0], "e")

    def test_thresholds_ignore_test_speakers_and_alignment_warnings(self):
        """Only usable development recordings can calibrate a cutoff."""
        for held_out in (-10, 100):
            records = [
                dict(kind=k, split=s, warning=warn, scores=[value] * 3)
                for k in FEATURES
                for s, warn, value in [
                    ("dev", False, 1.0),
                    ("dev", True, 5.0),
                    ("test", False, held_out),
                ]
            ]
            for cutoff in thresholds(records).values():
                np.testing.assert_array_equal(cutoff[1:], [1.0, 1.0])

    def test_relative_pitch_and_phrase_boundaries_across_voices(self):
        """Tempo and register apply to the whole take. A pitch reset is not a within-phrase fall."""
        row = dict(
            phrases=[dict(mora_count=2, hts_accent=0), dict(mora_count=1, hts_accent=1)]
        )
        for hz, step in ((105, 0.14), (210, 0.08)):
            data = dict(
                median=hz,
                hz=hz * np.array([1.0, 2**0.25, 1.0]),
                spans=np.array([[0, 1], [1, 2], [2, 3]]) * step,
            )
            x, y = context(row, data)
            self.assertEqual(len(x), 3)
            np.testing.assert_allclose(np.exp(y[:, 0]), step)
            np.testing.assert_allclose(y[:, -2], [0, 3, 0])
            np.testing.assert_allclose(y[:, -1], [np.nan, 3, np.nan])

    def test_missing_measurement_and_ties(self):
        """No pitch means abstention. An exact tie contributes half a win."""
        self.assertAlmostEqual(
            auc(np.array([2.0, 1.0, np.nan]), np.array([1.0, 0.0])), 0.875
        )
        self.assertIsNone(auc(np.array([np.nan]), np.array([0.0])))
        x = np.array([[1.0, 2.0], [3.0, 2.0], [1.0, np.nan], [4.0, 2.0]])
        model = fit_probe(x, np.array([0.0, 1.0, 0.0, 1.0]))
        scores = probe_scores(x, model)
        self.assertTrue(np.isfinite(scores).all())
        self.assertLess(scores[2], scores[1])
