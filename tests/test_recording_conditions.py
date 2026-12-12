"""Recording variations must leave identity, time base and labels comparable."""

from shutil import which
import subprocess
import unittest

import numpy as np

from pitch_accent.acoustics import RATE
from pitch_accent.recording_conditions import condition, fill_pitch, suppress_noise
from pitch_accent.condition_report import edit_stats


class RecordingConditionTests(unittest.TestCase):
    def test_noise_power_and_paired_realization(self):
        """Use 25 ms frames with known RMS. Quiet margins should not dilute the noise."""
        for margin in (0, 4000):
            t = np.arange(RATE) / RATE
            audio = np.pad(0.1 * np.sin(2 * np.pi * 120 * t), (margin, margin)).astype(
                "f"
            )
            residuals = []
            for snr in (10, 20):
                changed = condition(audio, f"noise{snr}", 81)
                residuals.append(changed - audio)
                measured = 10 * np.log10(0.005 / np.mean((changed - audio) ** 2))
                self.assertAlmostEqual(measured, snr, places=3)
            np.testing.assert_allclose(
                residuals[0], residuals[1] * np.sqrt(10), atol=2e-7
            )

    def test_band_limits_separate_bass_from_treble_loss(self):
        """Swapping the isolated filters would reverse the diagnosis. Allow different roll-offs."""
        t = np.arange(RATE) / RATE
        tones = np.sin(2 * np.pi * np.outer([110, 1000, 6500], t))
        audio = 0.1 * tones.sum(axis=0)
        for name, passed in [
            ("band", [False, True, False]),
            ("highpass", [False, True, True]),
            ("lowpass", [True, True, False]),
            ("widebass", [True, True, False]),
        ]:
            result = condition(audio, name, 1)
            gains = (tones @ result) / (tones @ audio)
            for gain, audible in zip(gains, passed, strict=True):
                if audible:
                    self.assertGreater(gain, 0.85, name)
                else:
                    self.assertLess(abs(gain), 0.15, name)

    @unittest.skipUnless(
        which("ffmpeg")
        and b"libopus"
        in subprocess.check_output(["ffmpeg", "-hide_banner", "-encoders"]),
        "libopus required",
    )
    def test_impulse_survives_codec_and_filter_delay(self):
        """A timing mismatch would shift every pitch window for a short take."""
        rng = np.random.default_rng(135)
        x = np.zeros(17631, "f")
        x[2000:6000] = rng.normal(0, 0.08, 4000)
        for name in ("opus", "band", "room", "combined"):
            y = condition(x, name, 123)
            self.assertEqual(len(y), len(x))
            corr = np.correlate(y[1800:6200], x[2000:6000], mode="valid")
            self.assertLessEqual(abs(corr.argmax() - 200), 1)

    def test_recovery_respects_measured_pitch_and_closures(self):
        """A second pass may recover an unmeasured vowel only inside its own span."""
        row = {"mora": [{"kana": k} for k in "あって"]}
        for hz in [110, 205]:
            t = np.arange(RATE) / RATE
            ref = (0.1 * np.sin(2 * np.pi * hz * t) * ((t > 0.15) & (t < 0.85))).astype(
                "f"
            )
            x = condition(ref, "noise20", 7)
            data = dict(
                hz=np.array([hz + 10, np.nan, np.nan]),
                spans=np.array([[0.15, 0.35], [0.35, 0.5], [0.5, 0.8]]),
                warning=False,
                median=hz,
            )
            y = fill_pitch(x, row, data)
            self.assertEqual(y[0], hz + 10)
            self.assertTrue(np.isnan(y[1]))
            self.assertAlmostEqual(y[2], hz, delta=3)
            np.testing.assert_array_equal(suppress_noise(ref), ref)
            np.testing.assert_array_equal(
                fill_pitch(x, row, dict(data, warning=True)), data["hz"]
            )

    def test_dropouts_cannot_inflate_common_pair_comparison(self):
        """Abstaining on the difficult pair must remove it on both sides of the comparison."""
        rows = [
            dict(
                kind="pitch",
                clean=[2, 1],
                noisy=[None, 1],
                filtered=[2, 1],
                recovered=[2, 1],
            ),
            dict(
                kind="pitch",
                clean=[0, 1],
                noisy=[0, 1],
                filtered=[0, 1],
                recovered=[0, 1],
            ),
        ]
        result = edit_stats(rows, "pitch", 0.5)
        self.assertEqual(result["common"], 1)
        self.assertEqual(result["clean"]["common_auc"], 1)
        self.assertEqual(result["clean"]["auc"], 0.5)
