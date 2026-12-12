from io import BytesIO
import subprocess
import unittest
import wave

import numpy as np

from pitch_accent.acoustics import RATE, decode, trim
from pitch_accent.analysis import analyze
from pitch_accent.prosody import estimate_accent
from pitch_accent.reference import template, split_mora
from pitch_accent.acoustics import resample_template


class ProsodyTests(unittest.TestCase):
    def test_withheld_mora_and_flat_measurements_leave_the_estimate_uncertain(self):
        """An unvoiced boundary can hide the difference between two medial accents."""
        self.assertIsNone(estimate_accent([100, 125, None, 100]))
        self.assertIsNone(estimate_accent([100, 101, 102]))
        self.assertIsNone(estimate_accent([155, 100, 155, 100]))
        self.assertEqual(
            estimate_accent([240, 300, 303, 242], particle=True),
            {"levels": "LHHL", "candidates": [3]},
        )

    def test_speech_alignment_keeps_the_particle_in_the_accent_evidence(self):
        """The same LH word recording is ambiguous until the intended particle follows."""
        words = [("あめが", "HLL", [1]), ("あめが", "LHH", [0]), ("はしが", "LHL", [2])]
        for reading, levels, candidates in words:
            with self.subTest(reading=reading, levels=levels):
                clips = []
                for kana, level in zip(reading, levels, strict=True):
                    pitch_setting = "66" if level == "H" else "32"
                    recording = subprocess.run(
                        [
                            "espeak-ng",
                            "-v",
                            "ja",
                            "-p",
                            pitch_setting,
                            "--stdout",
                            kana,
                        ],
                        check=True,
                        capture_output=True,
                    ).stdout
                    clip, _ = trim(decode(recording))
                    clips.append(clip)

                result = analyze(
                    encode_wave(clips), reading=reading, particle=True, target=levels
                )
                self.assertEqual(
                    result["accent"], {"levels": levels, "candidates": candidates}
                )
                self.assertTrue(
                    all(pair["match"] is True for pair in result["feedback"])
                )
                if candidates == [2]:
                    result = analyze(encode_wave(clips[:-1]), reading=reading[:-1])
                    self.assertEqual(
                        result["accent"], {"levels": "LH", "candidates": [0, 2]}
                    )

    def test_detached_particle_does_not_confirm_a_pitch_drop(self):
        """Pronouncing が in a new phrase cannot disambiguate flat and final accent."""

        def clip(text):
            audio, rate, edges = template(split_mora(text))
            return resample_template(audio, rate)[: round(edges[-1] * RATE)]

        word, particle = clip("あめ"), clip("が")
        for pause in [0, RATE // 2]:
            result = analyze(
                encode_wave([word, np.zeros(pause), particle]),
                reading="あめが",
                target="LHL",
                particle=True,
            )
            self.assertIsNone(result["alignment_warning"])
            self.assertEqual(len(result["mora"]), 3)
            if pause:
                self.assertIsNone(result["drop"])
                self.assertIsNone(result["accent"])
                self.assertEqual(result["feedback"], [])
                self.assertIn("pause", result["coaching_note"])
            else:
                self.assertEqual(len(result["feedback"]), 2)


def encode_wave(clips):
    buffer = BytesIO()
    with wave.open(buffer, "wb") as output:
        output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        output.writeframes((np.concatenate(clips) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()
