"""Speech preprocessing contracts for a mixed Kokoro and JSUT experiment."""

import importlib.util
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from pitch_accent.prepare_jsut import jsut_split, spoken_mora

SAMPLE = Path(__file__).resolve().parents[1] / "japanese.wav"


class JsutTrainingTests(unittest.TestCase):
    def test_spelling_follows_confirmed_phones(self):
        """BASIC5000_0001 writes を for /o/. Preserve a distinct /wo/ if annotated."""
        self.assertEqual(spoken_mora("を", ["o"]), "お")
        self.assertEqual(spoken_mora("を", ["w", "o"]), "を")
        self.assertEqual(spoken_mora("づ", ["z", "u"]), "ず")
        self.assertEqual(spoken_mora("ー", ["o"]), "ー")

    def test_split_is_stable_across_transcription_formatting(self):
        """Freeze the held-out groups even if punctuation or the source file order changes."""
        # First 8 digits of sha256sum on the normalized reading, modulo ten.
        self.assertEqual(jsut_split("おちゃ"), "test")  # b1a50b20
        self.assertEqual(jsut_split("オ、チャ。"), "test")
        self.assertEqual(jsut_split("あめが"), "dev")  # 747f02dd
        self.assertEqual(
            jsut_split("すみませんちゅーもんもいいですか"), "train"
        )  # 4d16a0c6

    @unittest.skipUnless(
        importlib.util.find_spec("torch"), "requires the training extra"
    )
    def test_jsut_features_follow_inference_and_holdouts_stay_out(self):
        """A 48 kHz WAV must use the runtime frequency bands and the speaker's full duration."""
        from pitch_accent.acoustics import decode
        from pitch_accent.local_model import features
        from pitch_accent.train_kokoro import TOKENS, dataset

        with TemporaryDirectory() as folder:
            wav = Path(folder) / "fixture.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-i",
                    str(SAMPLE),
                    "-ac",
                    "1",
                    "-ar",
                    "48000",
                    str(wav),
                ],
                check=True,
            )
            manifest = Path(folder) / "fixture.jsonl"
            row = dict(
                id="sample",
                speaker="JSUT",
                reading="すみません、ちゅーもんもいいですか",
                split="train",
                audio=wav.name,
            )
            manifest.write_text(json.dumps(row) + "\n")
            ((mel, target),) = dataset(manifest, "train", jsut=True)
            np.testing.assert_allclose(
                mel.numpy(), features(decode(wav.read_bytes())), rtol=0.001, atol=1e-5
            )
            self.assertEqual(
                [TOKENS[i] for i in target],
                "す み ま せ ん ちゅ ー も ん も い い で す か".split(),
            )

            for split in ("test", "train"):
                row.update(reading="おちゃ", split=split)
                manifest.write_text(json.dumps(row) + "\n")
                with self.assertRaisesRegex(ValueError, "split"):
                    dataset(manifest, "train", jsut=True)
