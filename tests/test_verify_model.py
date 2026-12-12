import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]


class VerifyModelTests(unittest.TestCase):
    def test_missing_checkpoint_has_separate_errors_for_each_mode(self):
        """A valid WAV and prompt still fail the check if the requested model is absent."""
        with TemporaryDirectory() as folder:
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pitch_accent.verify_model",
                    "japanese.wav",
                    "--reading",
                    "すみませんちゅーもんもいいですか",
                    "--zipa-dir",
                    folder,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=12,
            )

        self.assertEqual(result.returncode, 1)
        report = json.loads(result.stdout)
        self.assertFalse(report["checks_passed"])
        for mode in ("known_reading", "open_recognition"):
            self.assertFalse(report[mode]["ok"])
            self.assertIn("model.int8.onnx", report[mode]["error"])
