import json
import os
from pathlib import Path
from shutil import which
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np

from pitch_accent.acoustics import RATE, decode
from pitch_accent.reference import EXAMPLE

ROOT = Path(__file__).resolve().parents[1]


class CaptureTests(unittest.TestCase):
    @unittest.skipUnless(which("arecord"), "ALSA arecord is unavailable")
    def test_record_command_runs_through_alsa_capture_and_analysis(self):
        """The real recorder delivers sample bytes, duration and expected mora via its PCM input."""
        with TemporaryDirectory() as directory:
            folder = Path(directory)
            config = folder / "asound.conf"
            source = folder / "input.raw"
            captured = folder / "take.wav"
            signal = decode((ROOT / "japanese.wav").read_bytes())
            samples = np.rint(np.pad(signal, (0, 6 * RATE - signal.size)) * 32768)
            raw = samples.astype("<i2").tobytes()
            source.write_bytes(raw)
            config.write_text(
                "pcm.pitch_fixture {\n"
                "  type file\n"
                "  slave.pcm { type null }\n"
                "  file /dev/null\n"
                f'  infile "{source}"\n'
                "  format raw\n"
                "}\n",
                encoding="utf-8",
            )
            run = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pitch_accent",
                    "record",
                    "--device",
                    "pitch_fixture",
                    "--seconds",
                    "6",
                    "--save-wav",
                    str(captured),
                    "--prompt",
                    EXAMPLE,
                    "--json",
                ],
                cwd=ROOT,
                env=dict(os.environ, ALSA_CONFIG_PATH=str(config)),
                capture_output=True,
                text=True,
                timeout=18,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(run.stdout)
            self.assertEqual(result["duration"], 6.0)
            self.assertEqual(result["reading"], "すみませんちゅーもんもいいですか")
            self.assertEqual(len(result["mora"]), 15)
            self.assertIsNone(result["alignment_warning"])
            with wave.open(str(captured), "rb") as audio:
                self.assertEqual(audio.getframerate(), RATE)
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getsampwidth(), 2)
                self.assertEqual(audio.readframes(audio.getnframes()), raw)

    def test_record_rejects_an_invalid_duration_before_touching_device(self):
        run = subprocess.run(
            [
                sys.executable,
                "-m",
                "pitch_accent",
                "record",
                "--device",
                "unused",
                "--seconds",
                "0",
                "--reading",
                "あめ",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=4,
        )
        self.assertEqual(run.returncode, 1)
        self.assertIn("between 1 and 15 seconds", run.stderr)
        self.assertEqual(run.stdout, "")
        self.assertNotIn("Recording", run.stderr)
