"""Public ASR recordings have text prompts, without verified mora or accent labels."""

from collections import Counter
import importlib.util
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
import unittest
import wave

import numpy as np

from pitch_accent.evaluate import validate_labels
from pitch_accent.local_model import load_mora_model
from pitch_accent.prepare_asr import common_voice, fleurs


class FleursTests(unittest.TestCase):
    def make_split(self, root, names, split="dev", text="雨を見た。"):
        folder = root / "data/ja_jp"
        (folder / "audio").mkdir(parents=True)
        # Repeated prompt ID, different recordings. The filename is the audio key.
        (folder / f"{split}.tsv").write_text(
            f"27\t123.wav\t{text}\t雨を見た\t雨 を 見 た |\t16000\tMALE\n"
            f"27\t789.wav\t{text}\t雨を見た\t雨 を 見 た |\t32000\tFEMALE\n",
            encoding="utf-8",
        )
        with tarfile.open(folder / f"audio/{split}.tar.gz", "w:gz") as archive:
            for name in names:
                payload = io.BytesIO()
                with wave.open(payload, "wb") as audio:
                    audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                    audio.writeframes(bytes(32000 if name == "123" else 64000))
                entry = tarfile.TarInfo(f"{split}/{name}.wav")
                entry.size = payload.tell()
                payload.seek(0)
                archive.addfile(entry, payload)

    def test_multiple_readers_and_archive_order(self):
        """An article read twice must keep both takes and each take's own metadata."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_split(root, ["789", "123"])
            records = {r["audio"]: r for r in fleurs(root, "dev", root, Counter())}
            self.assertEqual(records["dev/123.wav"]["gender"], "MALE")
            self.assertEqual(records["dev/789.wav"]["gender"], "FEMALE")
            self.assertEqual(len({r["id"] for r in records.values()}), 2)
            for record in records.values():
                self.assertEqual(record["split"], "dev")
                self.assertEqual(validate_labels(record), list("あめおみた"))
                self.assertNotIn("observed_accent", record)
                self.assertNotIn("speaker", record)
                with wave.open(str(root / record["audio"])) as audio:
                    self.assertEqual(audio.getnframes(), record["duration"] * 16000)

    def test_missing_audio_cannot_pass_as_filtered_text(self):
        """Fail on an incomplete download even if the remaining prompts are valid."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_split(root, ["789"])
            with self.assertRaisesRegex(ValueError, "missing FLEURS"):
                list(fleurs(root, "dev", root, Counter()))

    def test_long_readings_only_for_acoustic_training(self):
        """A sentence beyond the interactive limit must stay whole, even across a cache hit."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            for split, extend, expected in (
                ("dev", True, 0),
                ("train", True, 2),
                ("train", False, 0),
            ):
                dest = root / f"{split}-{extend}"
                self.make_split(dest, ["123", "789"], split, "雨。" * 25)
                skipped = Counter()
                rows = list(fleurs(dest, split, dest, skipped, long_train=extend))
                self.assertEqual(len(rows), expected)
                self.assertEqual(skipped["over 48 mora"], 2 - expected)
                for row in rows:
                    self.assertEqual(row["reading"], "あめ" * 25)


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the training extra")
class TransferTests(unittest.TestCase):
    def test_joint_training_uses_long_fleurs_audio_only_for_acoustics(self):
        """A parsed but ignored FLEURS option would produce identical acoustic weights."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train").mkdir()
            source = Path(__file__).resolve().parents[1] / "japanese.wav"
            reading = "すみませんちゅーもんもいいですか"
            for name, rate, repeats in (
                ("sample.flac", 22050, 1),
                ("train/123.wav", 16000, 4),
            ):
                subprocess.run(
                    [
                        "ffmpeg",
                        "-v",
                        "error",
                        "-i",
                        str(source),
                        "-af",
                        f"atrim=start=0.9:end=4.3,aloop=loop={repeats - 1}:size=200000",
                        "-ar",
                        str(rate),
                        str(root / name),
                    ],
                    check=True,
                )
            for split in ("train", "dev"):
                row = dict(
                    id="sample",
                    split=split,
                    audio="sample.flac",
                    reading=reading,
                )
                (root / f"{split}.jsonl").write_text(json.dumps(row))
            # Four repetitions exceed the app's mora limit but fit in 15 s.
            extra = dict(
                id="fleurs-ja-train-123",
                split="train",
                audio="train/123.wav",
                reading=reading * 4,
            )
            manifest = root / "fleurs.jsonl"
            manifest.write_text(json.dumps(extra))

            def fit(name, *options):
                output = root / name
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "pitch_accent.train_kokoro",
                        str(root / "train.jsonl"),
                        str(root / "dev.jsonl"),
                        str(output),
                        "--epochs",
                        "1",
                        "--threads",
                        "1",
                        *options,
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                return load_mora_model(output)

            _, baseline, prior = fit("kokoro.npz")
            _, joint, joint_prior = fit("joint.npz", "--fleurs-train", str(manifest))
            np.testing.assert_array_equal(prior, joint_prior)
            self.assertTrue(
                any(
                    not np.array_equal(a, b)
                    for (a, _), (b, _) in zip(baseline, joint, strict=True)
                )
            )

    def test_equal_budget_and_coverage_for_either_minority(self):
        """Sampling with replacement can miss rare clips. Use all before repeating."""
        from pitch_accent.train_fleurs import sample_bands

        for n_low, n_high in ((3, 10), (10, 2)):
            low = list(range(n_low))
            high = list(range(n_low, n_low + n_high))
            for seed in range(4):
                drawn = sample_bands(low, high, random.Random(seed))
                self.assertEqual(len(drawn), n_low + n_high)
                self.assertLessEqual(abs(sum(1 if i in low else -1 for i in drawn)), 1)
                for group in (low, high):
                    counts = [drawn.count(i) for i in group]
                    self.assertLessEqual(max(counts) - min(counts), 1)

    def test_training_pitch_is_measured_and_audio_stays_in_split(self):
        """Changing a split tag on held-out audio cannot turn it into training data."""
        from pitch_accent.train_fleurs import load_fleurs

        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "train").mkdir()
            path = root / "train/123.wav"
            subprocess.run(
                [
                    "ffmpeg",
                    "-v",
                    "error",
                    "-f",
                    "lavfi",
                    "-i",
                    "sine=frequency=110:duration=2:sample_rate=16000",
                    str(path),
                ],
                check=True,
            )
            manifest = root / "train.jsonl"
            row = dict(
                id="fleurs-ja-train-123",
                split="train",
                audio="train/123.wav",
                reading="きょー" * 25,
                gender="FEMALE",
            )
            manifest.write_text(json.dumps(row))
            ((hz, (_, target)),) = load_fleurs(root, "train")
            self.assertAlmostEqual(hz, 110, delta=1)
            self.assertEqual(len(target), 50)
            (root / "train").rename(root / "test")
            row.update(audio="test/123.wav")
            manifest.write_text(json.dumps(row))
            with self.assertRaisesRegex(ValueError, "outside the FLEURS train"):
                load_fleurs(root, "train")


@unittest.skipUnless(importlib.util.find_spec("mutagen"), "requires the corpus extra")
class CommonVoiceTests(unittest.TestCase):
    def test_partial_download_never_becomes_a_training_split(self):
        """Keep unknown demographics missing and group repeat clips from one client."""
        with TemporaryDirectory() as temp:
            root = Path(temp)
            part = root / "ja_00"
            clips = part / "clips"
            clips.mkdir(parents=True)
            with (part / "test.jsonl").open("w") as records:
                for i, duration in enumerate((16, 1, 2)):
                    name = f"common_voice_ja_{i}.mp3"
                    subprocess.run(
                        [
                            "ffmpeg",
                            "-v",
                            "error",
                            "-f",
                            "lavfi",
                            "-i",
                            f"sine=frequency=170:duration={duration}",
                            str(clips / name),
                        ],
                        check=True,
                    )
                    record = dict(file_name=name, text="雨が", client_id="one", age="")
                    if i == 2:
                        record.update(age="twenties", gender="male_masculine")
                    print(json.dumps(record), file=records)
            skipped = Counter()
            rows = common_voice(root, skipped)
            first, second = next(rows), next(rows)
            self.assertEqual((first["split"], second["split"]), ("test", "test"))
            self.assertEqual(first["speaker"], second["speaker"])
            self.assertIsNone(first["age"])
            self.assertIsNone(first["gender"])
            self.assertEqual(second["age"], "twenties")
            self.assertEqual(second["gender"], "male_masculine")
            self.assertEqual(skipped["over duration limit"], 1)
            with self.assertRaisesRegex(ValueError, "9,019"):
                next(rows)
