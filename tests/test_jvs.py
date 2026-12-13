"""JVS automatic timing, speaker isolation and label provenance."""

import importlib.util
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import wave
from zipfile import ZipFile

from pitch_accent.phrase_data import jvs_phrases
from pitch_accent.prepare_jvs import mora_labels, prepare
from pitch_accent.reference import split_mora, tokenize_mora
from pitch_accent.short_words import word_spans


LABELS = """0.00000 0.10000 x^x-sil+ky=x
0.10000 0.17000 x^x-ky+o=x/A:-1+1+2/F:2_2#0_xx@1_2
0.17000 0.23000 x^x-o+o=x/A:-1+1+2/F:2_2#0_xx@1_2
0.23000 0.34000 x^x-o+pau=x/A:0+2+1/F:2_2#0_xx@1_2
0.34000 0.55000 x^x-pau+o=x
0.55000 0.65000 x^x-o+sh=x/A:0+1+2/F:2_1#0_xx@1_1
0.65000 0.71000 x^x-sh+I=x/A:1+2+1/F:2_1#0_xx@1_1
0.71000 0.79000 x^x-I+sil=x/A:1+2+1/F:2_1#0_xx@1_1
0.79000 1.00000 x^x-sil+x=x"""


def wav(seconds):
    data = BytesIO()
    with wave.open(data, "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(2 * round(24000 * seconds)))
    return data.getvalue()


class JvsTests(unittest.TestCase):
    def test_seconds_and_devoicing_preserve_mora(self):
        """A repeated vowel can lengthen きょ, while a new phrase starts on its own お."""
        for vowel in ["I", "i"]:
            reading, mora, phrases = mora_labels(
                LABELS.replace("-I+", "-" + vowel + "+").splitlines()
            )
            self.assertEqual(reading, "きょーおし")
            self.assertEqual(
                [(m["start"], m["end"]) for m in mora],
                [(0.10, 0.23), (0.23, 0.34), (0.55, 0.65), (0.65, 0.79)],
            )
            self.assertEqual([p["mora_offset"] for p in phrases], [0, 2])

    def test_word_crops_require_continuous_matching_mora(self):
        """Count きょ once and preserve lexical boundaries, even beside a pause."""
        _, mora, _ = mora_labels(LABELS.splitlines())
        self.assertEqual(
            list(word_spans(mora, "きょー おし")),
            [(0, "きょー", 0.10, 0.34), (2, "おし", 0.55, 0.79)],
        )
        self.assertEqual(list(word_spans(mora, "きよー おし")), [])
        self.assertEqual(list(word_spans(mora, "きょーおし")), [])
        self.assertEqual(
            list(word_spans(mora, "きょー お し")), [(0, "きょー", 0.10, 0.34)]
        )

    def test_archive_excludes_leaks_and_incomplete_audio(self):
        """Shared prompts may span speakers, but nonparallel readings and held-out JSUT IDs may not enter training."""
        with TemporaryDirectory() as temp:
            path = Path(temp)
            source = path / "corpus.zip"
            with ZipFile(source, "w") as archive:

                def add(speaker, prompt, labels, seconds=1.0, subset="parallel100"):
                    prefix = f"jvs_ver1/{speaker}/{subset}"
                    archive.writestr(f"{prefix}/lab/ful/{prompt}.lab", labels)
                    archive.writestr(
                        f"{prefix}/wav24kHz16bit/{prompt}.wav", wav(seconds)
                    )

                add("jvs001", "shared", LABELS)
                add("jvs009", "shared", LABELS)
                add("jvs001", "short", LABELS, seconds=0.5)
                add("jvs001", "BASIC5000_0002", LABELS, subset="nonpara30")
                other = LABELS.replace("-ky+", "-k+")
                add("jvs001", "repeated", other, subset="nonpara30")
                add("jvs011", "other", other, subset="nonpara30")
            jsut = path / "jsut.jsonl"
            jsut.write_text(
                "".join(
                    json.dumps(dict(id=f"BASIC5000_{i:04d}", split=split, reading=kana))
                    + "\n"
                    for i, (split, kana) in enumerate(
                        [("train", "みず"), ("dev", "あめが"), ("test", "おちゃ")], 1
                    )
                )
            )
            dest = path / "data"
            prepare(source, dest, jsut)
            training_ids = [
                json.loads(line)["id"]
                for line in (dest / "train.jsonl").read_text().splitlines()
            ]
            self.assertEqual(training_ids, ["jvs001-shared"])
            test = json.loads((dest / "test.jsonl").read_text())
            self.assertEqual(test["id"], "jvs009-shared")
            examples = jvs_phrases(test, dest)
            self.assertEqual([e["template_drop"] for e in examples], [0, 1])
            self.assertFalse(
                any("internal_drop" in e or "observed_accent" in e for e in examples)
            )
            with self.assertRaisesRegex(ValueError, "speaker split"):
                jvs_phrases(dict(test, split="train"), dest)

    @unittest.skipUnless(importlib.util.find_spec("torch"), "requires training extras")
    def test_training_rechecks_speaker_on_relabelled_data(self):
        """A copied test recording cannot enter training by changing only the split field."""
        from pitch_accent.train_kokoro import dataset, TOKENS
        from pitch_accent.train_accent import jvs_rows

        with TemporaryDirectory() as temp:
            path = Path(temp)
            (path / "sample.wav").write_bytes(wav(1))
            manifest = path / "manifest.jsonl"
            row = dict(
                id="jvs009-example",
                speaker="jvs009",
                split="train",
                reading="きょー",
                audio="sample.wav",
            )
            manifest.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "speaker split"):
                dataset(manifest, "train", jvs=True)
            with self.assertRaisesRegex(ValueError, "speaker split"):
                jvs_rows(manifest, "train")
            row.update(id="jvs001-example", speaker="jvs001")
            manifest.write_text(json.dumps(row) + "\n")
            ((mel, target),) = dataset(manifest, "train", jvs=True)
            self.assertEqual(len(mel), 101)
            self.assertEqual([TOKENS[i] for i in target], ["きょ", "ー"])

    def test_long_hypotheses_count_all_edits(self):
        """The 48-mora practice prompt limit must not truncate an insertion at position 49."""
        text = "きょー" * 24
        self.assertEqual(len(split_mora(text)), 48)
        self.assertEqual(tokenize_mora(text + "し"), split_mora(text) + ["し"])
        with self.assertRaisesRegex(ValueError, "48"):
            split_mora(text + "し")
