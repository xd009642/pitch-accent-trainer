"""Extract normal-voice JVS audio with speaker-separated mora manifests from the v1 ZIP."""

import argparse
from collections import Counter
import io
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import wave
from zipfile import ZipFile

from .prepare_jsut import parse_timings
from .prepare_kokoro import KANA
from .reference import split_mora

# Freeze a stratified split of the 98 labeled speakers. Hashing utterances
# would put the same voice on both sides of the benchmark.
TEST = {9, 22, 23, 32, 47, 49, 50, 71, 73, 81, 10, 18, 24, 30, 38, 51, 55, 56, 59, 91}
DEV = {11, 31, 54, 78, 89, 8, 25, 40, 61, 72}
LABEL = re.compile(
    r"jvs_ver1/(jvs[0-9]{3})/(parallel100|nonpara30)/lab/ful/([a-zA-Z0-9_-]+)\.lab"
)


def speaker_split(speaker):
    if not re.fullmatch(r"jvs[0-9]{3}", speaker):
        raise ValueError(f"Unknown JVS speaker {speaker}")
    number = int(speaker[3:])
    if not 1 <= number <= 100 or number in (6, 28):
        raise ValueError(f"No v1 alignment set for {speaker}")
    if number in TEST:
        return "test"
    return "dev" if number in DEV else "train"


def mora_labels(lines):
    mora, phrases = parse_timings(lines, seconds=True)
    for phrase in phrases:
        start = phrase["mora_offset"]
        previous = None
        for item in mora[start : start + phrase["mora_count"]]:
            # Open JTalk marks devoiced i/u in capitals and encodes a
            # lengthened vowel as a second vowel phone with its own time.
            phone = "".join(item["phones"]).replace("I", "i").replace("U", "u")
            if phone == "cl":
                kana = "っ"
            elif phone in ("a", "i", "u", "e", "o") and phone == previous:
                kana = "ー"
            elif phone in KANA:
                kana = KANA[phone]
            else:
                raise ValueError(f"unsupported phone group {phone}")
            item["kana"] = kana
            previous = phone[-1]
    reading = "".join(m["kana"] for m in mora)
    split_mora(reading)
    return reading, mora, phrases


def rows(archive, excluded, skipped):
    names = set(archive.namelist())
    for name in sorted(names):
        match = LABEL.fullmatch(name)
        if not match:
            continue
        speaker, group, prompt = match.groups()
        split = speaker_split(speaker)
        if split == "train" and prompt in excluded:
            skipped["JSUT held-out prompt"] += 1
            continue
        wav = f"jvs_ver1/{speaker}/{group}/wav24kHz16bit/{prompt}.wav"
        if wav not in names:
            skipped["missing recording"] += 1
            continue
        try:
            reading, mora, phrases = mora_labels(
                archive.read(name).decode().splitlines()
            )
        except ValueError as exc:
            skipped[str(exc)] += 1
            continue
        yield (
            wav,
            dict(
                id=f"{speaker}-{prompt}",
                speaker=speaker,
                split=split,
                subset=group,
                prompt_id=prompt,
                reading=reading,
                mora=mora,
                phrases=phrases,
                timing_source="JVS automatic phone alignment",
            ),
        )


def prepare(archive_path, output, jsut_manifest):
    if output.exists():
        raise FileExistsError(f"Choose a new directory. {output} already exists.")
    splits = set()
    excluded = set()
    held_out = set()
    with jsut_manifest.open(encoding="utf-8") as source:
        for record in map(json.loads, source):
            splits.add(record["split"])
            if record["split"] != "train":
                excluded.add(record["id"])
                held_out.add(record["reading"])
    if splits != {"train", "dev", "test"}:
        raise ValueError(
            "Provide the complete JSUT manifest to protect its held-out prompts."
        )
    skipped = Counter()
    counts = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (
        TemporaryDirectory(dir=output.parent) as temp,
        ZipFile(archive_path) as archive,
    ):
        root = Path(temp)
        items = list(rows(archive, excluded, skipped))
        if not items:
            raise ValueError("No compatible JVS labels in the archive.")
        held_out.update(
            row["reading"]
            for _, row in items
            if row["split"] != "train" and row["subset"] == "nonpara30"
        )
        (root / "audio").mkdir()
        for split in ("train", "dev", "test"):
            with (root / f"{split}.jsonl").open("w", encoding="utf-8") as dest:
                for wav, row in items:
                    if row["split"] != split:
                        continue
                    if split == "train" and row["reading"] in held_out:
                        skipped["held-out reading"] += 1
                        continue
                    row["audio"] = f"audio/{row['id']}.wav"
                    data = archive.read(wav)
                    with wave.open(io.BytesIO(data)) as stream:
                        duration = stream.getnframes() / stream.getframerate()
                    if row["mora"][-1]["end"] > duration + 0.01:
                        skipped["alignment extends beyond WAV"] += 1
                        continue
                    (root / row["audio"]).write_bytes(data)
                    counts[split, row["subset"]] += 1
                    print(json.dumps(row, ensure_ascii=False), file=dest)
        root.rename(output)
    print(dict(counts), file=sys.stderr)
    print(f"Skipped {skipped.total()} labels. {dict(skipped)}", file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--jsut-manifest",
        required=True,
        type=Path,
        help="complete prepare_jsut JSONL to protect evaluation prompts",
    )
    args = parser.parse_args()
    prepare(args.archive, args.output, args.jsut_manifest)


if __name__ == "__main__":
    main()
