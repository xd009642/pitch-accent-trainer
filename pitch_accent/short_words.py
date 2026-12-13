"""Extract short Japanese words from the speaker-separated JVS manifests."""

import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .acoustics import RATE, decode, pcm_wav
from .prepare_jvs import speaker_split
from .reference import prompt_reading, split_mora


def word_spans(mora, reading):
    """Map MeCab word boundaries only if every phone-derived mora agrees."""
    words = [split_mora(word) for word in reading.split()]
    if [k for word in words for k in word] != [m["kana"] for m in mora]:
        return
    start = 0
    for word in words:
        stop = start + len(word)
        if 2 <= len(word) <= 4 and word[-1] != "っ":
            group = mora[start:stop]
            if all(b["start"] == a["end"] for a, b in zip(group, group[1:])):
                yield start, "".join(word), group[0]["start"], group[-1]["end"]
        start = stop


def extract(root, archive, output):
    output.mkdir(parents=True, exist_ok=False)
    texts = {}
    # Nonparallel speech avoids repeated readings of the same script across speakers.
    for split in ("train", "dev", "test"):
        counts = Counter()
        with (
            (root / f"{split}.jsonl").open() as source,
            (output / f"{split}.jsonl").open("w") as dest,
        ):
            for row in map(json.loads, source):
                if row["subset"] != "nonpara30":
                    continue
                speaker = row["speaker"]
                if speaker_split(speaker) != split or row["split"] != split:
                    raise ValueError(f"Unexpected speaker or split for {row['id']}")
                if speaker not in texts:
                    path = f"jvs_ver1/{speaker}/nonpara30/transcripts_utf8.txt"
                    lines = archive.read(path).decode().splitlines()
                    texts[speaker] = dict(line.split(":", 1) for line in lines if line)
                text = texts[speaker][row["prompt_id"]]
                reading = prompt_reading(text)
                try:
                    spans = list(word_spans(row["mora"], reading))
                except ValueError:
                    counts["unsupported"] += 1
                    continue
                if not spans:
                    continue
                audio = decode((root / row["audio"]).read_bytes())
                counts["sources"] += 1
                for offset, word, start, end in spans:
                    key = f"{row['id']}-{offset}"
                    # Fade inside the aligned word to avoid a hard edge without adding adjacent speech.
                    clip = audio[round(start * RATE) : round(end * RATE)].copy()
                    fade = min(len(clip) // 2, RATE // 200)
                    ramp = np.linspace(0, 1, fade)
                    clip[:fade] *= ramp
                    clip[-fade:] *= ramp[::-1]
                    path = output / f"{key}.wav"
                    path.write_bytes(pcm_wav(np.pad(clip, RATE // 5), RATE))
                    record = dict(
                        id=key,
                        audio=path.name,
                        reading=word,
                        split=split,
                        speaker=speaker,
                        source=row["id"],
                        start=start,
                        end=end,
                    )
                    print(json.dumps(record, ensure_ascii=False), file=dest)
                    counts["crops"] += 1
        print(split, dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest_dir", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        extract(args.manifest_dir, archive, args.output)
