"""Prepare Japanese FLEURS and Common Voice 25 for local mora evaluation."""

import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
from tempfile import TemporaryDirectory

from .acoustics import MAX_SECONDS, RATE
from .prepare_kokoro import KANA
from .reference import prompt_reading, tokenize_mora


VOCABULARY = frozenset(KANA.values()) | {"ー"}


@lru_cache(maxsize=4096)
def pronunciation(text, *, allow_long=False):
    # IPADIC writes the particle as ヲ. The recognizer uses the spoken /o/
    # token for it. Keep the written transcript and mark readings as estimates.
    words = prompt_reading(text).split()
    reading = "".join("お" if word == "を" else word for word in words)
    try:
        units = tokenize_mora(reading)
    except ValueError:
        return None, "unresolved reading"
    if not allow_long and len(units) > 48:
        return None, "over 48 mora"
    if not VOCABULARY.issuperset(units):
        return None, "outside mora vocabulary"
    return "".join(units), None


def fleurs(root, split, output, skipped, *, long_train=False):
    folder = root / "data/ja_jp"
    # FLEURS repeats a sentence ID for different recordings. Match on filename.
    labels = {}
    for line in (folder / f"{split}.tsv").read_text(encoding="utf-8").splitlines():
        sentence, name, text, _, _, frames, gender = line.split("\t")
        if not re.fullmatch(r"[0-9]+\.wav", name) or name in labels:
            raise ValueError(f"Invalid or duplicate FLEURS clip name {name}")
        labels[name] = (sentence, text, int(frames), gender)
    audio = output / split
    audio.mkdir()
    with tarfile.open(folder / "audio" / f"{split}.tar.gz", "r|gz") as archive:
        for member in archive:
            if member.isdir():
                continue
            name = Path(member.name).name
            if not member.isfile() or name not in labels:
                raise ValueError(f"Unexpected audio entry {member.name}")
            sentence, text, frames, gender = labels.pop(name)
            if frames > RATE * MAX_SECONDS:
                skipped["over duration limit"] += 1
                continue
            reading, reason = pronunciation(
                text, allow_long=long_train and split == "train"
            )
            if reason:
                skipped[reason] += 1
                continue
            # Never extract paths or links from the archive itself.
            (audio / name).write_bytes(archive.extractfile(member).read())
            yield dict(
                id=f"fleurs-ja-{split}-{Path(name).stem}",
                audio=f"{split}/{name}",
                split=split,
                sentence_id=sentence,
                text=text,
                reading=reading,
                reading_source="MeCab IPADIC",
                gender=gender,
                duration=frames / RATE,
            )
    if labels:
        raise ValueError(f"{len(labels)} missing FLEURS clips in {split}")


def common_voice(root, skipped):
    try:
        from mutagen.mp3 import MP3
    except ImportError as error:
        raise RuntimeError(
            "Install the corpus extra for Common Voice MP3 metadata."
        ) from error

    seen = set()
    for part in sorted(root.glob("ja_[0-9][0-9]")):
        with (part / "test.jsonl").open(encoding="utf-8") as source:
            for row in map(json.loads, source):
                name = row["file_name"]
                if (
                    not re.fullmatch(r"common_voice_ja_[0-9]+\.mp3", name)
                    or name in seen
                ):
                    raise ValueError(f"Invalid or duplicate Common Voice clip {name}")
                seen.add(name)
                path = part / "clips" / name
                if not path.is_file():
                    raise ValueError(f"Missing recording {path}")
                duration = MP3(path).info.length
                if duration > MAX_SECONDS:
                    skipped["over duration limit"] += 1
                    continue
                reading, reason = pronunciation(row["text"])
                if reason:
                    skipped[reason] += 1
                    continue
                client = row["client_id"]
                yield dict(
                    id=path.stem,
                    audio=str(path.resolve()),
                    split="test",
                    text=row["text"],
                    reading=reading,
                    reading_source="MeCab IPADIC",
                    duration=duration,
                    speaker=hashlib.sha256(client.encode()).hexdigest()
                    if client
                    else None,
                    age=row.get("age") or None,
                    gender=row.get("gender") or None,
                )
    if len(seen) != 9019:
        raise ValueError(
            f"Expected 9,019 Common Voice 25 test recordings, found {len(seen)}."
        )


def prepare(corpus, root, output, *, long_train=False):
    if output.exists():
        raise FileExistsError(f"Choose a new directory. {output} exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        for split in ("train", "dev", "test") if corpus == "fleurs" else ("test",):
            skipped = Counter()
            rows = (
                fleurs(root, split, staging, skipped, long_train=long_train)
                if corpus == "fleurs"
                else common_voice(root, skipped)
            )
            count = 0
            with (staging / f"{split}.jsonl").open("w", encoding="utf-8") as dest:
                for record in rows:
                    print(json.dumps(record, ensure_ascii=False), file=dest)
                    count += 1
            if not count:
                raise ValueError(f"No usable recordings for {split}")
            print(f"{split} kept {count}, skipped {dict(skipped)}", file=sys.stderr)
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["fleurs", "cv25"])
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--long-train",
        action="store_true",
        help="allow FLEURS training readings beyond the app's 48-mora limit",
    )
    args = parser.parse_args()
    if args.long_train and args.corpus != "fleurs":
        parser.error("--long-train requires a FLEURS training split.")
    try:
        prepare(args.corpus, args.root, args.output, long_train=args.long_train)
    except (OSError, ValueError, RuntimeError, tarfile.TarError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
