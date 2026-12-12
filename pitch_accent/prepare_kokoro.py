"""Convert Kokoro Speech v1.3 phone transcripts to a local practice manifest."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

from .reference import split_mora

# One row per onset, columns a i u e o. Keep unusual loan readings distinct.
ROWS = {
    "": "あいうえお",
    "k": "かきくけこ",
    "g": "がぎぐげご",
    "s": "さ-すせそ",
    "z": "ざ-ずぜぞ",
    "t": "た--てと",
    "d": "だ--でど",
    "n": "なにぬねの",
    "h": "はひ-へほ",
    "b": "ばびぶべぼ",
    "p": "ぱぴぷぺぽ",
    "m": "まみむめも",
    "y": "や-ゆ-よ",
    "r": "らりるれろ",
    "w": "わ----",
}
KANA = {
    onset + vowel: kana
    for onset, row in ROWS.items()
    for vowel, kana in zip("aiueo", row, strict=True)
    if kana != "-"
}
for onset, base in zip(
    "ky gy sh j ch ny hy by py my ry".split(), "きぎしじちにひびぴみり", strict=True
):
    for vowel, suffix in zip("auo", "ゃゅょ", strict=True):
        KANA[onset + vowel] = base + suffix
KANA.update(
    dict(
        shi="し",
        ji="じ",
        chi="ち",
        tsu="つ",
        fu="ふ",
        fa="ふぁ",
        fi="ふぃ",
        fe="ふぇ",
        fo="ふぉ",
        wi="うぃ",
        we="うぇ",
        wo="うぉ",
        ti="てぃ",
        di="でぃ",
        she="しぇ",
        je="じぇ",
        che="ちぇ",
        N="ん",
        q="っ",
    )
)

ONSETS = {syllable[:-1] for syllable in KANA if len(syllable) > 1}
VOWELS = frozenset("aiueo")

DEV = "caucasus-no-hagetaka-by-yoshio-toyoshima"
TEST = "gongitsune-by-nankichi-niimi"


def phone_reading(transcript):
    mora = []
    onset = ""
    for token in transcript.split():
        if token in {"_", ".", ",", "?", "!"} and not onset:
            continue
        if token in {"N", "q"} and not onset:
            mora.append(KANA[token])
        elif token.removesuffix(":") in VOWELS:
            key = onset + token.removesuffix(":")
            if key not in KANA:
                raise ValueError(f"Unknown syllable {key}")
            mora.append(KANA[key])
            if token.endswith(":"):
                mora.append("ー")
            onset = ""
        elif token in ONSETS and not onset:
            onset = token
        else:
            raise ValueError(f"Unexpected phone {token} after {onset}")
    if onset:
        raise ValueError(f"Missing vowel after {onset}")
    return "".join(split_mora("".join(mora)))


def records(root, split):
    skipped = Counter()
    seen = set()
    rows = []
    with (root / "metadata.csv").open(encoding="utf-8") as source:
        for line in source:
            uid, text, phones = line.strip().split("|")
            book = uid.rsplit("-", 1)[0]
            group = {DEV: "dev", TEST: "test"}.get(book, "train")
            if split != "all" and split != group:
                continue
            if uid in seen or Path(uid).name != uid:
                raise ValueError(f"Invalid or duplicate ID {uid}")
            seen.add(uid)
            audio = root / "wavs" / (uid + ".flac")
            try:
                reading = phone_reading(phones)
            except ValueError as exc:
                skipped[str(exc)] += 1
                continue
            if not audio.is_file():
                raise FileNotFoundError(audio)
            rows.append(
                dict(id=uid, audio=str(audio), text=text, reading=reading, split=group)
            )
    if skipped:
        print(f"Skipped {sum(skipped.values())} rows: {dict(skipped)}", file=sys.stderr)
    random.Random(42).shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--split", choices=["all", "train", "dev", "test"], default="all"
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    for row in records(args.root.resolve(), args.split)[: args.limit]:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
