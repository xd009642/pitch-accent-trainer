"""Estimate IPADIC-style long vowel spelling from training text."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from .ctc import VOWEL_STRETCH
from .reference import tokenize_mora


def training_rows(path):
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["split"] != "train":
                raise ValueError(f"{row['id']} is outside the training split.")
            yield row


def readings(root, transcript):
    text = [
        row["text"].replace(" ", "")
        for source in ("kokoro", "fleurs")
        for row in training_rows(root / source / "train.jsonl")
    ]
    ids = {row["id"] for row in training_rows(root / "jsut/train.jsonl")}
    for line in transcript.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition(":")
        if key in ids:
            text.append(value)
    for i in range(0, len(text), 500):
        result = subprocess.run(
            ["mecab", "-F", "%f[8] ", "-U", "%m ", "-E", r"\n"],
            input="\n".join(text[i : i + 500]) + "\n",
            encoding="utf-8",
            check=True,
            capture_output=True,
        )
        for line in result.stdout.splitlines():
            try:
                yield tokenize_mora(
                    "".join("お" if p == "ヲ" else p for p in line.split())
                )
            except ValueError:
                # Names or numbers with no kana pronunciation are not evidence.
                continue


def options(units, i):
    vowels = VOWEL_STRETCH.get(units[i - 1][-1], "")
    if not vowels or units[i] not in ("ー", *vowels):
        return ()
    return ("ー", *vowels)


def contexts(units, i):
    for left, right in (
        (1, 0),
        (2, 0),
        (1, 1),
        (3, 0),
        (2, 1),
        (1, 2),
        (3, 1),
        (2, 2),
        (3, 2),
        (4, 3),
    ):
        before = "".join(units[max(0, i - left) : i])
        after = "".join(units[i + 1 : i + 1 + right])
        yield before + "|" + after


def spell(heard, table):
    if not heard:
        return heard
    units = tokenize_mora(heard)
    out = units.copy()
    for i in range(1, len(units)):
        alternatives = options(units, i)
        if not alternatives:
            continue
        # Each larger context receives three pseudo-counts from the smaller one.
        prior = np.ones(len(alternatives))
        for key in contexts(units, i):
            if key in table:
                counts = np.array([table[key].get(k, 0) for k in alternatives])
                prior = counts + 3 * (prior / prior.sum())
        if prior.max() / prior.sum() > 0.98:
            out[i] = alternatives[prior.argmax()]
    return "".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("jsut_transcript", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = defaultdict(Counter)
    for units in readings(args.data, args.jsut_transcript):
        for i in range(1, len(units)):
            if options(units, i):
                for key in contexts(units, i):
                    table[key][units[i]] += 1
    with gzip.open(args.output, "xt", encoding="utf-8") as stream:
        json.dump(table, stream, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    main()
