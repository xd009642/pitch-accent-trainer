"""Matched waveform interventions. Only the editor sees corpus timestamps."""

import argparse
from collections import defaultdict, Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import random
import subprocess

import numpy as np

from .acoustics import RATE
from .pronunciation_data import extract, phrase_levels

# Vowel-matched consonant substitutions. These are category changes, not
# imitations of the articulations of any particular group of learners.
SUBSTITUTES = dict(zip("らりるれろ", "だじぬでど", strict=True))


def edges(unit):
    return round(unit["start"] * RATE), round(unit["end"] * RATE)


def shorten(audio, unit, fraction):
    a, b = edges(unit)
    cut = round((b - a) * fraction)
    fade = round(0.005 * RATE)
    i = (a + b - cut - fade) // 2
    weight = np.linspace(0, 1, fade)
    joint = (
        audio[i : i + fade] * (1 - weight) + audio[i + cut : i + cut + fade] * weight
    )
    return np.concatenate((audio[:i], joint, audio[i + cut + fade :])).astype(
        np.float32
    )


def transplant(audio, unit, patch):
    """Match gain and fade the two edges without modifying the surrounding words."""
    a, b = edges(unit)
    original = audio[a:b]
    scale = np.linalg.norm(original) / np.linalg.norm(patch)
    fade = round(0.008 * RATE)
    weight = np.linspace(0, 1, fade)
    new = patch * scale
    new[:fade] = original[:fade] * (1 - weight) + new[:fade] * weight
    new[-fade:] = original[-fade:] * weight + new[-fade:] * (1 - weight)
    return np.concatenate((audio[:a], new, audio[b:]))


def shift_pitch(audio, unit, semitones):
    a, b = edges(unit)
    # Give the pitch shifter context on both sides and take only the interior.
    pad = RATE // 3
    start = max(0, a - pad)
    signal = audio[start : b + pad]
    ratio = 2 ** (semitones / 12)
    stream = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-threads",
            "1",
            "-filter_threads",
            "1",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-af",
            f"rubberband=pitch={ratio}:formant=preserved:pitchq=consistency",
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=signal.astype("<f4").tobytes(),
        capture_output=True,
        check=True,
    )
    patch = np.frombuffer(stream.stdout, dtype="<f4")[a - start : b - start]
    if len(patch) != b - a:
        raise ValueError("Pitch shifter truncated the target mora.")
    return transplant(audio, unit, patch)


def candidates(rows, seed=42):
    """One target per kind and utterance, with donors from other same-speaker takes."""
    rng = random.Random(seed)
    donors = defaultdict(list)
    for r in rows:
        for i, m in enumerate(r["mora"]):
            if 0.075 <= m["end"] - m["start"] <= 0.22:
                donors[r["split"], r["speaker"], m["kana"]].append(
                    (r["id"], i, m["end"] - m["start"])
                )
    pools = defaultdict(list)
    for r in rows:
        starts = {p["mora_offset"] for p in r["phrases"]}
        pattern = phrase_levels(r)
        choices = defaultdict(list)
        for i, m in enumerate(r["mora"]):
            k = m["kana"]
            duration = m["end"] - m["start"]
            if k in ("ー", "っ") and duration >= 0.065 and i and i + 1 < len(r["mora"]):
                choices["length" if k == "ー" else "closure"].append((i, None))
            if (
                i not in starts
                and duration >= 0.12
                and k not in ("ー", "っ", "ん")
                and m["phones"][-1] in "aiueo"
                and r["mora"][i - 1]["phones"][-1] in "aiueo"
            ):
                sign = {
                    "LH": -1,
                    "HL": 1,
                    "LL": rng.choice([-1, 1]),
                    "HH": rng.choice([-1, 1]),
                }
                choices["pitch"].append((i, sign[pattern[i - 1 : i + 1]]))
            if k in SUBSTITUTES and 0.075 <= duration <= 0.22:
                pair = []
                for sound in (k, SUBSTITUTES[k]):
                    pool = donors[r["split"], r["speaker"], sound]
                    matches = [
                        d
                        for d in pool
                        if d[0] != r["id"] and abs(d[2] - duration) <= 0.04
                    ]
                    if matches:
                        pair.append(
                            min(matches, key=lambda d: abs(d[2] - duration))[:2]
                        )
                if len(pair) == 2:
                    choices["consonant"].append((i, pair))
        for kind, options in choices.items():
            i, edit = rng.choice(options)
            pools[r["split"], kind].append(
                dict(id=r["id"], kind=kind, index=i, edit=edit)
            )
    for (split, kind), pool in sorted(pools.items()):
        rng.shuffle(pool)
        yield from pool[: dict(train=160, dev=70, test=110, jsut=90)[split]]


def intervene(trial, rows, work):
    row = rows[trial["id"]]
    kind = trial["kind"]
    unit = row["mora"][trial["index"]]
    with np.load(work / (row["id"] + ".npz")) as data:
        audio = data["audio"]
    for level in (0, 1):
        prefix = f"{row['id']}-{kind}-{level}"
        path = work / (prefix + ".npz")
        if path.exists():
            continue
        if kind == "consonant":
            source, j = trial["edit"][level]
            a, b = edges(rows[source]["mora"][j])
            with np.load(work / (source + ".npz")) as data:
                altered = transplant(audio, unit, data["audio"][a:b])
        elif kind == "pitch":
            altered = shift_pitch(audio, unit, trial["edit"] * (0.5, 5)[level])
        else:
            altered = shorten(audio, unit, (0.10, 0.70)[level])
        np.savez(path, **extract(row, altered))
    return trial


def run(work, workers):
    with (work / "rows.jsonl").open() as f:
        rows = {r["id"]: r for r in map(json.loads, f)}
    tasks = list(candidates(rows.values()))
    print(Counter((rows[t["id"]]["split"], t["kind"]) for t in tasks), flush=True)
    random.Random(19).shuffle(tasks)
    # Do not serialize the entire manifest for every worker task.
    with (
        ProcessPoolExecutor(
            workers, initializer=initialize, initargs=(rows, work)
        ) as pool,
        (work / "trials.jsonl").open("w") as out,
    ):
        for i, t in enumerate(pool.map(process, tasks), 1):
            print(json.dumps(t), file=out, flush=True)
            if i % 100 == 0:
                print(i, flush=True)


def initialize(rows, work):
    global _rows, _work
    _rows, _work = rows, work


def process(task):
    return intervene(task, _rows, _work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    run(args.work, args.workers)
