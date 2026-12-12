"""Measure open mora errors and forced timing errors on previously unseen JVS speakers."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np

from .acoustics import decode
from .evaluate import edit_distance, validate_labels
from .local_model import recognize_mora
from .prepare_jvs import speaker_split
from .reference import tokenize_mora


def measure(row, root, model):
    speaker = row["speaker"]
    if speaker_split(speaker) != row["split"] or row["split"] not in ("dev", "test"):
        raise ValueError(f"{row['id']} outside the development and test speakers.")
    reference = validate_labels(row)
    audio = decode((root / row["audio"]).read_bytes())
    # recognize_mora decodes independently before forcing the reference path.
    _, spans, heard, warning = recognize_mora(audio, row["reading"], model)
    guess = tokenize_mora(heard) if heard else []
    expected = np.array([(m["start"], m["end"]) for m in row["mora"]])
    return dict(
        speaker=speaker,
        subset=row["subset"],
        units=len(reference),
        edits=edit_distance(reference, guess),
        overlong=len(guess) > 48,
        warning=bool(warning),
        errors=np.abs(expected - spans) * 1000,
    )


def summarize(rows):
    edits = sum(r["edits"] for r in rows)
    units = sum(r["units"] for r in rows)
    errors = np.concatenate([r["errors"] for r in rows])
    return dict(
        utterances=len(rows),
        edits=edits,
        reference_mora=units,
        mora_error=edits / units,
        overlong=sum(r["overlong"] for r in rows),
        alignment_warnings=sum(r["warning"] for r in rows),
        median_ms=round(float(np.median(errors)), 2),
        p90_ms=round(float(np.percentile(errors, 90)), 2),
    )


def report(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["subset"]].append(r)
    result = {}
    for subset, group in groups.items():
        by_speaker = defaultdict(list)
        for r in group:
            by_speaker[r["speaker"]].append(r)
        result[subset] = {
            **summarize(group),
            "by_speaker": {k: summarize(v) for k, v in by_speaker.items()},
        }
    if not result:
        raise ValueError("No JVS examples to score.")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--mora-model", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    extract = partial(measure, root=args.manifest.parent, model=args.mora_model)
    with (
        args.manifest.open(encoding="utf-8") as source,
        ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        results = report(pool.map(extract, map(json.loads, source), chunksize=12))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
