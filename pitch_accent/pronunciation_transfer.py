"""Audit fixed pronunciation models on ungraded recordings with text prompts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json

import numpy as np

from .acoustics import decode
from .pronunciation_data import extract, CONTEXT
from .pronunciation_study import (
    rows_at,
    clean_scores,
    metrics,
    write_scores,
    thresholds,
)
from .reference import split_mora
from .words import accent_phrases
from .zipa_mora import practice_model, load


def example(record, split):
    if split != "learner":
        text = record["text"]
        path = Path(record["audio"])
        if split != "near":
            path = Path("models/asr/fleurs") / path
        speaker = record["id"]
    else:
        text = record["prompt"]
        path = Path("recordings/learner-v1") / record["audio"]
        speaker = "learner"
    plan = accent_phrases(text)
    units = [k for _, group, _ in plan for k in group]
    if not plan or len(units) > 48 or split_mora("".join(units)) != units:
        return None
    phrases = []
    offset = 0
    for _, group, pattern in plan:
        down = 1 if pattern == "H" else pattern.find("HL") + 1
        phrases.append(dict(mora_offset=offset, mora_count=len(group), hts_accent=down))
        offset += len(group)
    return dict(
        id=record["id"],
        speaker=speaker,
        split=split,
        reading="".join(units),
        mora=[dict(kana=k) for k in units],
        phrases=phrases,
        audio=path,
    )


def audit(dest, workers):
    reference = dict(np.load(dest / "native.npz"))
    probes = dict(np.load(dest / "probes.npz"))
    cutoffs = json.loads((dest / "metrics.json").read_text())["thresholds"]
    _, primary, _, _ = practice_model(CONTEXT)
    vocab = set(load(primary)[1])
    result = {}
    cohorts = {}

    def one(row):
        if row is None or any(m["kana"] not in vocab for m in row["mora"]):
            return "reading", []
        try:
            data = extract(row, decode(row["audio"].read_bytes()))
        except ValueError as exc:
            return str(exc), []
        return "warning" if data["warning"] else "graded", list(
            clean_scores([(row, data)], reference, probes)
        )

    for split, path in (
        ("fleurs-dev", "models/asr/fleurs/dev.jsonl"),
        ("fleurs-test", "models/asr/fleurs/test.jsonl"),
        ("near", "models/asr/cv25/nearby-test.jsonl"),
        ("learner", "recordings/learner-v1/manifest.jsonl"),
    ):
        sources = rows_at(Path(path))
        status = Counter()
        records = []
        with ThreadPoolExecutor(workers) as pool:
            for state, values in pool.map(one, (example(r, split) for r in sources)):
                status[state] += 1
                records.extend(values)
        cohorts[split] = records
        write_scores(dest / (split + ".jsonl"), records)
        result[split] = dict(status=status, metrics=metrics([], records, cutoffs))
        print(split, status, flush=True)
    # A separate, conservative calibration experiment. No responses or
    # observed learner scores participate in fitting either cutoff.
    extra = thresholds(cohorts["fleurs-dev"], "fleurs-dev")
    conservative = {k: np.maximum(extra[k], cutoffs[k]).tolist() for k in cutoffs}
    report = {"thresholds": conservative}
    for name in ("untouched", "paired"):
        records = rows_at(dest / (name + ".jsonl"))
        for r in records:
            r["scores"] = np.array(r["scores"], dtype=float)
        if name == "untouched":
            for split in ("test", "jsut"):
                cohorts[split] = [r for r in records if r["split"] == split]
        else:
            pairs = records
    for split in ("near", "test", "fleurs-test", "jsut"):
        report[split] = metrics(
            [p for p in pairs if p["split"] == split], cohorts[split], conservative
        )
    (dest / "calibration.json").write_text(
        json.dumps(report, indent=2, allow_nan=False)
    )
    (dest / "transfer.json").write_text(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    audit(args.dest, args.workers)
