"""Summarize paired recording-condition runs without counting missing pitch as correct."""

import argparse
import json
from pathlib import Path

import numpy as np

from .pronunciation_study import auc, rows_at
from .recording_conditions import (
    BAND_TESTS,
    CONDITIONS,
    FEATURES,
    ROOT,
    background,
    rms,
)


def compare_takes(pairs, thresholds):
    eligible = [(a, b) for a, b in pairs if not a.get("warning", True)]
    usable = [(a, b) for a, b in eligible if not b.get("warning", True)]

    def joined(key):
        return (
            np.concatenate([np.asarray(pair[i][key], float) for pair in usable])
            for i in (0, 1)
        )

    x, y = joined("hz")
    delta = np.abs(12 * np.log2(y / x))
    before, after = joined("gop")
    start, stop = joined("spans")
    result = dict(
        takes=len(pairs),
        usable=len(usable),
        lost_takes=len(eligible) - len(usable),
        warnings=sum(b.get("warning", True) for _, b in pairs),
        mora=len(x),
        low_support=int(np.sum(after < 0.5)),
        new_low=int(np.sum((before >= 0.5) & (after < 0.5))),
        reference_pitch=int(np.isfinite(x).sum()),
        measured_pitch=int(np.isfinite(y).sum()),
        within_one=int(np.sum(delta <= 1)),
        over_three=int(np.sum(delta > 3)),
        new_pitch=int(np.sum(~np.isfinite(x) & np.isfinite(y))),
        boundary_p90_ms=round(float(np.percentile(np.abs(start - stop), 90) * 1000), 1),
    )
    for k in FEATURES:
        v = np.array([value for _, b in usable for value in b["probe"][k]], float)
        result[k] = dict(
            graded=int(np.isfinite(v).sum()), flags=int(sum(v > thresholds[k][2]))
        )
    return result


def edit_stats(rows, kind, threshold):
    group = [r for r in rows if r["kind"] == kind]
    names = ["clean", "noisy", "filtered"]
    if kind == "pitch":
        names.append("recovered")
    # Also compare every scorer on identical pairs. Dropout may change which
    # pitch examples contribute to the marginal AUC by condition.
    values = np.array([[r[key] for r in group] for key in names], float)
    common = np.isfinite(values).all(axis=(0, 2))
    summary = dict(pairs=len(group), common=int(common.sum()))
    for name, (a, b) in zip(names, values.transpose(0, 2, 1), strict=True):
        summary[name] = dict(
            auc=auc(b, a),
            common_auc=auc(b[common], a[common]),
            usable_pairs=int(np.sum(np.isfinite(a) & np.isfinite(b))),
            mild_flags=int(sum(a > threshold)),
            strong_flags=int(sum(b > threshold)),
        )
    return summary


def report(folder):
    thresholds = json.loads((ROOT / "calibration.json").read_text())["thresholds"]
    matched = rows_at(folder / "matched.jsonl")
    bands = {r["id"]: r["conditions"] for r in rows_at(folder / "bandwidth.jsonl")}
    for row in matched:
        row["conditions"].update(bands[row["id"]])
    filtered = {r["id"]: r for r in rows_at(folder / "filtered.jsonl")}
    recovery = rows_at(folder / "recovery.jsonl")
    recovered = {r["id"]: r for r in recovery if "conditions" in r}
    edits = rows_at(folder / "edits.jsonl")
    pitch = {(r["id"], r["index"]): r for r in recovery if r.get("kind") == "pitch"}
    for row in edits:
        if row["kind"] == "pitch":
            row["recovered"] = pitch[row["id"], row["index"]]["recovered"]
    output = dict(
        edits={kind: edit_stats(edits, kind, thresholds[kind][2]) for kind in FEATURES}
    )
    for split in ("test", "learner"):
        cohort = [r for r in matched if r["split"] == split]
        stats = {}
        for name in CONDITIONS + BAND_TESTS:
            for suffix, changes in [
                ("", None),
                ("_filter", filtered),
                ("_pitch", recovered),
            ]:
                if suffix and name not in ("clean", "noise20", "noise10", "combined"):
                    continue
                pairs = []
                for r in cohort:
                    c = r["conditions"]
                    v = (
                        c[name]
                        if changes is None
                        else changes[r["id"]]["conditions"].get(name, c[name])
                    )
                    pairs.append((c["clean"], v))
                stats[name + suffix] = compare_takes(pairs, thresholds)
        output[split] = stats
    ambient = {r["id"]: r["ambient"] for r in rows_at(folder / "ambient.jsonl")}
    output["ambient_relative_db"] = round(float(20 * np.log10(rms(background()))), 2)
    output["test"]["ambient"] = compare_takes(
        [
            (r["conditions"]["clean"], ambient[r["id"]])
            for r in matched
            if r["split"] == "test"
        ],
        thresholds,
    )
    # Group by original voice once. Reassigning after filtering would hide
    # pitch tracking failures that move voices across the cutoff.
    by_speaker = {}
    for r in matched:
        if r["split"] == "test":
            by_speaker.setdefault(r["speaker"], []).extend(
                f for f in r["conditions"]["clean"]["hz"] if f is not None
            )
    output["register"] = {}
    for group, lower in (("below150", True), ("at_least150", False)):
        speakers = {s for s, hz in by_speaker.items() if (np.median(hz) < 150) == lower}
        cohort = [r["conditions"] for r in matched if r["speaker"] in speakers]
        output["register"][group] = dict(
            speakers=len(speakers),
            conditions={
                name: compare_takes([(c["clean"], c[name]) for c in cohort], thresholds)
                for name in CONDITIONS + BAND_TESTS
            },
        )
    for split in ("test", "learner", "near"):
        profiles = [r["profile"] for r in filtered.values() if r["split"] == split]
        output[split + "_profile"] = {
            k: np.percentile([p[k] for p in profiles], [10, 50, 90]).tolist()
            for k in profiles[0]
        }
    near = rows_at(ROOT / "near.jsonl")
    output["near"] = {}
    for kind in FEATURES:
        groups = {}
        for r in near:
            if r["kind"] == kind and not r["warning"]:
                groups.setdefault(r["id"], []).append(r["scores"][2])
        counts = {}
        for name in ["bypassed", "eligible", "filtered"]:
            values = []
            for key, original in groups.items():
                replacement = filtered[key]["conditions"].get("clean")
                if (name == "bypassed" and replacement is None) or (
                    name == "eligible" and replacement is not None
                ):
                    values.extend(original)
                if (
                    name == "filtered"
                    and replacement is not None
                    and not replacement.get("warning", True)
                ):
                    values.extend(replacement["probe"][kind])
            v = np.array(values, float)
            counts[name] = dict(
                graded=int(np.isfinite(v).sum()),
                flags=int(sum(v > thresholds[kind][2])),
            )
        output["near"][kind] = counts
    (folder / "report.json").write_text(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    report(parser.parse_args().folder)
