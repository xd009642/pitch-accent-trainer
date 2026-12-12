"""Train pronunciation probes on JVS and evaluate paired changes on unseen voices."""

import argparse
import json
from pathlib import Path

import numpy as np

from .analysis import compare
from .pronunciation_data import CONTEXT, phrase_levels
from .pronunciation_edits import SUBSTITUTES
from .pronunciation_model import (
    FEATURES,
    fit_probe,
    fit_reference,
    measures,
    probe_scores,
)
from .zipa_mora import load


def rows_at(path):
    with path.open() as f:
        return list(map(json.loads, f))


def native_records(work, rows):
    for row in rows:
        with np.load(work / (row["id"] + ".npz")) as data:
            yield row, data


def locations(row, kind):
    kana = [m["kana"] for m in row["mora"]]
    if kind == "pitch":
        starts = {p["mora_offset"] for p in row["phrases"]}
        return [
            i
            for i in range(1, len(kana))
            if i not in starts and "っ" not in kana[i - 1 : i + 1]
        ]
    sounds = {"consonant": SUBSTITUTES, "closure": {"っ"}, "length": {"ー"}}
    return [i for i, k in enumerate(kana) if k in sounds[kind]]


def feature_matrix(row, data, reference):
    raw = measures(row, data, reference)
    kana = [m["kana"] for m in row["mora"]]
    pitches = [p if np.isfinite(p) else None for p in data["hz"]]
    feedback = compare(phrase_levels(row), kana, pitches)
    # Existing pitch feedback issues a categorical cue. Keep its ties intact.
    raw["mismatch"] = np.array(
        [np.nan]
        + [
            float(not p["match"]) if p["match"] is not None else np.nan
            for p in feedback
        ]
    )
    return raw


def design(raw, kind):
    return np.column_stack([raw[k] for k in FEATURES[kind]])


def scores(raw, kind, probe):
    native = {
        "closure": "short",
        "length": "left",
        "consonant": "margin",
        "pitch": "movement",
    }[kind]
    baseline = "mismatch" if kind == "pitch" else "gop"
    result = np.column_stack(
        [raw[baseline], raw[native], probe_scores(design(raw, kind), probe)]
    )
    if kind == "pitch":
        result[~np.isfinite(raw["movement"])] = np.nan
    return result


def auc(positive, negative):
    """Count ties as half. The two sets may have different numbers of abstentions."""
    a = positive[np.isfinite(positive)]
    b = negative[np.isfinite(negative)]
    if not len(a) or not len(b):
        return None
    return float(np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b)))


def improvement_interval(pairs):
    """Resample whole voices together for a paired change in ranking AUC."""
    speakers, codes = np.unique([p["speaker"] for p in pairs], return_inverse=True)
    n = len(speakers)
    counts = np.random.default_rng(42).multinomial(n, [1 / n] * n, size=3000)
    by_voice = np.eye(n)[codes]
    estimates = []
    for model in (0, 2):
        mild, strong = np.array([p["scores"][:, model] for p in pairs]).T
        # Each cell counts comparisons between two speakers. Both sides
        # of a comparison receive their speaker's resampling weight.
        valid = np.isfinite(strong[:, None]) & np.isfinite(mild)
        wins = (strong[:, None] > mild) + 0.5 * (strong[:, None] == mild)

        def totals(matrix):
            grouped = by_voice.T @ matrix @ by_voice
            return (counts * (counts @ grouped)).sum(axis=1)

        estimates.append(totals(wins) / totals(valid))
    return np.quantile(estimates[1] - estimates[0], [0.025, 0.975]).tolist()


def train(work, rows, trials, dest):
    train_rows = [r for r in rows.values() if r["split"] == "train"]
    reference = fit_reference(
        native_records(work, train_rows), load(CONTEXT / "robust")[1]
    )
    np.savez(dest / "native.npz", **reference)
    paired = extract_pairs(
        work, rows, [t for t in trials if rows[t["id"]]["split"] == "train"], reference
    )
    probes = {}
    for kind in FEATURES:
        examples = np.array([x for t, x in paired if t["kind"] == kind])
        probes[kind] = fit_probe(
            np.vstack(examples), np.tile([0.0, 1.0], len(examples))
        )
    np.savez(dest / "probes.npz", **probes)
    return reference, probes


def extract_pairs(work, rows, trials, reference):
    paired = []
    for t in trials:
        row = rows[t["id"]]
        kind = t["kind"]
        x = []
        for level in (0, 1):
            with np.load(work / f"{row['id']}-{kind}-{level}.npz") as data:
                raw = feature_matrix(row, data, reference)
                x.append(design(raw, kind)[t["index"]])
        paired.append((t, x))
    return paired


def clean_scores(examples, reference, probes):
    for row, data in examples:
        raw = feature_matrix(row, data, reference)
        for kind in FEATURES:
            ix = locations(row, kind)
            if not ix:
                continue
            values = scores(raw, kind, probes[kind])
            for i in ix:
                yield dict(
                    id=row["id"],
                    split=row["split"],
                    index=i,
                    kind=kind,
                    kana=row["mora"][i]["kana"],
                    speaker=row["speaker"],
                    hz=float(data["median"]),
                    warning=bool(data["warning"]),
                    scores=values[i],
                )


def thresholds(records, split="dev"):
    cutoffs = {}
    for kind in FEATURES:
        dev = np.array(
            [
                r["scores"]
                for r in records
                if r["kind"] == kind and r["split"] == split and not r["warning"]
            ]
        )
        cutoffs[kind] = np.nanquantile(dev, 0.95, axis=0, method="higher")
        if kind == "pitch":
            cutoffs[kind][0] = 0.5
    return cutoffs


def compare_pairs(work, rows, trials, reference, probes):
    for t in trials:
        row = rows[t["id"]]
        if row["split"] == "train":
            continue
        kind = t["kind"]
        result = []
        for level in (0, 1):
            with np.load(work / f"{row['id']}-{kind}-{level}.npz") as data:
                raw = feature_matrix(row, data, reference)
                result.append(scores(raw, kind, probes[kind])[t["index"]])
        yield {
            **t,
            "split": row["split"],
            "speaker": row["speaker"],
            "scores": np.array(result),
        }


def metrics(pairs, clean, cutoffs):
    result = {}
    for kind in FEATURES:
        clean_rows = [
            r["scores"] for r in clean if r["kind"] == kind and not r["warning"]
        ]
        clean_values = np.array(clean_rows).reshape((-1, 3))
        targets = np.array([r["scores"] for r in pairs if r["kind"] == kind])
        stats = {}
        result[kind] = dict(
            untouched=len(clean_values), pairs=len(targets), models=stats
        )
        for i, name in enumerate(("current", "native", "probe")):
            c = cutoffs[kind][i]
            valid = clean_values[:, i]
            valid = valid[np.isfinite(valid)]
            info = dict(graded=len(valid), flags=int(np.sum(valid > c)))
            stats[name] = info
            if len(targets):
                a, b = targets[:, :, i].T
                available = np.isfinite(a) & np.isfinite(b)
                info.update(
                    auc=auc(b, a),
                    paired=int(available.sum()),
                    wins=float(
                        np.mean(
                            (b[available] > a[available])
                            + 0.5 * (b[available] == a[available])
                        )
                    )
                    if available.any()
                    else None,
                    control_flags=int(np.sum(a > c)),
                    edit_flags=int(np.sum(b > c)),
                )
    return result


def write_scores(path, rows):
    with path.open("w") as f:
        for r in rows:
            values = r["scores"]
            print(
                json.dumps(
                    {
                        **r,
                        "scores": np.where(np.isfinite(values), values, None).tolist(),
                    },
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                file=f,
            )


def evaluate(work, dest):
    rows = {r["id"]: r for r in rows_at(work / "rows.jsonl")}
    trials = rows_at(work / "trials.jsonl")
    dest.mkdir(exist_ok=True, parents=True)
    reference, probes = train(work, rows, trials, dest)
    clean = list(
        clean_scores(
            native_records(work, [r for r in rows.values() if r["split"] != "train"]),
            reference,
            probes,
        )
    )
    cutoffs = thresholds(clean)
    pairs = list(compare_pairs(work, rows, trials, reference, probes))
    write_scores(dest / "untouched.jsonl", clean)
    write_scores(dest / "paired.jsonl", pairs)
    summary = dict(thresholds={k: v.tolist() for k, v in cutoffs.items()})
    for split in ("dev", "test", "jsut"):
        group = [r for r in clean if r["split"] == split]
        summary[split] = metrics(
            [r for r in pairs if r["split"] == split], group, cutoffs
        )
        summary[split]["warnings"] = len({r["id"] for r in group if r["warning"]})
    for kind in FEATURES:
        held = [p for p in pairs if p["split"] == "test" and p["kind"] == kind]
        summary["test"][kind]["auc_change_95"] = improvement_interval(held)
    (dest / "metrics.json").write_text(json.dumps(summary, allow_nan=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("dest", type=Path)
    args = parser.parse_args()
    evaluate(args.work, args.dest)
