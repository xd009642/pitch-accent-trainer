"""Score local audio against the readings and optional labels in a JSONL manifest."""

import argparse
import json
from math import isfinite
from pathlib import Path
import sys

import numpy as np

from .acoustics import mora_pitches
from .analysis import analyze
from .prosody import estimate_accent
from .reference import split_mora


def edit_distance(reference, hypothesis):
    previous = list(range(len(hypothesis) + 1))
    for i, first in enumerate(reference, 1):
        row = [i]
        for j, second in enumerate(hypothesis, 1):
            row.append(
                min(row[-1] + 1, previous[j] + 1, previous[j - 1] + (first != second))
            )
        previous = row
    return previous[-1]


def validate_labels(record):
    reading = split_mora(record["reading"])
    if not isinstance(record.get("timing_source", ""), str):
        raise ValueError("timing_source must be a string")
    spans = record.get("mora")
    if spans is not None:
        if [item["kana"] for item in spans] != reading:
            raise ValueError("mora labels differ from the manifest reading")
        previous = 0
        for item in spans:
            start, end = item["start"], item["end"]
            if not isfinite(start) or not isfinite(end) or not previous <= start < end:
                raise ValueError("reference mora must have ordered, positive intervals")
            previous = end
    particle = record.get("particle", False)
    if not isinstance(particle, bool) or (particle and len(reading) < 2):
        raise ValueError("particle must be a boolean marking a real final particle")
    accent = record.get("observed_accent")
    if accent is not None and (
        type(accent) is not int or not 0 <= accent <= len(reading) - particle
    ):
        raise ValueError(
            "observed_accent must be an integer from zero to the word's mora count"
        )
    return reading


def accent_outcome(estimate, gold):
    if estimate is None:
        return "abstained"
    candidates = estimate["candidates"]
    if candidates == [gold]:
        return "correct"
    return "ambiguous" if gold in candidates else "wrong"


def score_take(record, reference, result):
    """Use matching readings for timing and pitch scores and count any abstention."""
    score = {"timing_source": record.get("timing_source", "unspecified")}
    expected = record.get("mora") or []
    gold = record.get("observed_accent")
    score["reference_mora"] = len(reference)
    score["timed_mora"] = score["pitched_mora"] = 0
    score["reference_boundaries"] = 2 * len(expected)
    score["boundary_errors_ms"] = []
    score["accent"] = "abstained" if gold is not None else None
    score["accent_with_reference_timing"] = (
        "abstained" if gold is not None and expected else None
    )
    if result is None:
        return score
    if expected and expected[-1]["end"] > result["duration"] + 0.01:
        score["error"] = "Reference spans extend beyond the recording."
        return score

    if gold is not None and expected:
        time, f0 = np.asarray(result["f0"], dtype=float).T
        spans = [(item["start"], item["end"]) for item in expected]
        pitches = mora_pitches(time, f0, spans, reference)
        estimate = estimate_accent(pitches, particle=record.get("particle", False))
        score["accent_with_reference_timing"] = accent_outcome(estimate, gold)

    if result.get("alignment_warning"):
        score["alignment_warning"] = result["alignment_warning"]
    heard = result["recognized"]
    if heard is not None:
        score["kana"] = [
            edit_distance("".join(reference), heard),
            len("".join(reference)),
        ]
        try:
            heard_mora = split_mora(heard)
        except ValueError:
            # A malformed kana prediction still counts toward kana error.
            heard_mora = None
        if heard_mora is not None:
            score["mora"] = [edit_distance(reference, heard_mora), len(reference)]

    aligned = result["mora"]
    if [item["kana"] for item in aligned] != reference:
        if gold is not None:
            score["accent"] = "reading_mismatch"
        return score

    score["timed_mora"] = sum(m["end"] > m["start"] for m in aligned)
    score["pitched_mora"] = sum(m["hz"] is not None for m in aligned)
    score["boundary_errors_ms"] = [
        1000 * abs(estimate[key] - actual[key])
        for estimate, actual in zip(aligned, expected)
        if estimate["end"] > estimate["start"]
        for key in ("start", "end")
    ]
    if gold is not None:
        score["accent"] = accent_outcome(result["accent"], gold)
    return score


def summarize_timing(rows):
    errors = [error for row in rows for error in row["boundary_errors_ms"]]
    return {
        "reference_boundaries": sum(row["reference_boundaries"] for row in rows),
        "scored_boundaries": len(errors),
        "median_ms": round(float(np.median(errors)), 2) if errors else None,
        "p90_ms": round(float(np.percentile(errors, 90)), 2) if errors else None,
    }


def summarize(rows):
    by_source = {}
    for row in rows:
        if row["reference_boundaries"]:
            by_source.setdefault(row["timing_source"], []).append(row)
    result = {
        "takes": len(rows),
        "successful": len(rows) - sum("error" in row for row in rows),
        "takes_with_alignment_warning": sum("alignment_warning" in row for row in rows),
        "coverage": {
            name: sum(row[name] for row in rows)
            for name in ("reference_mora", "timed_mora", "pitched_mora")
        },
        "timing": summarize_timing(rows),
        "timing_by_source": {
            source: summarize_timing(group) for source, group in by_source.items()
        },
    }
    for key in ("accent", "accent_with_reference_timing"):
        outcomes = [row[key] for row in rows if row[key] is not None]
        result[key] = {
            "labeled_takes": len(outcomes),
            **{
                name: outcomes.count(name)
                for name in (
                    "correct",
                    "ambiguous",
                    "wrong",
                    "reading_mismatch",
                    "abstained",
                )
            },
        }
    for key in ("kana", "mora"):
        counts = [row[key] for row in rows if key in row]
        numerator = sum(edit for edit, _ in counts)
        denominator = sum(length for _, length in counts)
        result[key] = {
            "takes": len(counts),
            "edits": numerator,
            "reference_units": denominator,
            "error_rate": numerator / denominator if denominator else None,
        }
    return result


def evaluate(
    manifest,
    *,
    model_dir=None,
    zipa_dir=None,
    mora_model=None,
    recognize=False,
    limit=None,
    audio_root=None,
):
    rows = []
    with manifest.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            if limit is not None and len(rows) == limit:
                break
            try:
                record = json.loads(line)
                reference = validate_labels(record)
                audio = (audio_root or manifest.parent) / record["audio"]
                detail = {"id": record["id"]}
            except (KeyError, ValueError, TypeError) as error:
                raise ValueError(f"{manifest}:{line_number}: {error}") from error
            result = None
            try:
                result = analyze(
                    audio.read_bytes(),
                    model_dir=model_dir,
                    zipa_dir=zipa_dir,
                    mora_model=mora_model,
                    reading="" if recognize else "".join(reference),
                    particle=record.get("particle", False),
                )
            except (OSError, ValueError, RuntimeError) as error:
                detail["error"] = str(error)
            detail.update(score_take(record, reference, result))
            rows.append(detail)
    return {"summary": summarize(rows), "takes": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    backends = parser.add_mutually_exclusive_group()
    backends.add_argument("--model-dir", type=Path)
    backends.add_argument("--zipa-dir", type=Path)
    parser.add_argument(
        "--recognize",
        action="store_true",
        help="send no reading to the selected recognition model",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--audio-root",
        type=Path,
        help="resolve relative audio paths under this directory",
    )
    backends.add_argument("--mora-model", type=Path)
    args = parser.parse_args()
    if args.recognize and not (args.model_dir or args.zipa_dir or args.mora_model):
        parser.error("--recognize requires a recognition model")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least one")
    try:
        report = evaluate(
            args.manifest,
            model_dir=args.model_dir,
            zipa_dir=args.zipa_dir,
            mora_model=args.mora_model,
            recognize=args.recognize,
            limit=args.limit,
            audio_root=args.audio_root,
        )
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if report["summary"]["successful"] == 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
