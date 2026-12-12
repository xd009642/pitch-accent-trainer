"""Measure F0 consistency after known changes in native recording speed."""

import argparse
import json
from pathlib import Path

import numpy as np

from .acoustics import decode, pitch_track


def compare_speed(audio, original, numerator):
    speed = numerator / 10
    resampled = np.interp(np.arange(0, len(audio), speed), np.arange(len(audio)), audio)
    _, observed = pitch_track(resampled)
    # Every tenth probe frame lands exactly on a source hop. Comparing
    # these avoids interpolating a frequency across unvoiced regions.
    source = original[::numerator]
    probe = observed[::10]
    size = min(len(source), len(probe))
    expected = source[:size] * speed
    eligible = (expected >= 65) & (expected <= 450)
    both = eligible & (probe[:size] > 0)
    cents = np.abs(1200 * np.log2(probe[:size][both] / expected[both]))
    return int(eligible.sum()), cents


def check(manifest):
    observations = {9: [], 11: []}
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            row = json.loads(line)
            audio = decode((manifest.parent / row["audio"]).read_bytes())
            _, original = pitch_track(audio)
            for numerator, rows in observations.items():
                rows.append(compare_speed(audio, original, numerator))

    report = {}
    for numerator, rows in observations.items():
        if not rows:
            raise ValueError("Supply at least one recording.")
        errors = np.concatenate([error for _, error in rows])
        report[str(numerator / 10)] = {
            "clips": len(rows),
            "eligible_frames": sum(count for count, _ in rows),
            "paired_frames": len(errors),
            "median_cents": round(float(np.median(errors)), 2) if errors.size else None,
            "p90_cents": round(float(np.percentile(errors, 90)), 2)
            if errors.size
            else None,
            "over_one_semitone": int(np.count_nonzero(errors > 100)),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    try:
        print(json.dumps(check(args.manifest), indent=2))
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
