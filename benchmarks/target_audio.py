"""Check the guides against measured pitch movements on shared readings."""

import argparse
import json
from collections import Counter
from pathlib import Path

from pitch_accent.acoustics import decode, pitch_track
from pitch_accent.analysis import aligned_pitches, compare
from pitch_accent.coaching import PAUSE
from pitch_accent.zipa_mora import recognize_practice

from .targets import mecari, open_jtalk


def transitions(path, first, second):
    if not first.mora or first.mora != second.mora:
        return "different reading", []
    if len(first.mora) > 48:
        return "length", []
    try:
        audio = decode(path.read_bytes())
        units, spans, _, warning, trace = recognize_practice(
            audio, "".join(first.mora), Path("models/context")
        )
    except ValueError as exc:
        # Keep rejected recordings in the coverage report with the pipeline's reason.
        return str(exc), []
    if warning:
        return "warning", []
    assert units == first.mora
    # Align once. Neither predictor gets to borrow F0 across a break proposed
    # by the other one, or to score a transition the other would skip.
    boundaries = {i for plan in (first, second) for i, _ in plan.phrases}
    pitches = aligned_pitches(
        *pitch_track(audio), spans, units, trace.reductions, boundaries, audio=audio
    )
    left, right = [
        compare("".join(plan.phrases.values()), units, pitches)
        for plan in (first, second)
    ]
    results = []
    for i, (a, b) in enumerate(zip(left, right, strict=True)):
        if i + 1 in boundaries or a["heard"] is None:
            continue
        if spans[i + 1, 0] - spans[i, 1] >= PAUSE - 1e-9:
            continue
        if i in trace.reductions or i + 1 in trace.reductions:
            continue
        results.append((a["expected"], b["expected"], a["heard"]))
    return "scored", results


def summarize(rows):
    counts = Counter()
    status = Counter()
    for state, moves in rows:
        if state == "scored" and not moves:
            state = "no shared measurements"
        status[state] += 1
        for a, b, heard in moves:
            counts["measured"] += 1
            counts["open_jtalk"] += a == heard
            counts["mecari"] += b == heard
            if a != b:
                counts["disagree"] += 1
                counts["open_jtalk_only"] += a == heard
                counts["mecari_only"] += b == heard
                counts["neither"] += heard not in (a, b)
    return dict(status=status, movements=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mecari", type=Path, required=True)
    args = parser.parse_args()
    reports = {}
    for name, path in [
        ("near", Path("models/asr/cv25/nearby-test.jsonl")),
        ("fleurs", Path("models/asr/fleurs/test.jsonl")),
    ]:
        with path.open(encoding="utf8") as stream:
            records = list(map(json.loads, stream))
        texts = [r["text"] for r in records]
        candidate, _, _ = mecari(texts, args.mecari)
        baseline, _, _ = open_jtalk(texts)
        reports[name] = summarize(
            transitions(path.parent / row["audio"], a, b)
            for row, a, b in zip(records, baseline, candidate, strict=True)
        )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
