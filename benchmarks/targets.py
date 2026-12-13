"""Compare text-only Tokyo accent plans with JSUT BASIC5000 annotations."""

import argparse
import json
import resource
import subprocess
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np

from pitch_accent.coaching import equivalent
from pitch_accent.mecari import RUNNER, phrases_from_parts
from pitch_accent.words import accent_pattern, accent_phrases, has_frontend


@dataclass
class Plan:
    mora: list[str]
    # Keep the boundaries even when combining adjacent phrases gives the same H/L.
    phrases: dict[tuple[int, int], str]

    @classmethod
    def from_groups(cls, groups):
        units, spans = [], {}
        for group, pattern in groups:
            start = len(units)
            units.extend(group)
            if len(group) != len(pattern) or not group:
                raise ValueError("Inconsistent pitch and mora lengths")
            spans[start, len(units)] = pattern
        return cls(units, spans)

    def compatible(self, other):
        return len(self.mora) == len(other.mora) and all(
            equivalent(a, b, self.mora[i - 1] if i else None)
            for i, (a, b) in enumerate(zip(self.mora, other.mora, strict=True))
        )


def reference(row):
    mora = [m["kana"] for m in row["mora"]]
    groups = []
    for phrase in row["phrases"]:
        start = phrase["mora_offset"]
        n = phrase["mora_count"]
        groups.append(
            (mora[start : start + n], accent_pattern(n, phrase["hts_accent"]))
        )
    plan = Plan.from_groups(groups)
    if plan.mora != mora:
        raise ValueError(f"Incomplete reference phrases for {row['id']}")
    return plan


def mecari_plan(parts):
    return Plan.from_groups(
        (units, pattern) for _, units, pattern in phrases_from_parts(parts)
    )


def open_jtalk(texts):
    if not has_frontend():
        raise RuntimeError("Install pyopenjtalk-plus or use the practice environment.")
    accent_phrases("準備です。")
    times, plans = [], []
    for text in texts:
        accent_phrases.cache_clear()
        start = perf_counter()
        phrases = accent_phrases(text)
        times.append(1000 * (perf_counter() - start))
        plans.append(
            Plan.from_groups((units, pattern) for _, units, pattern in phrases)
        )
    return plans, times, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def mecari(texts, folder):
    output = subprocess.check_output(
        ["node", RUNNER, folder], input=json.dumps(texts, ensure_ascii=False).encode()
    )
    result = json.loads(output)
    plans = [mecari_plan(parts) for parts in result["parts"]]
    return plans, result["ms"], result["maxRssKiB"]


def ratio(n, d):
    return n / d if d else None


def pitch_scores(pairs):
    """Both sides of each pair have the same mora reading."""
    ref_count = hyp_count = hits = 0
    matched = correct = levels = mora = exact = exact_breaks = 0
    for ref, hyp in pairs:
        a = {start for start, _ in ref.phrases if start}
        b = {start for start, _ in hyp.phrases if start}
        ref_count += len(a)
        hyp_count += len(b)
        hits += len(a & b)
        exact_breaks += a == b
        matched += len(ref.phrases.keys() & hyp.phrases.keys())
        correct += len(ref.phrases.items() & hyp.phrases.items())
        exact += ref.phrases == hyp.phrases
        x = "".join(ref.phrases.values())
        y = "".join(hyp.phrases.values())
        levels += sum(i == j for i, j in zip(x, y, strict=True))
        mora += len(x)
    return dict(
        sentences=len(pairs),
        exact=exact,
        boundaries=dict(
            exact_sentences=exact_breaks,
            correct=hits,
            reference=ref_count,
            predicted=hyp_count,
            precision=ratio(hits, hyp_count),
            recall=ratio(hits, ref_count),
            f1=ratio(2 * hits, ref_count + hyp_count),
        ),
        matching_spans=matched,
        correct_patterns=correct,
        drop_accuracy=ratio(correct, matched),
        correct_levels=levels,
        mora=mora,
        hl_accuracy=ratio(levels, mora),
    )


def reading_edits(ref, hyp):
    """Count equivalent spellings as matches even alongside an insertion or deletion."""
    previous = list(range(len(hyp) + 1))
    for i, unit in enumerate(ref):
        prior = ref[i - 1] if i else None
        current = [i + 1]
        for j, candidate in enumerate(hyp):
            cost = 0 if equivalent(unit, candidate, prior) else 1
            current.append(
                min(previous[j] + cost, previous[j + 1] + 1, current[-1] + 1)
            )
        previous = current
    return previous[-1]


def summarize(refs, plans, times, rss):
    pairs = list(zip(refs, plans, strict=True))
    pitch = pitch_scores([(a, b) for a, b in pairs if a.compatible(b)])
    edits = sum(reading_edits(a.mora, b.mora) for a, b in pairs if not a.compatible(b))
    total = sum(len(a.mora) for a in refs)
    return dict(
        total=len(refs),
        emitted=sum(bool(p.mora) for p in plans),
        strict_readings=sum(a.mora == b.mora for a, b in pairs),
        mora_edits=edits,
        reference_mora=total,
        mer=edits / total,
        compatible_readings=pitch["sentences"],
        exact_overall=pitch["exact"] / len(refs),
        pitch=pitch,
        warm_ms=dict(
            median=float(np.median(times)), p95=float(np.percentile(times, 95))
        ),
        process_peak_mib=rss / 1024,
    )


def paired(refs, first, second):
    rows = list(zip(refs, first, second, strict=True))
    shared = [(r, a, b) for r, a, b in rows if r.compatible(a) and r.compatible(b)]
    # Hold both the script and the phrase endpoints fixed when comparing drops.
    common = Counter()
    for ref, a, b in shared:
        for span in ref.phrases.keys() & a.phrases.keys() & b.phrases.keys():
            gold = ref.phrases[span]
            first_pattern, second_pattern = a.phrases[span], b.phrases[span]
            common["spans"] += 1
            common["open_jtalk_correct"] += first_pattern == gold
            common["mecari_correct"] += second_pattern == gold
            common["same_pattern"] += first_pattern == second_pattern
            common["same_pattern_correct"] += first_pattern == second_pattern == gold
    outcomes = Counter()
    same = same_correct = 0
    for ref, a, b in rows:
        a_ok = ref.compatible(a) and ref.phrases == a.phrases
        b_ok = ref.compatible(b) and ref.phrases == b.phrases
        outcomes[a_ok, b_ok] += 1
        if a.mora and a.compatible(b) and a.phrases == b.phrases:
            same += 1
            same_correct += a_ok and b_ok
    return dict(
        shared_readings=dict(
            open_jtalk=pitch_scores([(r, a) for r, a, _ in shared]),
            mecari=pitch_scores([(r, b) for r, _, b in shared]),
        ),
        shared_phrases=dict(common),
        same_plan=same,
        same_plan_correct=same_correct,
        both_exact=outcomes[True, True],
        open_jtalk_only_exact=outcomes[True, False],
        mecari_only_exact=outcomes[False, True],
        neither_exact=outcomes[False, False],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="prepare_jsut test JSONL")
    parser.add_argument("transcripts", type=Path, help="basic5000/transcript_utf8.txt")
    parser.add_argument(
        "--mecari", type=Path, help="directory with the Mecari WebAssembly demo files"
    )
    args = parser.parse_args()
    scripts = dict(
        line.split(":", 1)
        for line in args.transcripts.read_text(encoding="utf8").splitlines()
    )
    with args.manifest.open(encoding="utf8") as f:
        test = [row for row in map(json.loads, f) if row["split"] == "test"]
    if not test or len(set(r["id"] for r in test)) != len(test):
        parser.error("Expected unique JSUT test records")
    texts = [scripts[r["id"]] for r in test]
    refs = [reference(r) for r in test]
    # Linux carries the parent's high-water mark through exec. Start the Node
    # process before loading Open JTalk's dictionary into Python.
    if args.mecari:
        candidate, candidate_times, candidate_rss = mecari(texts, args.mecari)
    baseline, times, rss = open_jtalk(texts)
    result = dict(open_jtalk=summarize(refs, baseline, times, rss))
    if args.mecari:
        result["mecari"] = summarize(refs, candidate, candidate_times, candidate_rss)
        result["paired"] = paired(refs, baseline, candidate)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
