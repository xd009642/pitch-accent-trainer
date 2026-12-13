"""Compare a short-word specialist with the practice recognizer on a JSONL manifest."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from .acoustics import RATE, decode, trim
from .evaluate import edit_distance
from .local_model import decode_mora, predict
from .long_vowels import spell
from .reazon import (
    REAZON_DIR,
    _reading_weights,
    load_transducer,
    rerank,
    spelling_table,
)
from .reference import tokenize_mora
from .zipa_mora import (
    acoustics,
    decode_heads,
    dilations,
    load,
    practice_model,
    sequence_scores,
    short_utterance,
    speech_frames,
)


def load_weights(path, original):
    with np.load(path) as data:
        layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(len(original))]
        if len(data.files) != 2 * len(original) or any(
            a.shape != b.shape
            for pair, old in zip(layers, original, strict=True)
            for a, b in zip(pair, old, strict=True)
        ):
            raise ValueError("Expected weights for the robust ZIPA head.")
    return layers


def compare_heads(baseline, zipa, seconds, hypotheses, scores, updated, spelling):
    """Separate the effect of widening the beam from replacing the acoustic model."""
    logits, tokens, language = scores
    original = spell(decode_mora(logits, tokens, language), spelling)
    raw = decode_mora(updated, tokens, language)
    specialist = spell(raw, spelling)
    result = dict(baseline=baseline, original=original, specialist=specialist)
    if not short_utterance(seconds, baseline, zipa):
        return dict(
            result,
            wide=baseline,
            control=baseline,
            reranked=baseline,
            override=baseline,
        )

    wide, _ = rerank(hypotheses, zipa)
    pool = _reading_weights(hypotheses)
    paths = list(dict.fromkeys([*pool, raw, baseline]))
    labels = [[tokens.index(m) for m in tokenize_mora(k)] if k else [] for k in paths]

    def rank(x):
        acoustic = dict(zip(paths, sequence_scores(x, labels), strict=True))
        best = max(pool, key=lambda k: pool[k] + 0.5 * acoustic[k], default=baseline)
        return best, acoustic

    control, _ = rank(logits)
    reranked, acoustic = rank(updated)
    # The unrestricted diagnostic can lose the lexical transcript and thus
    # its pitch target. Keep it separate from the lexical comparison.
    override = baseline
    if (
        specialist
        and len(tokenize_mora(specialist)) <= 6
        and acoustic[raw] - acoustic[baseline] > 8
    ):
        override = specialist
    return dict(
        result, wide=wide, control=control, reranked=reranked, override=override
    )


def evaluate(manifest, weights, base, reazon, minimum, maximum):
    session, primary, secondary, lm = practice_model(base)
    projection, _, original, _ = load(primary)
    layers = load_weights(weights, original)
    transducer = load_transducer(reazon)
    spelling = spelling_table(base)
    errors, exact = Counter(), Counter()
    total = count = excluded = 0
    with manifest.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            reference = tokenize_mora(row["reading"])
            if not minimum <= len(reference) <= maximum:
                continue
            audio = decode((manifest.parent / row["audio"]).read_bytes())
            try:
                speech, _ = trim(audio)
            except ValueError:
                excluded += 1
                continue
            seconds = len(speech) / RATE
            frames = speech_frames(session, audio, speech)
            scores = acoustics(frames, primary)
            zipa = spell(decode_heads(frames, scores, lm, secondary), spelling)
            encoded = transducer.encode(audio)
            baseline, _ = rerank(transducer.hypotheses(encoded, 4), zipa)
            wide = (
                transducer.hypotheses(encoded, 12)
                if short_utterance(seconds, baseline, zipa)
                else []
            )
            updated = predict(
                frames @ projection, layers, stride=1, dilations=dilations(primary)
            )
            readings = compare_heads(
                baseline, zipa, seconds, wide, scores, updated, spelling
            )
            count += 1
            total += len(reference)
            for name, reading in readings.items():
                distance = edit_distance(
                    reference, tokenize_mora(reading) if reading else []
                )
                errors[name] += distance
                exact[name] += int(distance == 0)
    return dict(
        clips=count, mora=total, vad_excluded=excluded, edits=errors, exact=exact
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--base", type=Path, default=Path("models/context"))
    parser.add_argument("--reazon", type=Path, default=REAZON_DIR)
    parser.add_argument("--minimum", type=int, default=2)
    parser.add_argument("--maximum", type=int, default=4)
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                args.manifest,
                args.weights,
                args.base,
                args.reazon,
                args.minimum,
                args.maximum,
            )
        )
    )


if __name__ == "__main__":
    main()
