"""Mora-level acoustic evidence from CTC, plus pause-aware rate measurements."""

import numpy as np

from .ctc import VOWEL_STRETCH
from .reference import split_mora

PAUSE = 0.18
# Central 80% of 6,673 JVS training utterances of at least ten mora.
JVS_RATE = (7.17, 9.03)


def prefix_paths(logits, ids):
    """Log mass after t frames and j mora, split by whether the last frame is blank."""
    shape = len(logits) + 1, len(ids) + 1
    blank = np.full(shape, -np.inf)
    label = np.full(shape, -np.inf)
    blank[0, 0] = 0
    different = ids != np.r_[0, ids[:-1]]
    for t, frame in enumerate(logits):
        blank[t + 1] = np.logaddexp(blank[t], label[t]) + frame[0]
        start = np.logaddexp(blank[t, :-1], np.where(different, label[t, :-1], -np.inf))
        label[t + 1, 1:] = np.logaddexp(start, label[t, 1:]) + frame[ids]
    return blank, label


def alternatives(logits, ids):
    """Log CTC likelihood for every one-mora substitution. Column zero deletes it."""
    ids = np.asarray(ids)
    # Frame offsets cancel between hypotheses and keep long recordings stable.
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    left, left_label = prefix_paths(x, ids)
    right, right_label = (p[::-1, ::-1] for p in prefix_paths(x[::-1], ids[::-1]))
    previous = np.r_[0, ids[:-1]]
    following = np.r_[ids[1:], 0]
    labels = np.arange(1, x.shape[1])
    before = previous[:, None] != labels
    after = following[:, None] != labels
    active = np.full(before.shape, -np.inf)
    result = np.full_like(active, -np.inf)
    # Count each path once, at the last frame of the replacement. A neighbor
    # with the same label requires a blank even if the two sounds run together.
    for t, frame in enumerate(x):
        start = np.logaddexp(
            left[t, :-1, None], np.where(before, left_label[t, :-1, None], -np.inf)
        )
        active = np.logaddexp(active, start) + frame[1:]
        tail = np.logaddexp(
            right[t + 1, 1:, None],
            np.where(after, right_label[t + 1, 1:, None], -np.inf),
        )
        result = np.logaddexp(result, active + tail)
    # For deletion, split at the first emission of the following mora.
    head = np.logaddexp(
        left[:, :-1], np.where(previous != following, left_label[:, :-1], -np.inf)
    )
    deleted = np.logaddexp.reduce(head + right_label[:, 1:], axis=0)
    deleted[-1] = head[-1, -1]
    return np.column_stack((deleted, result))


def equivalent(a, b, previous):
    if a == b or {a, b} in ({"ず", "づ"}, {"じ", "ぢ"}, {"お", "を"}):
        return True
    return bool(
        previous
        and "ー" in (a, b)
        and (b if a == "ー" else a) in VOWEL_STRETCH.get(previous[-1], "")
    )


def support(mora, tokens, logits, *offsets):
    ids = [tokens.index(k) for k in mora]
    scores = alternatives(logits, ids)
    if offsets:
        # Emissions can move between frames. Pool normalized edit probabilities
        # by mora so each view has equal weight, including for the alternative.
        views = np.stack([scores, *(alternatives(x, ids) for x in offsets)])
        views -= np.logaddexp.reduce(views, axis=2, keepdims=True)
        scores = np.logaddexp.reduce(views, axis=0)
    evidence = []
    for i, (kana, row) in enumerate(zip(mora, scores, strict=True)):
        same = [
            j
            for j, k in enumerate(tokens)
            if j and equivalent(kana, k, mora[i - 1] if i else None)
        ]
        mass = np.logaddexp.reduce(row[same])
        probability = np.exp(mass - np.logaddexp.reduce(row))
        row[same] = -np.inf
        other = row.argmax()
        evidence.append((float(probability), tokens[other] or None))
    return evidence


# Only shorten grammatical sequences with a known spoken counterpart.
# The anchors map the shortened beats back to the displayed dictionary reading.
REDUCTIONS = (
    ("てしま", "ちゃ", (0,)),
    ("でしま", "じゃ", (0,)),
    ("ている", "てる", (0, 2)),
    ("でいる", "でる", (0, 2)),
    ("ていた", "てた", (0, 2)),
    ("でいた", "でた", (0, 2)),
    ("ていま", "てま", (0, 2)),
    ("でいま", "でま", (0, 2)),
    ("ておく", "とく", (0, 2)),
    ("でおく", "どく", (0, 2)),
    ("では", "じゃ", (0,)),
    ("でわ", "じゃ", (0,)),
    ("のです", "んです", (0, 1, 2)),
    ("のだ", "んだ", (0, 1)),
)


def spoken_form(mora, logits, tokens):
    from .zipa_mora import sequence_scores

    units = list(mora)
    anchors = list(range(len(units)))
    reduced = {}
    for full, short, positions in REDUCTIONS:
        canonical = split_mora(full)
        if canonical[0] not in units:
            continue
        variant = split_mora(short)
        for i in range(len(units) - len(canonical), -1, -1):
            end = i + len(canonical)
            if units[i:end] != canonical or any(j in reduced for j in anchors[i:end]):
                continue
            changed = units[:i] + variant + units[end:]
            ids = [[tokens.index(k) for k in seq] for seq in (units, changed)]
            base, alt = sequence_scores(logits, ids)
            if alt > base + 3:
                reduced.update(dict.fromkeys(anchors[i:end], short))
                anchors[i:end] = [anchors[i + j] for j in positions]
                units = changed
    return units, anchors, reduced


def pronunciation(mora, pitches, evidence, reduced):
    results = []
    for i, (kana, hz) in enumerate(zip(mora, pitches, strict=True)):
        if i in reduced:
            results.append(dict(score=None, reason="reduction", variant=reduced[i]))
            continue
        value, other = evidence[i]
        # Devoicing is not a deleted mora. Absence of tracked F0 alone
        # never lowers an acoustic score.
        weak_vowel = kana in (
            "き",
            "く",
            "し",
            "す",
            "ち",
            "つ",
            "ひ",
            "ふ",
            "ぴ",
            "ぷ",
            "しゅ",
            "きゅ",
        )
        voiceless = (
            i + 1 == len(mora)
            or mora[i + 1][0] in "かきくけこさしすせそたちつてとはひふへほぱぴぷぺぽっ"
        )
        if hz is None and weak_vowel and voiceless and value < 0.5:
            results.append(dict(score=None, reason="possible_devoicing"))
        else:
            results.append(
                dict(
                    score=round(100 * value), alternative=other if value < 0.5 else None
                )
            )
    return results


def pace(spans):
    """Measure the aligned speech envelope, excluding only sustained interior gaps."""
    usable = spans[spans[:, 1] > spans[:, 0]]
    if len(usable) < 2:
        return None
    elapsed = usable[-1, 1] - usable[0, 0]
    gaps = usable[1:, 0] - usable[:-1, 1]
    paused = gaps[gaps >= PAUSE - 1e-9].sum()
    rate = len(usable) / (elapsed - paused)
    return dict(
        mora=len(usable),
        elapsed=round(float(elapsed), 3),
        pauses=round(float(paused), 3),
        overall=round(float(len(usable) / elapsed), 2),
        articulation=round(float(rate), 2),
        reference=JVS_RATE if len(usable) >= 10 else None,
    )
