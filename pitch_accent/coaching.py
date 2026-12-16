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


def _length_suffixes(x, ids, right, right_label, positions, vowels):
    """Suffix paths starting with an alternative spelling of a length mora."""
    # Only one suffix column changes per onset. Reuse the unchanged tail,
    # including its blank requirement if the next label repeats the vowel.
    tail = positions + 2
    different = vowels != np.r_[ids, 0][tail]
    blank = np.full((len(x) + 1, len(positions)), -np.inf)
    label = np.full_like(blank, -np.inf)
    for t in reversed(range(len(x))):
        start = np.logaddexp(
            right[t + 1, tail], np.where(different, right_label[t + 1, tail], -np.inf)
        )
        label[t] = np.logaddexp(start, label[t + 1]) + x[t, vowels]
        blank[t] = np.logaddexp(blank[t + 1], label[t + 1]) + x[t, 0]
    return blank, label


def alternatives(logits, ids, extensions=()):
    """Log CTC likelihood for every one-mora substitution. Column zero deletes it."""
    ids = np.asarray(ids)
    # Frame offsets cancel between hypotheses and keep long recordings stable.
    x = logits.astype(np.float64)
    x -= x.max(axis=1, keepdims=True)
    left, left_label = prefix_paths(x, ids)
    right, right_label = (p[::-1, ::-1] for p in prefix_paths(x[::-1], ids[::-1]))
    previous = np.r_[0, ids[:-1]]
    following = np.r_[ids[1:], 0]
    left, left_label = left[:, :-1], left_label[:, :-1]
    if extensions:
        positions, vowels = np.asarray(extensions).T
        extra, extra_label = _length_suffixes(
            x, ids, right, right_label, positions, vowels
        )
        right = np.column_stack((right, extra))
        right_label = np.column_stack((right_label, extra_label))
        left = np.column_stack((left, left[:, positions]))
        left_label = np.column_stack((left_label, left_label[:, positions]))
        previous = np.r_[previous, previous[positions]]
        following = np.r_[following, vowels]
    labels = np.arange(1, x.shape[1])
    before = previous[:, None] != labels
    after = following[:, None] != labels
    active = np.full(before.shape, -np.inf)
    result = np.full_like(active, -np.inf)
    # Count each path once, at the last frame of the replacement. A neighbor
    # with the same label requires a blank even if the two sounds run together.
    for t, frame in enumerate(x):
        start = np.logaddexp(
            left[t, :, None], np.where(before, left_label[t, :, None], -np.inf)
        )
        active = np.logaddexp(active, start) + frame[1:]
        tail = np.logaddexp(
            right[t + 1, 1:, None],
            np.where(after, right_label[t + 1, 1:, None], -np.inf),
        )
        result = np.logaddexp(result, active + tail)
    # For deletion, split at the first emission of the following mora.
    head = np.logaddexp(left, np.where(previous != following, left_label, -np.inf))
    deleted = np.logaddexp.reduce(head + right_label[:, 1:], axis=0)
    last = len(ids) - 1
    deleted[last] = head[-1, last]
    scores = np.column_stack((deleted, result))
    if extensions:
        # Pool complete paths before normalization, even with multiple spellings.
        np.logaddexp.at(scores, positions, scores[len(ids) :])
        # In いい, either deletion gives い. Charge a missing beat to length
        # only, regardless of whether the supplied spelling was いい or いー.
        repeated = (ids[positions] == ids[positions + 1]) | (ids[positions] == vowels)
        scores[positions[repeated], 0] = -np.inf
    return scores[: len(ids)]


def equivalent(a, b, previous):
    if a == b or {a, b} in ({"ず", "づ"}, {"じ", "ぢ"}, {"お", "を"}):
        return True
    return bool(
        previous
        and "ー" in (a, b)
        and (b if a == "ー" else a) in VOWEL_STRETCH.get(previous[-1], "")
    )


def length_alias(first, second):
    # An e+i or o+u sequence may cross a word boundary (e.g. でいい).
    # Only pool an explicit mark and the same sustained vowel here.
    vowel = VOWEL_STRETCH.get(first[-1], "")[:1]
    if vowel and second in (vowel, "ー"):
        return "ー" if second == vowel else vowel


def support(mora, tokens, logits, *offsets):
    ids = [tokens.index(k) for k in mora]
    extensions = []
    for i, (first, second) in enumerate(zip(mora, mora[1:])):
        alias = length_alias(first, second)
        if alias and alias in tokens:
            extensions.append((i, tokens.index(alias)))
    scores = alternatives(logits, ids, extensions)
    if offsets:
        # Emissions can move between frames. Pool normalized edit probabilities
        # by mora so each view has equal weight, including for the alternative.
        views = np.stack([scores, *(alternatives(x, ids, extensions) for x in offsets)])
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


def uncertain_lengths(mora, evidence, times, f0, spans, boundaries, excluded):
    """Abstain on a close vowel/closure call contradicted by sustained voicing."""
    result = set()
    for i, (value, other) in evidence.items():
        if not (i and other == "っ" and 0.25 <= value < 0.5):
            continue
        if i in boundaries or i in excluded or i - 1 in excluded:
            continue
        if not length_alias(mora[i - 1], mora[i]):
            continue
        (start, cut), (onset, end) = spans[i - 1 : i + 1]
        if cut != onset or start >= cut or end <= cut:
            continue
        # A few periodic frames at the closure edge can leak from a vowel.
        # Require continuous voicing for more than a beat at this speaking rate.
        nearby = spans[max(0, i - 3) : i + 4]
        durations = nearby[:, 1] - nearby[:, 0]
        beat = np.median(durations[durations > 0])
        left = (start + cut) / 2
        right = cut + 0.8 * (end - cut)
        if right - left >= max(0.09, 1.1 * beat):
            frames = f0[(times >= left) & (times < right)]
            if len(frames) and np.all(frames > 0):
                result.add(i)
    return result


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
