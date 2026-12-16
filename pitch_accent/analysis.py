"""Analysis results shared by the CLI and the browser."""

from math import log2
from pathlib import Path
from shutil import which

import numpy as np

from .acoustics import (
    RATE,
    align,
    decode,
    final_voicing_end,
    mora_pitches,
    pitch_tracks,
    short_vowel_pitches,
)
from .ctc import VOWEL_STRETCH, recognize
from .local_model import recognize_mora
from .prosody import estimate_accent
from .reference import prompt_reading, split_mora, tokenize_mora
from .words import accent_phrases, unidic_prompt
from .mecari import mecari_phrases
from .coaching import (
    PAUSE,
    equivalent,
    length_alias,
    pace,
    pronunciation,
    uncertain_lengths,
)
from .zipa import recognize_zipa
from .zipa_mora import recognize_practice

DRILLS = [
    {
        "word": "雨が",
        "meaning": "Rain + ga",
        "reading": "あめが",
        "target": "HLL",
        "particle": True,
    },
    {
        "word": "飴が",
        "meaning": "Candy + ga",
        "reading": "あめが",
        "target": "LHH",
        "particle": True,
    },
    {
        "word": "赤",
        "meaning": "Red",
        "reading": "あか",
        "target": "HL",
        "particle": False,
    },
    {
        "word": "赤い",
        "meaning": "Red (adjective)",
        "reading": "あかい",
        "target": "LHH",
        "particle": False,
    },
]
# Changes below roughly a semitone usually make poor feedback from a single take.
MOVEMENT_THRESHOLD = 1.2


def movement(first, second):
    if first is None or second is None:
        return None
    delta = 12 * log2(second / first)
    if delta >= MOVEMENT_THRESHOLD:
        return "rise"
    if delta <= -MOVEMENT_THRESHOLD:
        return "fall"
    return "level"


def compare(target, readings, pitches):
    comparisons = []
    for i, (first, second) in enumerate(zip(target, target[1:])):
        expected = "level" if first == second else ("rise" if second == "H" else "fall")
        actual = movement(pitches[i], pitches[i + 1])
        comparisons.append(
            {
                "from": readings[i],
                "to": readings[i + 1],
                "expected": expected,
                "heard": actual,
                "match": None if actual is None else actual == expected,
            }
        )
    return comparisons


def _glide(first, second):
    """Measure the continuous run touching both sides of a long vowel cut."""
    gaps = np.flatnonzero(first == 0)
    if gaps.size:
        first = first[gaps[-1] + 1 :]
    gaps = np.flatnonzero(second == 0)
    if gaps.size:
        second = second[: gaps[0]]
    if min(len(first), len(second)) < 3:
        return None
    # Demand an ordered glide, not just two different endpoints on a scoop.
    start = np.median(first[:3])
    end = np.median(second[-3:])
    mid = np.median(np.r_[first[-3:], second[:3]])
    if min(start, end) <= mid <= max(start, end):
        return movement(start, end)


def _voiced_edges(track):
    """Robust endpoints, tolerating at most two missed 10 ms frames."""
    voiced = np.flatnonzero(track > 0)
    if len(voiced) < 6 or np.any(np.diff(voiced) > 3):
        return None
    return np.median(track[voiced[:3]]), np.median(track[voiced[-3:]])


def _late_falls(pairs, tracks, pitches):
    for i, pair in pairs.items():
        if pair["expected"] != "fall" or pair["match"] is not False:
            continue
        high, low = _voiced_edges(tracks[i]), _voiced_edges(tracks[i + 1])
        if high is None or low is None:
            continue
        # The pitch may stay high into the following beat. Require the fall
        # itself there, with a lower landing than the preceding high.
        if (
            movement(high[1], low[0]) == "level"
            and movement(*low) == "fall"
            and movement(high[1], low[1]) == "fall"
            and movement(low[0], pitches[i + 1]) != "rise"
        ):
            pair.update(match=True, reason="late_fall")
            continue
        following = pairs.get(i + 1)
        if (
            following
            and following["expected"] == "level"
            and following["heard"] == "fall"
            and movement(*high) == "rise"
            and movement(high[1], pitches[i + 1]) == "level"
            and movement(high[1], pitches[i + 2]) == "fall"
        ):
            # A ramp into a plateau with a drop a whole boundary later is
            # ambiguous. Neither confirm the accent nor count two errors.
            pair.update(match=None, reason="uncertain_drop")
            following.update(match=None, reason="uncertain_drop")


def _low_tails(pairs, tracks, pitches, target):
    """Distinguish continuing declination and final intonation from new steps."""
    for i, pair in pairs.items():
        if target[i : i + 2] != "LL" or pair["match"] is None:
            continue
        if i + 2 == len(tracks):
            penultimate = _voiced_edges(tracks[i])
            last = _voiced_edges(tracks[-1])
            if (
                last is not None
                and penultimate is not None
                and movement(penultimate[1], last[0]) == "level"
                and 12 * log2(last[1] / last[0]) >= 2 * MOVEMENT_THRESHOLD
            ):
                pair.update(match=True, reason="final_rise")
                continue
        previous = pairs.get(i - 1)
        if not previous or pair["heard"] != "fall" or previous["heard"] != "fall":
            continue
        low = _voiced_edges(tracks[i])
        # Low is relative. Require a descent already underway in the
        # intervening low beat, not a new step from a level plateau.
        if (
            low is not None
            and 12 * log2(low[0] / low[1]) >= MOVEMENT_THRESHOLD / 2
            and pitches[i + 1] < low[1]
        ):
            pair.update(match=True, reason="declination")


def pitch_feedback(target, mora, pitches, times, f0, spans, boundaries, excluded):
    pauses = spans[1:, 0] - spans[:-1, 1] >= PAUSE - 1e-9
    pairs = {}
    for i, pair in enumerate(compare(target, mora, pitches)):
        if i + 1 in boundaries or pauses[i] or i in excluded or i + 1 in excluded:
            continue
        pairs[i] = dict(index=i, **pair)
    edges = np.searchsorted(times, spans - 1e-9)
    tracks = [f0[left:right] for left, right in edges]
    for i, pair in pairs.items():
        if (
            pair["heard"] == "level"
            and spans[i, 1] == spans[i + 1, 0]
            and length_alias(mora[i], mora[i + 1])
        ):
            glide = _glide(tracks[i], tracks[i + 1])
            if glide in ("rise", "fall"):
                pair.update(
                    heard=glide, match=glide == pair["expected"], reason="glide"
                )
    _late_falls(pairs, tracks, pitches)
    _low_tails(pairs, tracks, pitches, target)
    return list(pairs.values())


def observed_drop(pitches):
    moves = [movement(a, b) for a, b in zip(pitches, pitches[1:])]
    falls = [i for i, move in enumerate(moves, start=1) if move == "fall"]
    if len(falls) == 1:
        return {"state": "fall", "after": falls[0]}
    if len(falls) > 1:
        return {"state": "multiple"}
    if not moves or None in moves:
        return {"state": "unclear"}
    return {"state": "no_internal_fall"}


def compatible_reading(mora, expected):
    return len(mora) == len(expected) and all(
        equivalent(x, y, mora[i - 1] if i else None)
        for i, (x, y) in enumerate(zip(mora, expected, strict=True))
    )


def sentence_reading(text, dictionary_reading):
    primary = [k for _, group, _ in mecari_phrases(text) for k in group]
    other = [k for _, group, _ in accent_phrases(text) for k in group]
    if not other:
        reading = dictionary_reading
        if reading is None and (not primary or which("mecab")):
            reading = prompt_reading(text)
        if not primary:
            return reading
        if reading:
            try:
                other = tokenize_mora(reading)
            except ValueError:
                # A dictionary can leave digits or a foreign name unconverted.
                return "".join(primary)
    # Keep the acoustic model's spelling of equivalent long vowels (いい / いー).
    if primary and not compatible_reading(other, primary):
        return "".join(primary)
    return "".join(other)


def resolve_prompt(prompt, reading, target, dictionary_dir):
    dictionary_reading, options, dictionary_particle = None, [], False
    prompt = prompt.strip()
    reading = reading.strip()
    target = "".join(target.upper().split())
    if dictionary_dir and prompt and (not reading or not target):
        dictionary_reading, options, dictionary_particle = unidic_prompt(
            prompt, dictionary_dir, reading=reading
        )
    if not reading and prompt:
        reading = (
            dictionary_reading
            if options
            else sentence_reading(prompt, dictionary_reading)
        )
    return reading or None, target, dictionary_reading, options, dictionary_particle


def resolve_target(target, mora, dictionary_reading, options):
    source = "Practice target" if target else None
    if options and split_mora(dictionary_reading) == mora:
        if not target and len(options) == 1:
            target, source = options[0], "UniDic target"
    else:
        options = []
    if target and (len(target) != len(mora) or set(target) - {"H", "L"}):
        raise ValueError(f"Enter one H or L for each of the {len(mora)} mora.")
    return target, source, options


def matching_phrases(plan, mora):
    expected = [k for _, group, _ in plan for k in group]
    if not compatible_reading(mora, expected):
        return []
    phrases = []
    offset = 0
    for surface, group, pattern in plan:
        phrases.append(
            dict(text=surface, offset=offset, count=len(group), pattern=pattern)
        )
        offset += len(group)
    return phrases


def targets(text, mora, target, dictionary_reading, options):
    target, source, options = resolve_target(target, mora, dictionary_reading, options)
    if target or not text:
        return target, source, options, []
    text = text.strip()
    primary = matching_phrases(mecari_phrases(text), mora)
    other = accent_phrases(text)
    fallback = matching_phrases(other, mora)
    for source, phrases in (
        ("Mecari estimate", primary),
        ("Open JTalk estimate", fallback),
    ):
        if not phrases:
            continue
        pattern = "".join(p["pattern"] for p in phrases)
        if options and pattern not in options:
            continue
        if phrases is primary and other:
            # A shared H/L substring alone is not agreement if a phrase break moved.
            checks = {p["offset"]: p["pattern"] for p in fallback}
            for phrase in phrases:
                if not fallback:
                    phrase["open_jtalk"] = "reading differs"
                elif checks.get(phrase["offset"]) == phrase["pattern"]:
                    phrase["open_jtalk"] = "agrees"
                else:
                    phrase["open_jtalk"] = "differs"
        return pattern, source, options, phrases
    return "", None, options, []


def _lengthens(kana, following):
    return following == "ー" or following in VOWEL_STRETCH.get(kana[-1], "")


def _split_vowel(times, f0, spans, pair, measured):
    """Find two disjoint pitch windows in a late sustained vowel."""
    (start, cut), (_, stop) = spans
    left = np.searchsorted(times, max(start, cut - (0.06 if measured else 0.03)) - 1e-9)
    right = np.searchsorted(times, min(stop, cut + 0.02 + 1e-9))
    onsets = np.flatnonzero(f0[left:right] > 0) + left
    if measured:
        # Frication can separate a previous vowel's tail from the sustained
        # vowel. Leave a measured beat alone without evidence of both runs.
        if not length_alias(*pair):
            return None
        first = np.searchsorted(times, start)
        onsets = [
            k
            for k in onsets
            if k >= first + 3
            and not np.any(f0[k - 2 : k])
            and np.any(f0[first : k - 2])
        ]
    if not len(onsets):
        return None
    onset = times[onsets[0]]
    tail = min(stop, final_voicing_end(times, f0, onset))
    if tail - onset < 0.10:
        return None
    middle = (onset + tail) / 2
    # Both halves are already inside one continuous vowel. Applying the
    # usual consonant margins again can discard a whole short beat.
    split, right = np.searchsorted(times, [middle, tail])
    spans[0, 1] = spans[1, 0] = middle
    return [float(np.median(f0[onsets[0] : split])), float(np.median(f0[split:right]))]


def aligned_pitches(
    times, f0, spans, mora, reduced, boundaries=(), *, audio=None, primary=None
):
    """Refine early CTC endpoints only where an actual voiced run supports it."""
    if primary is None:
        primary = f0
    pitches = mora_pitches(times, f0, spans, mora)
    for i, kana in enumerate(mora):
        if kana == "っ" or i in reduced:
            continue
        start, end = spans[i]
        if end <= start:
            continue
        last = i + 1 == len(mora)
        if last and pitches[i] is not None:
            # When the vowel is already measured, require voicing on both
            # sides of the cut. Do not attach a new onset after a gap.
            cut = np.searchsorted(times, end)
            if 0 < cut < len(times) and primary[cut - 1] and primary[cut]:
                tail = final_voicing_end(times, primary, end)
                if tail - end >= 0.015:
                    stop = min(times[-1], tail + times[cut] - times[cut - 1])
                    pitch = mora_pitches(times, f0, [(start, stop)], [kana])[0]
                    if pitch is not None:
                        spans[i, 1] = stop
                        pitches[i] = pitch
            continue
        if (
            not last
            and i + 1 not in boundaries
            and i + 1 not in reduced
            and spans[i + 1, 0] == end
            and _lengthens(kana, mora[i + 1])
        ):
            # A recovered edge can fill the short interruption before a
            # new vowel. Keep that interruption for an already populated cut.
            measured = pitches[i] is not None
            pair = _split_vowel(
                times,
                primary if measured else f0,
                spans[i : i + 2],
                mora[i : i + 2],
                measured,
            )
            if pair:
                pitches[i : i + 2] = pair
                continue
        if pitches[i] is not None:
            continue
        if last or (mora[i + 1] == "っ" and spans[i + 1, 0] > end):
            extended = final_voicing_end(times, f0, end)
            if not last:
                extended = min(extended, spans[i + 1, 0])
            if extended > end:
                pitch = mora_pitches(times, f0, [(start, extended)], [kana])[0]
                if pitch is not None:
                    spans[i, 1] = extended
                    pitches[i] = pitch
                    continue
        # A short vowel may only have a few reliable frames before the cut.
        # Require a continuous run in this mora, away from the previous vowel.
        frames = f0[(times >= start + 0.02) & (times < end)]
        voiced = np.flatnonzero(frames > 0)
        if voiced.size >= 3:
            run = max(
                np.split(voiced, np.flatnonzero(np.diff(voiced) > 1) + 1), key=len
            )
            if (
                len(run) >= 3
                and frames[run].max() < 1.20 * frames[run].min()
                and (run[-1] >= len(frames) // 2 or (run[0] > 0 and len(run) >= 4))
            ):
                pitches[i] = float(np.median(frames[run]))
                continue

        # In slow speech the capped CTC margins can cut through a late vowel.
        # Require steady voicing already inside this mora and across the cut,
        # reserving at least half the unassigned time for the next onset.
        if last or i + 1 in boundaries or i + 1 in reduced or mora[i + 1] == "っ":
            continue
        gap = spans[i + 1, 0] - end
        if not 0 < gap < PAUSE - 1e-9:
            continue
        stop = end + min(gap / 2, 0.05)
        left, right = np.searchsorted(times, [end - 1e-9, stop - 1e-9])
        if not left or times[left - 1] < start + 0.02 or right - left < 3:
            continue
        across_cut = f0[left - 1 : right]
        if across_cut.max() < 1.20 * across_cut.min():
            spans[i, 1] = stop
            pitches[i] = float(np.median(across_cut))
    if (
        audio is not None
        and len(mora) == 2
        and None in pitches
        and not reduced
        and 1 not in boundaries
        and spans[0, 1] == spans[1, 0]
        and _lengthens(*mora)
    ):
        # Moving the shared cut changes both measurement windows. Replace
        # them together only if two disjoint groups of frames support it.
        pair = short_vowel_pitches(audio, times, f0, spans)
        if None not in pair:
            return pair
    return pitches


def analyze(data, **options):
    return analyze_audio(decode(data), **options)


def analyze_audio(
    audio,
    *,
    prompt="",
    reading="",
    target="",
    particle=False,
    model_dir=None,
    zipa_dir=None,
    mora_model=None,
    reazon_dir=None,
    accent_model=None,
    dictionary_dir=None,
    praat=False,
):
    if sum(bool(value) for value in (model_dir, zipa_dir, mora_model)) > 1:
        raise ValueError("Select one recognition model.")
    if reazon_dir and not (
        mora_model and Path(mora_model).is_dir() and Path(mora_model).name != "robust"
    ):
        raise ValueError("ReazonSpeech requires the paired ZIPA model directory.")
    reading, target, dictionary_reading, options, dictionary_particle = resolve_prompt(
        prompt, reading, target, dictionary_dir
    )
    prompted = reading is not None
    phones = []
    uncertain = set()
    recovered = False
    transcript = acoustic = evidence = None
    reduced = {}
    alignment_warning = None
    if model_dir:
        mora, spans, heard, alignment_warning = recognize(audio, reading, model_dir)
        method = "Kana CTC"
    elif mora_model and Path(mora_model).is_dir():
        directory = Path(mora_model).resolve()
        mora, spans, heard, alignment_warning, trace = recognize_practice(
            audio, reading, directory, reazon_dir, dictionary_dir=dictionary_dir
        )
        transcript = trace.transcript
        acoustic = trace.acoustic_reading
        evidence = trace.scores
        reduced = trace.reductions
        uncertain = trace.uncertain
        recovered = trace.recovered
        method = (
            "ZIPA mora CTC"
            if directory.name == "robust"
            else "ZIPA mora CTC · two heads"
        )
        if reazon_dir:
            method = "ReazonSpeech + ZIPA" if transcript else "ZIPA fallback"
    elif mora_model:
        mora, spans, heard, alignment_warning = recognize_mora(
            audio, reading, mora_model
        )
        method = "Kokoro mora CTC"
    elif zipa_dir:
        mora, spans, heard, phones = recognize_zipa(audio, reading, zipa_dir)
        method = "ZIPA phone alignment"
    else:
        if reading is None:
            raise ValueError(
                "Enter a practice prompt or configure a recognition model."
            )
        mora = split_mora(reading)
        heard = None
        spans, stretch = align(audio, mora)
        method = "Acoustic template"
        # The template is a synthesized voice, so its timing only supports
        # a coarse check for gross truncation or extra speech.
        if len(mora) > 1 and stretch < 0.30:
            alignment_warning = (
                "The take is very short for this reading. Record the whole prompt."
            )
        elif len(mora) > 1 and stretch > 4.0:
            alignment_warning = (
                "The take is very long for this reading. Record just the prompt."
            )

    if not prompted and transcript and dictionary_dir and not target:
        dictionary_reading, options, dictionary_particle = unidic_prompt(
            transcript, dictionary_dir, reading="".join(mora)
        )
    target, source, options, phrases = targets(
        prompt.strip() if prompted else transcript,
        mora,
        target,
        dictionary_reading,
        options,
    )
    if options and source != "Practice target":
        particle = particle or dictionary_particle
    if particle and len(mora) < 2:
        raise ValueError("Include the word before marking a final particle.")

    aligned = np.count_nonzero(spans[:, 1] > spans[:, 0])
    beats = len(evidence) if reduced else len(mora)
    if alignment_warning is None and aligned * 3 < 2 * beats:
        alignment_warning = (
            "Too few mora have usable timings. Check the reading and record again."
        )

    times, primary, f0 = pitch_tracks(audio, praat=praat)
    boundaries = {p["offset"] for p in phrases}
    excluded = reduced.keys() | uncertain
    # Each backend returns half-open intervals. CTC permits gaps across pauses.
    if mora_model and not alignment_warning:
        pitches = aligned_pitches(
            times, f0, spans, mora, excluded, boundaries, audio=audio, primary=primary
        )
        for i in uncertain:
            pitches[i] = None
    else:
        pitches = mora_pitches(times, f0, spans, mora)
    if not np.any(f0 > 0) or (
        not alignment_warning and all(value is None for value in pitches)
    ):
        raise ValueError(
            "No usable pitch was found in the aligned mora. Try a clearer recording."
        )
    pitch_reference = float(np.median(f0[f0 > 0]))
    # A pause or a sentence/question ending makes the single-word model a
    # poor explanation for the contour, even when there are very few mora.
    pauses = spans[1:, 0] - spans[:-1, 1] >= PAUSE - 1e-9
    has_pause = np.any(pauses)
    single_phrase = not alignment_warning and not has_pause
    coaching_note = None
    if has_pause and target and not phrases and not alignment_warning:
        coaching_note = (
            "A pause separates the mora. Say the prompt in one phrase to compare pitch."
        )
    accent = None
    if (
        single_phrase
        and len(phrases) <= 1
        and not excluded
        and not any(ch in (prompt + (reading or "")) for ch in "。！？!?、")
    ):
        if accent_model is None:
            accent = estimate_accent(pitches, particle=particle)
        else:
            try:
                from .accent_model import classify_accent
            except ImportError as exc:
                raise RuntimeError(
                    "Install the train extra to use the JSUT accent model."
                ) from exc
            accent = classify_accent(accent_model, times, f0, spans, pitches, particle)
            if accent is None and 2 <= len(mora) <= 8 + int(particle):
                coaching_note = "No confident accent estimate. Try a clear word with が in one phrase."
    feedback = []
    if target and not alignment_warning and (phrases or single_phrase):
        feedback = pitch_feedback(
            target, mora, pitches, times, primary, spans, boundaries, excluded
        )
    if evidence and not alignment_warning:
        details = pronunciation(mora, pitches, evidence, reduced)
        for i in uncertain_lengths(
            mora, evidence, times, primary, spans, boundaries, excluded
        ):
            details[i] = dict(score=None, reason="uncertain_length")
        for i in uncertain:
            details[i] = dict(score=None, reason="uncertain_timing")
    else:
        details = [None] * len(mora)
    return {
        "transcript": transcript,
        "acoustic_reading": acoustic,
        "phrases": phrases,
        "pace": pace(spans) if not alignment_warning and not uncertain else None,
        "prompted": prompted,
        "alignment_recovered": recovered,
        "prompt": prompt or None,
        "reading": "".join(mora),
        "method": method,
        "recognized": heard,
        "alignment_warning": alignment_warning,
        "coaching_note": coaching_note,
        "phones": phones,
        "duration": round(len(audio) / RATE, 3),
        "particle": particle,
        "target": target or None,
        "target_source": source,
        "target_options": [pattern for pattern in options if pattern != target]
        if source != "Practice target"
        else [],
        "mora": [
            {
                "kana": kana,
                "pronunciation": detail,
                "start": round(float(start), 3),
                "end": round(float(end), 3),
                "hz": round(pitch, 1) if pitch is not None else None,
            }
            for kana, (start, end), pitch, detail in zip(
                mora, spans, pitches, details, strict=True
            )
        ],
        "f0": [
            [round(float(t), 3), round(float(hz), 1) if hz else None]
            for t, hz in zip(times, f0)
        ],
        "pitch_reference_hz": round(pitch_reference, 1),
        "pitch_tracker": "sequence+praat" if praat else "sequence",
        "feedback": feedback,
        "accent": accent,
        "drop": observed_drop(pitches)
        if len(mora) <= 8 and single_phrase and len(phrases) <= 1 and not uncertain
        else None,
    }
