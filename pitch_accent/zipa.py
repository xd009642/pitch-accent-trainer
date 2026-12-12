"""Recognize or align Japanese mora from ZIPA phone emissions."""

from functools import lru_cache
from pathlib import Path
import unicodedata

import numpy as np

from .acoustics import RATE, trim
from .reference import command, kana_phones, split_mora

VOWELS = frozenset("aiueo")
NASALS = frozenset({"ɴ", "ŋ", "ɲ", "n", "m", "ɱ"})
OBSTRUENTS = frozenset({"k", "g", "s", "z", "t", "d", "ɕ", "ʑ", "p", "b", "f"})
BASIC_KANA = (
    "あいうえおかきくけこがぎぐげごさしすせそざじずぜぞ"
    "たちつてとだでどなにぬねのはひふへほばびぶべぼ"
    "ぱぴぷぺぽまみむめもやゆよらりるれろわ"
)
YOON_BASES = "きぎしじちにひびぴみり"
LOAN_MORA = "ふぁ ふぃ ふぇ ふぉ うぃ うぇ うぉ てぃ でぃ とぅ どぅ しぇ じぇ ちぇ つぁ つぃ つぇ つぉ ゔぁ ゔぃ ゔぇ ゔぉ ゔ"

# Broad alternatives for the Japanese vowels and approximants. Keep the
# original model tokens in the result so pronunciation details remain visible.
ALIASES = dict.fromkeys("aäɑɐ", "a") | dict.fromkeys("uɯʊ", "u")
ALIASES |= {"ɪ": "i", "ɛ": "e", "ɔ": "o", "ɡ": "g", "ɾ": "r", "ɽ": "r", "ɹ": "r"}
ALIASES |= {"ʃ": "ɕ", "ʒ": "ʑ", "ɸ": "f", "ɰ": "w"}
AFFRICATES = {
    "ts": ("t", "s"),
    "tɕ": ("t", "ɕ"),
    "tʃ": ("t", "ɕ"),
    "dʑ": ("d", "ʑ"),
    "dʒ": ("d", "ʑ"),
    "dz": ("d", "z"),
}


def normalize_phone(token):
    base = "".join(
        ch
        for ch in unicodedata.normalize("NFD", token.strip())
        if not unicodedata.combining(ch) and ch not in "ˈˌᵝʷ"
    ).replace("ʲ", "j")
    if base.endswith("ː") and base != "ː":
        return (*normalize_phone(base[:-1]), "ː")
    if base.endswith("j") and base != "j":
        return (*normalize_phone(base[:-1]), "j")
    return AFFRICATES.get(base, (ALIASES.get(base, base),)) if base else ()


@lru_cache(maxsize=128)
def ipa_for_mora(kana):
    # Feed eSpeak its phone spelling to keep eSpeak's reading and yōon
    # behavior consistent with the acoustic template.
    spelling = "".join(kana_phones(kana))
    raw = command(
        ["espeak-ng", "-v", "ja", "-q", "--ipa", "--sep=|", "--stdin"],
        f"[[{spelling}]]\n".encode(),
    ).decode()
    return tuple(phone for token in raw.split("|") for phone in normalize_phone(token))


def expected_phones(mora):
    groups = [() if kana in {"ー", "っ"} else ipa_for_mora(kana) for kana in mora]
    phones = []
    for i, (kana, group) in enumerate(zip(mora, groups, strict=True)):
        if kana == "ー":
            alternatives = {"ː"}
            if phones:
                alternatives.update(phones[-1][1] & VOWELS)
            phones.append((i, alternatives, "length"))
        elif kana == "っ":
            onset = groups[i + 1][:1] if i + 1 < len(groups) else ()
            phones.append((i, {"ʔ", *onset}, "closure"))
        elif kana == "ん":
            phones.append((i, NASALS, "nasal"))
        else:
            for phone in group:
                alternatives = {phone}
                # When the prompt writes both mora as kana (いい), some
                # recognizers still emit a single vowel and a length mark.
                repeated_vowel = (
                    len(group) == 1
                    and phones
                    and phone in VOWELS
                    and phone in phones[-1][1]
                )
                if repeated_vowel:
                    alternatives.add("ː")
                phones.append((i, alternatives, "length" if repeated_vowel else phone))
    return phones


def matching_phones(expected, observed):
    """Align accepted pairs with insertions and omissions in either sequence."""
    n, m = len(expected), len(observed)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, :] = np.arange(m + 1)
    trace = np.zeros((n + 1, m + 1), dtype=np.uint8)
    trace[0, 1:] = 2
    trace[1:, 0] = 1
    for i, (_, alternatives, kind) in enumerate(expected, start=1):
        # Without a separate closure token, anchor the recognized onset to its
        # audible CV mora instead of assigning it to っ.
        omission = 0.55 if kind in {"closure", "length"} else 1.0
        cost[i, 0] = cost[i - 1, 0] + omission
        for j, (phone, _) in enumerate(observed, start=1):
            total = (
                cost[i - 1, j - 1] if phone in alternatives else np.inf,
                cost[i - 1, j] + omission,
                cost[i, j - 1] + 1,
            )
            step = min(range(3), key=total.__getitem__)
            cost[i, j] = total[step]
            trace[i, j] = step

    matches = []
    i, j = n, m
    while i or j:
        step = trace[i, j]
        if not step:
            matches.append((i - 1, j - 1))
        i -= step != 2
        j -= step != 1
    return matches[::-1]


def timed_phones(tokens, timestamps, duration):
    times = np.asarray(timestamps, dtype=float)
    if (
        len(tokens) != len(times)
        or not np.isfinite(times).all()
        or np.any(np.diff(times) < 0)
        or np.any(times < 0)
        or np.any(times > duration + 0.020)
    ):
        raise ValueError(
            "ZIPA returned invalid phone timestamps. Check the model and Sherpa version."
        )

    observed = []
    last = ()
    for token, time in zip(tokens, times, strict=True):
        group = normalize_phone(token)
        if group and group[-1] == "ː":
            # A length mark after an obstruent supplies a closure onset and a
            # release. If the model combines them in one token, the closure
            # has no separate timing and stays zero-width.
            consonant = group[:-1] or last
            if consonant and consonant[0] in OBSTRUENTS and consonant[-1] not in VOWELS:
                onset = time
                if len(group) == 1:
                    onset = observed[-len(last)][1]
                    del observed[-len(last) :]
                observed.append((consonant[0], onset))
                group = consonant
        observed.extend((phone, time) for phone in group)
        last = group
    return observed


@lru_cache(maxsize=1)
def mora_inventory():
    choices = [
        *BASIC_KANA,
        *(base + suffix for base in YOON_BASES for suffix in "ゃゅょ"),
        *LOAN_MORA.split(),
    ]
    inventory = {}
    for kana in choices:
        phones = ipa_for_mora(kana)
        if phones and phones[-1] in VOWELS:
            inventory.setdefault(phones, kana)
    # Some IPA streams use these allophones instead of eSpeak's form.
    inventory.update({("ɲ", "i"): "に", ("ʑ", "i"): "じ", ("s", "i"): "し"})
    for vowel, kana in zip("aueo", "ざずぜぞ", strict=True):
        inventory.setdefault(("d", "z", vowel), kana)
    return inventory


def decode_mora(observed):
    """Segment a phone stream into a complete path of supported mora."""
    phones = tuple(phone for phone, _ in observed)
    inventory = mora_inventory()
    longest = max(map(len, inventory))
    # Work backward so stops or nasals can only be reinterpreted as special
    # mora when the rest of the phones still parse.
    suffixes = {len(phones): None}
    for i in range(len(phones) - 1, -1, -1):
        phone = phones[i]
        choices = [
            (inventory[key], i + size)
            for size in range(longest, 0, -1)
            if len(key := phones[i : i + size]) == size and key in inventory
        ]
        if i and phone in NASALS:
            choices.append(("ん", i + 1))
        if i and phone == "ː" and phones[i - 1] in VOWELS:
            choices.append(("ー", i + 1))
        if i and i + 1 < len(phones):
            following = phones[i + 1]
            if following in OBSTRUENTS and phone in {following, "ʔ"}:
                choices.append(("っ", i + 1))
        for kana, end in choices:
            if end in suffixes:
                suffixes[i] = kana, end
                break

    if not phones or 0 not in suffixes:
        raise ValueError(
            "Could not map the recognized phones to kana. Enter the intended reading or record again."
        )
    mora, anchors = [], []
    i = 0
    while i < len(phones):
        kana, end = suffixes[i]
        mora.append(kana)
        anchors.append(list(range(i, end)))
        i = end
    # Apply the same utterance length and kana constraints as the known path.
    split_mora("".join(mora))
    return mora, anchors


def decode_phone_trace(tokens, timestamps, duration, offset=0):
    observed = timed_phones(tokens, timestamps, duration)
    mora, anchors = decode_mora(observed)
    return mora, spans_from_anchors(anchors, observed, duration) + offset


def phone_spans(mora, tokens, timestamps, duration, offset=0):
    observed = timed_phones(tokens, timestamps, duration)
    expected = expected_phones(mora)
    matches = matching_phones(expected, observed)
    anchors = [[] for _ in mora]
    for i, j in matches:
        anchors[expected[i][0]].append(j)
    content = {i for i, _, kind in expected if kind not in {"closure", "length"}}
    matched_content = sum(bool(anchors[i]) for i in content)
    if not matched_content or matched_content / len(content) < 0.65:
        raise ValueError(
            "Too few recognized phones match the reading. Verify the prompt or record again."
        )

    return spans_from_anchors(anchors, observed, duration) + offset


def spans_from_anchors(anchors, observed, duration):
    spans = np.zeros((len(anchors), 2))
    end_times = np.array([time for _, time in observed] + [duration])
    end_times = np.clip(end_times, 0, duration)
    next_onset = duration
    for i in reversed(range(len(anchors))):
        ids = anchors[i]
        if not ids:
            # An unanchored mora must never claim the neighboring mora's audio.
            spans[i] = next_onset
            continue
        start = end_times[ids[0]]
        # The last token can cover as many as two mora when it is a length mark.
        max_tail = 0.36 if observed[ids[-1]][0] == "ː" else 0.18
        end = min(end_times[ids[-1] + 1], end_times[ids[-1]] + max_tail, next_onset)
        spans[i] = start, end
        next_onset = start

    # An explicit length mark can arrive late in a sustained vowel. Assign
    # both mora equal shares of the vowel region when its boundaries are known.
    for i in range(1, len(anchors)):
        if not anchors[i] or not anchors[i - 1]:
            continue
        prev, current = anchors[i - 1][-1], anchors[i][0]
        if observed[current][0] == "ː" and prev + 1 == current:
            vowel_interval = spans[i, 1] - end_times[prev]
            boundary = end_times[prev] + vowel_interval / 2
            spans[i - 1, 1] = boundary
            spans[i, 0] = boundary
    return spans


@lru_cache(maxsize=2)
def load_zipa(directory):
    model = directory / "model.int8.onnx"
    tokens = directory / "tokens.txt"
    if not model.is_file() or not tokens.is_file():
        raise RuntimeError(
            f"Put the ZIPA model.int8.onnx and tokens.txt in {directory}."
        )
    try:
        import sherpa_onnx
    except ImportError as exc:
        raise RuntimeError("Install sherpa-onnx to use ZIPA phone alignment.") from exc
    return sherpa_onnx.OfflineRecognizer.from_zipformer_ctc(
        model=str(model),
        tokens=str(tokens),
        num_threads=2,
        provider="cpu",
    )


def recognize_zipa(audio, reading, directory):
    speech, offset = trim(audio)
    recognizer = load_zipa(Path(directory).resolve())
    stream = recognizer.create_stream()
    stream.accept_waveform(RATE, speech)
    recognizer.decode_stream(stream)
    result = stream.result
    duration = len(speech) / RATE
    heard = None
    if reading is None:
        mora, spans = decode_phone_trace(
            result.tokens, result.timestamps, duration, offset
        )
        heard = "".join(mora)
    else:
        mora = split_mora(reading)
        spans = phone_spans(mora, result.tokens, result.timestamps, duration, offset)
    phones = [
        {"ipa": token, "start": round(time + offset, 3)}
        for token, time in zip(result.tokens, result.timestamps, strict=True)
        if token.strip()
    ]
    return mora, spans, heard, phones
