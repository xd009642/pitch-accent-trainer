"""Prompt readings and the timing template used by the offline aligner."""

import ctypes as c
from ctypes.util import find_library
import csv
from functools import lru_cache
import re
import subprocess
from threading import Lock
import unicodedata

import numpy as np

SMALL = frozenset("ぁぃぅぇぉゃゅょゎ")
EXAMPLE = "すみません注文もいいですか？"


def command(args, data):
    try:
        return subprocess.run(
            args, input=data, capture_output=True, check=True, timeout=10
        ).stdout
    except FileNotFoundError as exc:
        raise RuntimeError(f"Install {args[0]} to use this analysis mode.") from exc
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"{args[0]} could not process the input.") from exc


def to_hiragana(text):
    text = unicodedata.normalize("NFKC", text)
    return "".join(chr(ord(ch) - 96) if "ァ" <= ch <= "ヶ" else ch for ch in text)


def tokenize_mora(reading):
    """Segment even an overlong decoder hypothesis so its insertions count."""
    mora = []
    for ch in to_hiragana(reading):
        if ch in SMALL:
            if not mora or mora[-1][-1] in SMALL or mora[-1] in {"ん", "っ", "ー"}:
                raise ValueError(f"Give {ch} a preceding kana.")
            mora[-1] += ch
        elif "ぁ" <= ch <= "ゖ" or ch == "ー":
            if ch in {"っ", "ー"} and (not mora or (ch == "っ" and mora[-1] == "っ")):
                raise ValueError(f"Check the placement of {ch} in the reading.")
            mora.append(ch)
        elif not (ch.isspace() or unicodedata.category(ch).startswith("P")):
            raise ValueError(f"The reading contains {ch}. Use hiragana or katakana.")
    if not mora:
        raise ValueError("Enter a Japanese prompt or its kana reading.")
    return mora


def split_mora(reading):
    mora = tokenize_mora(reading)
    if len(mora) > 48:
        raise ValueError("Use a prompt of up to 48 mora.")
    return mora


def prompt_reading(prompt):
    rows = command(["mecab"], prompt.encode()).decode().splitlines()
    parts = []
    for row in rows:
        if row == "EOS":
            continue
        surface, _, rest = row.partition("\t")
        fields = next(csv.reader([rest]), [])
        if all(
            ch.isspace() or unicodedata.category(ch).startswith("P") for ch in surface
        ):
            continue
        value = fields[8] if len(fields) > 8 and fields[8] != "*" else surface
        parts.append(to_hiragana(value))
    return " ".join(parts)


@lru_cache(maxsize=128)
def kana_phones(mora):
    # Isolate each mora to keep eSpeak from collapsing adjacent vowels. Feed the
    # resulting phones back as a continuous stream so templates retain transitions.
    if len(mora) == 2 and mora[1] in "ゃゅょ":
        if mora[0] in "しちじぢ":
            onset = {"し": "s\\", "ち": "t_s\\", "じ": "d_z\\", "ぢ": "d_z\\"}[mora[0]]
            return (onset, {"ゃ": "a", "ゅ": "u", "ょ": "o"}[mora[1]])
        stem = kana_phones(mora[0])
        return (*stem[:-1], "_j", {"ゃ": "a", "ゅ": "u", "ょ": "o"}[mora[1]])
    data = command(
        ["espeak-ng", "-v", "ja", "-q", "-x", "--sep=|", "--stdin"],
        (mora + "\n").encode(),
    )
    phones = tuple(part.strip("' ,") for part in data.decode().strip().split("|"))
    if not all(re.fullmatch(r"[A-Za-z0-9_\\`:@]+", part) for part in phones):
        raise ValueError(
            f"eSpeak NG has no usable template for {mora}. Check the pronunciation."
        )
    return phones


class EventID(c.Union):
    _fields_ = [("number", c.c_int), ("name", c.c_char_p), ("string", c.c_char * 8)]


class Event(c.Structure):
    _fields_ = [
        ("type", c.c_int),
        ("identifier", c.c_uint),
        ("text_position", c.c_int),
        ("length", c.c_int),
        ("audio_position", c.c_int),
        ("sample", c.c_int),
        ("user_data", c.c_void_p),
        ("id", EventID),
    ]


Callback = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_short), c.c_int, c.POINTER(Event))
espeak_lock = Lock()


@lru_cache(maxsize=1)
def espeak():
    library = find_library("espeak-ng")
    if library is None:
        raise RuntimeError(
            "Install the eSpeak NG shared library for offline alignment."
        )
    lib = c.CDLL(library)
    lib.espeak_Initialize.argtypes = [c.c_int, c.c_int, c.c_char_p, c.c_int]
    lib.espeak_SetSynthCallback.argtypes = [Callback]
    lib.espeak_SetSynthCallback.restype = None
    lib.espeak_SetVoiceByName.argtypes = [c.c_char_p]
    lib.espeak_Synth.argtypes = [
        c.c_char_p,
        c.c_size_t,
        c.c_uint,
        c.c_int,
        c.c_uint,
        c.c_uint,
        c.POINTER(c.c_uint),
        c.c_void_p,
    ]
    # AUDIO_OUTPUT_SYNCHRONOUS (2) and espeakINITIALIZE_PHONEME_EVENTS (1).
    rate = lib.espeak_Initialize(2, 0, None, 1)
    if rate <= 0 or lib.espeak_SetVoiceByName(b"ja") != 0:
        raise RuntimeError("eSpeak NG could not load its Japanese voice.")
    return lib, rate


def synthesize(phones):
    blocks = []
    timings = []

    @Callback
    def receive(wave, size, events):
        if size:
            blocks.append(np.ctypeslib.as_array(wave, shape=(size,)).copy())
        i = 0
        while events[i].type:
            if events[i].type == 7:  # espeakEVENT_PHONEME
                timings.append(
                    (events[i].id.string.decode(), events[i].audio_position / 1000)
                )
            i += 1
        return 0

    data = ("[[" + phones + "]]").encode()
    with espeak_lock:  # The library has a process-global voice and callback.
        lib, rate = espeak()
        lib.espeak_SetSynthCallback(receive)
        # espeakCHARS_UTF8 | espeakPHONEMES (0x101).
        status = lib.espeak_Synth(data, len(data) + 1, 0, 1, 0, 0x101, None, None)
    if status or not blocks:
        raise ValueError("eSpeak NG could not build a reference for this reading.")
    return np.concatenate(blocks).astype(np.float32) / 32768, rate, timings


def template(mora):
    phones = []
    groups = []
    split_at = set()
    for i, kana in enumerate(mora):
        if kana == "ー":
            if (
                not phones
                or phones[-1].rstrip(":") not in "aiueo"
                or phones[-1].endswith(":")
            ):
                raise ValueError(
                    "Use a long-vowel mark immediately after a vowel mora."
                )
            phones[-1] += ":"
            split_at.add(len(groups))
            groups.append(len(phones) - 1)
            continue
        group = ("_:",) if kana == "っ" else kana_phones(kana)
        if (
            len(group) == 1
            and group[0] in {"a", "i", "u", "e", "o"}
            and phones
            and phones[-1] == group[0]
            # In のおー the second お belongs to the following long vowel.
            and (i + 1 == len(mora) or mora[i + 1] != "ー")
        ):
            phones[-1] += ":"
            split_at.add(len(groups))
            groups.append(len(phones) - 1)
            continue
        groups.append(len(phones))
        phones.extend(group)

    wave, rate, timings = synthesize("".join(phones))
    expected = [phone.rstrip(":") if phone != "_:" else phone for phone in phones]
    actual = [phone.lstrip("'") for phone, _ in timings]
    if actual[: len(expected)] != expected or len(timings) <= len(expected):
        raise ValueError(
            "eSpeak NG changed the expected phone sequence. Use a different kana reading."
        )
    starts = []
    for i, index in enumerate(groups):
        start = timings[index][1]
        if i in split_at:
            start = (start + timings[index + 1][1]) / 2
        starts.append(start)
    return wave, rate, np.array([*starts, timings[len(phones)][1]])
