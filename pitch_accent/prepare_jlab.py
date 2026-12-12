"""Prepare local JLAB practice prompts and screen original dialogue for ASR training."""

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import wave
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .acoustics import RATE, decode, pcm_wav, pitch_track, trim
from .ctc import VOWEL_STRETCH
from .evaluate import edit_distance
from .prepare_asr import pronunciation
from .reazon import load_transducer, recognize_audio
from .reference import split_mora, tokenize_mora

DECK = "Japanese__Boosters__JLAB A.apkg"


def unpack(archive, name):
    return subprocess.run(
        ["zstd", "-dc"], input=archive.read(name), capture_output=True, check=True
    ).stdout


def clips(root, notes):
    # This particular export has short, length-delimited protobuf records with
    # numeric media names. Reject other layouts rather than shifting indices.
    with ZipFile(root / DECK) as archive:
        media = unpack(archive, "media")
        pos = 0
        index = 0
        seen = set()
        while pos < len(media):
            if media[pos] != 10 or media[pos + 1] >= 128:
                raise ValueError("Unexpected JLAB media record")
            end = pos + 2 + media[pos + 1]
            record = media[pos + 2 : end]
            match = re.fullmatch(
                rb"\n.([0-9]+)(?:_[0-9]+)?\.(mp3|jpg)\x10.+\x1a\x14(.{20})",
                record,
                re.S,
            )
            if not match:
                raise ValueError(f"Unexpected media entry {index}")
            if match[2] == b"mp3":
                key = int(match[1])
                audio = unpack(archive, str(index))
                if key in seen or hashlib.sha1(audio).digest() != match[3]:
                    raise ValueError(f"Invalid or duplicate audio for {key}")
                seen.add(key)
                yield notes[key], audio
            index += 1
            pos = end
        if seen != notes.keys():
            raise ValueError("JLAB notes and audio do not match")


def stereo(mp3):
    output = subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-protocol_whitelist",
            "pipe",
            "-f",
            "mp3",
            "-i",
            "pipe:0",
            "-ac",
            "2",
            "-ar",
            str(RATE),
            "-f",
            "f32le",
            "pipe:1",
        ],
        input=mp3,
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(output, "<f4").reshape(-1, 2)


def profile(channels, count):
    mid = channels.mean(axis=1)
    side = (channels[:, 0] - channels[:, 1]) / 2
    speech, _ = trim(mid)
    # Dialogue tends to be centered while background scores often span stereo.
    # Also measure the mid-channel noise floor, excluding codec padding.
    frames = np.lib.stride_tricks.sliding_window_view(mid, 640)[::160]
    powers = np.mean(frames**2, axis=1)
    live = np.flatnonzero(powers > powers.max() * 1e-6)
    powers = powers[live[0] : live[-1] + 1]
    low, high = np.percentile(powers, [10, 90])
    _, f0 = pitch_track(speech)
    voiced = f0[f0 > 0]
    if not len(voiced):
        raise ValueError("No pitch")
    bottom, median, top = np.percentile(voiced, [5, 50, 95])
    return dict(
        duration=round(len(mid) / RATE, 4),
        side_db=round(
            float(10 * np.log10(1e-12 + np.mean(side**2) / np.mean(mid**2))), 2
        ),
        contrast_db=round(float(10 * np.log10(high / max(low, 1e-12))), 2),
        peak=round(float(np.max(np.abs(mid))), 4),
        voiced=round(len(voiced) / len(f0), 3),
        hz=round(float(median), 1),
        span=round(float(12 * np.log2(top / bottom)), 2),
        rate=round(count * RATE / len(speech), 2),
    )


def screen(task):
    note, mp3, folder = task
    text = note["sentence"].strip()
    key = f"jlab-{note['note_id']}"
    row = dict(id=key, text=text, source=note["original_source"])
    reading, reason = pronunciation(text)
    if reason:
        return dict(row, error=reason)
    channels = stereo(mp3)
    try:
        measures = profile(channels, len(split_mora(reading)))
    except ValueError as e:
        return dict(row, error=str(e))
    audio = channels.mean(axis=1)
    row.update(measures, reading=reading)
    (folder / (key + ".wav")).write_bytes(pcm_wav(audio, RATE))
    return row


def recognize(task):
    folder, row = task
    audio = decode((folder / (row["id"] + ".wav")).read_bytes())
    model = load_transducer(Path.home() / "data/audio/reazon-k2")
    guess = recognize_audio(model, audio, Path("models/context"))
    return dict(id=row["id"], **guess)


def persistent_tone(audio):
    """Look for sustained notes, including quiet ones mixed into the center."""
    frames = np.lib.stride_tricks.sliding_window_view(audio, 1600)[::320]
    spectrum = np.fft.rfft(frames * np.hanning(1600))[:, 9:301]
    power = np.abs(spectrum) ** 2
    reference = np.percentile(power.sum(axis=1), 90)
    windows = np.lib.stride_tricks.sliding_window_view(power, 25, axis=0)
    if np.partition(windows, 2, axis=-1)[..., 2].max() > reference * 10 ** (-22 / 10):
        return True

    # At lower levels, require a near-constant phase advance for 31 hops.
    # A vowel can occupy the same frequency bin while its pitch drifts.
    step = spectrum[1:] * spectrum[:-1].conj()
    direction = step / np.maximum(np.abs(step), 1e-15)
    coherence = np.abs(
        np.lib.stride_tricks.sliding_window_view(direction, 31, axis=0).mean(axis=-1)
    )
    windows = np.lib.stride_tricks.sliding_window_view(power, 32, axis=0)
    floor = np.partition(windows, 4, axis=-1)[..., 4]
    return bool(np.any((coherence > 0.96) & (floor > reference * 1e-4)))


def reading_key(reading):
    # Match the pronunciation scorer's long-vowel and kana equivalences when
    # excluding evaluation prompts, even when the ASR spells them differently.
    units = tokenize_mora(reading.translate(str.maketrans("づぢを", "ずじお")))
    return tuple(
        "ー" if i and k in VOWEL_STRETCH.get(units[i - 1][-1], "") else k
        for i, k in enumerate(units)
    )


def rejection(row, guess, excluded):
    if "error" in row:
        return row["error"]
    if row["side_db"] > -25 or row["contrast_db"] < 22:
        return "stereo background or high noise floor"
    if row["peak"] >= 0.99 or row["duration"] < 0.85:
        return "peak or duration"
    # This is a deliberately narrow sample of adult conversational delivery.
    # Pitch alone cannot determine whether a performance sounds natural.
    if not 95 <= row["hz"] <= 290:
        return "outside selected pitch range"
    if row["span"] > 13 or not 4.3 <= row["rate"] <= 9.5 or row["voiced"] < 0.38:
        return "pitch range, timing or voicing"
    if reading_key(row["reading"]) in excluded:
        return "reserved or duplicate reading"
    mora = split_mora(row["reading"])
    if guess["fallback"] or reading_key(guess["reading"]) != reading_key(
        row["reading"]
    ):
        return "recognition mismatch"
    if not guess["zipa"] or edit_distance(mora, tokenize_mora(guess["zipa"])) > max(
        1, len(mora) // 6
    ):
        return "weak independent mora agreement"
    return None


def practice(notes, root):
    from unidic_lite import DICDIR

    from .guide import pitch_plan

    selected = json.loads((root / "jlab-selection.json").read_text())
    prompts = []
    for key in selected:
        text = notes[key]["sentence"].strip()
        plan = pitch_plan(prompt=text, dictionary_dir=DICDIR)
        prompts.append(
            dict(word=text, reading="".join(plan["mora"]), target=plan["target"])
        )
    return prompts


def export(folder, notes, dest):
    prompts = practice(notes, dest.parent)
    excluded = {
        reading_key(s)
        for s in json.loads((dest.parent / "jlab-exclusions.json").read_text())
    }
    excluded.update(reading_key(p["reading"]) for p in prompts)
    guesses = {
        r["id"]: r
        for r in map(json.loads, (folder / "recognize.jsonl").read_text().splitlines())
    }
    rows = list(map(json.loads, (folder / "screen.jsonl").read_text().splitlines()))
    if {r["id"] for r in rows} != {f"jlab-{key}" for key in notes}:
        raise ValueError("Incomplete JLAB screen")
    counts = Counter()
    with TemporaryDirectory(dir=dest.parent) as temp:
        root = Path(temp)
        (root / "train").mkdir()
        (root / "practice.json").write_text(
            json.dumps(prompts, ensure_ascii=False, indent=2)
        )
        with (
            (root / "train.jsonl").open("w") as manifest,
            (root / "audit.jsonl").open("w") as audit,
        ):
            for row in rows:
                key = row["id"]
                guess = guesses[key] if "error" not in row else None
                reason = rejection(row, guess, excluded)
                if reason is None:
                    wav = folder / (key + ".wav")
                    with wave.open(str(wav)) as stream:
                        samples = np.frombuffer(
                            stream.readframes(stream.getnframes()), "<i2"
                        ).astype(float)
                    if persistent_tone(samples):
                        reason = "sustained tone"
                counts[reason or "accepted"] += 1
                print(
                    json.dumps(
                        dict(**row, recognition=guess, rejection=reason),
                        ensure_ascii=False,
                    ),
                    file=audit,
                )
                if reason:
                    continue
                excluded.add(reading_key(row["reading"]))
                shutil.copyfile(wav, root / "train" / wav.name)
                record = dict(
                    id=key,
                    split="train",
                    audio="train/" + wav.name,
                    text=row["text"],
                    reading=row["reading"],
                    reading_source="MeCab IPADIC",
                    duration=len(samples) / RATE,
                    deck=DECK,
                    source=row["source"],
                )
                print(json.dumps(record, ensure_ascii=False), file=manifest)
        if not counts["accepted"]:
            raise ValueError("No usable dialogue")
        print(dict(counts))
        root.rename(dest)


def run(stage, root, folder, output):
    notes = {
        n["note_id"]: n for n in json.loads((root / "anki-sentences.json").read_text())
    }
    if stage == "export":
        if output.exists():
            raise FileExistsError(output)
        return export(folder, notes, output)
    if stage == "screen":
        folder.mkdir()
        tasks = ((note, raw, folder) for note, raw in clips(root, notes))
        func = screen
    else:
        rows = map(json.loads, (folder / "screen.jsonl").read_text().splitlines())
        tasks = ((folder, row) for row in rows if "error" not in row)
        func = recognize
    with (folder / (stage + ".jsonl")).open("x") as f, ProcessPoolExecutor(5) as pool:
        for i, item in enumerate(pool.map(func, tasks), 1):
            print(json.dumps(item, ensure_ascii=False), file=f, flush=True)
            if i % 100 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["screen", "recognize", "export"])
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=Path("../scraping"))
    parser.add_argument("--output", type=Path, default=Path("models/asr/jlab"))
    args = parser.parse_args()
    run(args.stage, args.root, args.folder, args.output)
