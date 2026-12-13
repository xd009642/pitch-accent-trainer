"""Build private, speaker-separated ZIPA feature caches for short-word experiments."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import wave
from zipfile import ZipFile

import numpy as np

from .acoustics import RATE, decode, trim
from .prepare_jsut import jsut_split
from .prepare_jvs import rows as jvs_rows, speaker_split
from .recording_conditions import _pink_noise, narrow_band, rms, room
from .reference import split_mora
from .zipa_features import encoder
from .zipa_mora import load, speech_frames


def check_split(row, split):
    # JSUT is one speaker. Only her training sentences may supply examples.
    expected = "train" if row["speaker"] == "JSUT" else speaker_split(row["speaker"])
    if row["split"] != split or expected != split:
        raise ValueError(f"Unexpected split for {row['id']}")


def pause_spans(mora):
    """Keep whole 2–6 mora runs, splitting the adjoining pauses at their midpoints."""
    first = 0
    left = 0
    for i, item in enumerate(mora):
        stop = i + 1
        right = None
        if stop < len(mora):
            following = mora[stop]["start"]
            # A nominal 100 ms pause can be just below 0.1 after timestamp subtraction.
            if round((following - item["end"]) * RATE) < RATE // 10:
                continue
            right = (item["end"] + following) / 2
        if 2 <= stop - first <= 6:
            reading = "".join(m["kana"] for m in mora[first:stop])
            if reading[0] not in "ーっ" and reading[-1] != "っ":
                yield first, reading, left, right, item["end"]
        first, left = stop, right


def pause_records(archive, jsut_manifest, seed):
    with jsut_manifest.open(encoding="utf-8") as stream:
        jsut = list(map(json.loads, stream))
    if {row["split"] for row in jsut} != {"train", "dev", "test"}:
        raise ValueError("Use the complete JSUT manifest to protect held-out scripts.")
    if any(jsut_split(r["reading"]) != r["split"] for r in jsut):
        raise ValueError("Inconsistent JSUT split.")
    excluded = {row["id"] for row in jsut if row["split"] != "train"}
    held = {row["reading"] for row in jsut if row["split"] != "train"}
    sources = []
    for wav, row in jvs_rows(archive, excluded, Counter()):
        if row["split"] != "train":
            if row["subset"] != "nonpara30":
                continue
            held.add(row["reading"])
        sources.append(dict(row, audio=wav))
    # The same script can occur in both corpora, even under different IDs.
    held_ids = {row["prompt_id"] for row in sources if row["split"] != "train"}
    held_ids.update(row["id"] for row in jsut if row["reading"] in held)
    sources.extend(row for row in jsut if row["split"] == "train")
    clips = []
    for row in sources:
        if row["split"] == "train" and (
            row["reading"] in held or row.get("prompt_id", row["id"]) in held_ids
        ):
            continue
        for first, reading, start, end, last in pause_spans(row["mora"]):
            clips.append(
                dict(
                    id=f"{row['id']}-{first}",
                    speaker=row["speaker"],
                    split=row["split"],
                    reading=reading,
                    source=row["id"],
                    subset=row.get("subset", "jsut"),
                    audio=row["audio"],
                    start=start,
                    end=end,
                    last=last,
                )
            )
    random.Random(seed).shuffle(clips)
    yield from clips


def pause_audio(row, archive):
    path = row["audio"]
    audio = decode(
        Path(path).read_bytes() if row["speaker"] == "JSUT" else archive.read(path)
    )
    if row["last"] > len(audio) / RATE + 0.01:
        return None
    end = round(row["end"] * RATE) if row["end"] is not None else None
    return audio[round(row["start"] * RATE) : end]


def variation(audio, key, mode, seed):
    """Vary recording margins independently of the word, then simulate a microphone."""
    digest = hashlib.sha256(f"{seed}:{key}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "little"))
    # short_words writes exactly 200 ms of silence at each edge. Removing
    # these known samples avoids chopping quiet consonants with a VAD.
    pad = RATE // 5
    if len(audio) <= 2 * pad or audio[:pad].any() or audio[-pad:].any():
        raise ValueError(f"Expected short_words silence margins for {key}")
    speech = audio[pad:-pad]
    left, right = np.rint(rng.uniform(0.04, 1.15, size=2) * RATE).astype(int)
    if mode == "margins":
        return np.pad(speech, (left, right))
    speed = rng.uniform(0.82, 1.14)
    speech = np.interp(np.arange(0, len(speech), speed), np.arange(len(speech)), speech)
    x = np.pad(speech, (left, right))
    if rng.random() < 0.65:
        x = room(x, rng)
    # Set SNR on a speech window, not on the entire padded recording.
    pink = _pink_noise(len(x), rng, rng.uniform(14, 38), rms(speech))
    x = narrow_band(x + pink, rng.uniform(35, 180), rng.uniform(3300, 7600))
    return x.astype(np.float32)


def crop_audio(path):
    with wave.open(str(path)) as wav:
        if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, RATE):
            raise ValueError(f"Expected a mono 16 kHz PCM16 word crop in {path}")
        return (
            np.frombuffer(wav.readframes(wav.getnframes()), "<i2").astype("f") / 32768
        )


def cache(records, read_audio, base, output, split, mode, seed):
    session = encoder(base / "encoder.onnx")
    projection, tokens, _, _ = load(base / "robust")
    xs, rows = [], []
    counts = Counter()
    readings = Counter()
    for row in records:
        check_split(row, split)
        # A small number of parallel scripts otherwise dominate the short phrases.
        if mode == "pause" and split == "train" and readings[row["reading"]] >= 5:
            counts["cap"] += 1
            continue
        if set(split_mora(row["reading"])).difference(tokens):
            counts["vocabulary"] += 1
            continue
        audio = read_audio(row)
        if audio is None:
            counts["alignment"] += 1
            continue
        if mode in ("margins", "channel"):
            audio = variation(audio, row["id"], mode, seed)
        try:
            speech, _ = trim(audio)
        except ValueError:
            counts["vad"] += 1
            continue
        xs.append(speech_frames(session, audio, speech) @ projection)
        rows.append(row)
        readings[row["reading"]] += 1
    if not rows:
        raise ValueError(f"No usable {split} examples: {dict(counts)}")
    with output.open("xb") as stream:
        np.savez(
            stream,
            features=np.vstack(xs),
            lengths=list(map(len, xs)),
            rows=json.dumps(rows),
        )
    print(output, len(rows), dict(counts), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="short_words directory or JVS ZIP in pause mode"
    )
    parser.add_argument(
        "--jsut-manifest", type=Path, help="complete prepare_jsut JSONL for pause mode"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=Path("models/context"))
    parser.add_argument("--split", choices=["train", "dev", "test"], required=True)
    parser.add_argument(
        "--mode", choices=["fixed", "margins", "channel", "pause"], required=True
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new cache file.")
    if args.mode == "pause":
        if not args.jsut_manifest:
            parser.error("Pause extraction requires --jsut-manifest.")
        with ZipFile(args.source) as archive:
            records = pause_records(archive, args.jsut_manifest, args.seed)
            cache(
                (r for r in records if r["split"] == args.split),
                lambda row: pause_audio(row, archive),
                args.base,
                args.output,
                args.split,
                args.mode,
                args.seed,
            )
    else:
        with (args.source / f"{args.split}.jsonl").open(encoding="utf-8") as manifest:
            cache(
                map(json.loads, manifest),
                lambda row: crop_audio(args.source / row["audio"]),
                args.base,
                args.output,
                args.split,
                args.mode,
                args.seed,
            )


if __name__ == "__main__":
    main()
