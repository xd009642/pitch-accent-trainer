"""Extract prompt-conditioned ZIPA evidence for local pronunciation experiments."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .acoustics import RATE, decode, pitch_track, trim
from .analysis import aligned_pitches
from .coaching import support
from .local_model import STRIDE, mora_spans
from .prepare_jvs import rows
from .words import accent_pattern
from .zipa_mora import (
    PADDING,
    TIMING_CORRECTION,
    acoustics,
    load,
    practice_model,
    speech_frames,
)

CONTEXT = Path("models/context")
ORIGIN = TIMING_CORRECTION - PADDING / RATE


def native_rows(archive, manifest):
    with manifest.open() as f:
        jsut = list(map(json.loads, f))
    held = {r["id"] for r in jsut if r["split"] != "train"}
    readings = {r["reading"] for r in jsut if r["split"] != "train"}
    with (CONTEXT / "pair/jvs.jsonl").open() as f:
        strict = {r["id"] for r in map(json.loads, f)}
    items = list(rows(archive, held, Counter()))
    readings.update(
        r["reading"]
        for _, r in items
        if r["split"] != "train" and r["subset"] == "nonpara30"
    )
    parallels = Counter()
    for path, r in items:
        if r["split"] == "train":
            if r["reading"] in readings:
                continue
            if r["subset"] == "parallel100":
                parallels[r["speaker"]] += 1
                if parallels[r["speaker"]] > 8:
                    continue
        elif r["subset"] != "nonpara30" or (
            r["split"] == "test" and r["id"] not in strict
        ):
            continue
        yield r, archive.read(path)
    for r in jsut:
        if r["split"] == "test":
            r["split"] = "jsut"
            yield r, Path(r["audio"]).read_bytes()


def phrase_levels(row):
    return "".join(
        accent_pattern(p["mora_count"], p["hts_accent"]) for p in row["phrases"]
    )


def extract(row, audio):
    session, primary, _, _ = practice_model(CONTEXT)
    speech, _ = trim(audio)
    frames = speech_frames(session, audio, speech)
    logits, tokens, language = acoustics(frames, primary)
    mora, spans, _, warning = mora_spans(
        logits,
        tokens,
        language,
        row["reading"],
        len(audio) / RATE,
        heard="",
        frame_origin=ORIGIN,
    )
    assert mora == [m["kana"] for m in row["mora"]]
    times, f0 = pitch_track(audio)
    boundaries = {p["mora_offset"] for p in row["phrases"]}
    pitches = aligned_pitches(times, f0, spans, mora, {}, boundaries)
    evidence = support(mora, tokens, logits)
    # Pool the frozen projection around each emission, retaining within-mora
    # detail without needing corpus boundaries at inference.
    matrix = load(primary)[0]
    projected = frames @ matrix
    indices = np.rint(
        (spans[:, 0, None] + np.diff(spans) * [0.25, 0.5, 0.75] - ORIGIN) / STRIDE
    ).astype(int)
    vector = projected[indices.clip(0, len(frames) - 1)].mean(1)
    return dict(
        spans=spans,
        hz=np.asarray(pitches, dtype=float),
        gop=np.array([p for p, _ in evidence]),
        vector=vector,
        warning=bool(warning),
        median=np.median(f0[f0 > 0]),
    )


def prepare(manifest, work, workers):
    work.mkdir(parents=True, exist_ok=True)
    _, primary, _, _ = practice_model(CONTEXT)
    tokens = set(load(primary)[1])

    def one(item):
        row, raw = item
        if any(m["kana"] not in tokens for m in row["mora"]):
            print("Outside vocabulary", row["id"])
            return
        path = work / (row["id"] + ".npz")
        if not path.exists():
            audio = decode(raw)
            if row["mora"][-1]["end"] > len(audio) / RATE + 0.01:
                return
            np.savez(path, audio=audio, **extract(row, audio))
        return row

    counts = Counter()
    with (
        ZipFile(Path.home() / "data/audio/jvs_ver1.zip") as z,
        ThreadPoolExecutor(workers) as pool,
        (work / "rows.jsonl").open("w") as f,
    ):
        for r in pool.map(one, native_rows(z, manifest)):
            if r:
                print(json.dumps(r, ensure_ascii=False), file=f)
                counts[r["split"]] += 1
                if counts.total() % 200 == 0:
                    print(counts, flush=True)
    print(counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    prepare(args.manifest, args.work, args.workers)
