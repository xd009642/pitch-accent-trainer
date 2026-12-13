"""Controlled resynthesis of the same speech under different recording conditions."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile
from zlib import crc32

import numpy as np

from .acoustics import RATE, decode, pitch_track, mora_pitches
from .prepare_jvs import rows
from .pronunciation_data import extract
from .pronunciation_edits import edges, shift_pitch, shorten, transplant
from .pronunciation_model import FEATURES
from .pronunciation_study import feature_matrix, locations, rows_at, scores
from .pronunciation_transfer import example

ROOT = Path("models/pronunciation")
CONDITIONS = (
    "clean",
    "quiet",
    "band",
    "opus",
    "clip",
    "noise20",
    "noise10",
    "room",
    "combined",
)


def rms(audio):
    return np.sqrt(np.mean(np.square(audio)))


def level(audio):
    """90th percentile of 25 ms RMS, so adding quiet margins has limited impact."""
    frames = audio[: len(audio) // 400 * 400].reshape(-1, 400)
    return np.sqrt(np.quantile(np.mean(frames**2, axis=1), 0.9))


def _pink_noise(length, rng, snr, reference_level):
    freq = np.fft.rfftfreq(length, 1 / RATE)
    spectrum = np.fft.rfft(rng.standard_normal(length))
    spectrum[0] = 0
    pink = np.fft.irfft(spectrum / np.sqrt(np.maximum(freq, 60)), n=length)
    return pink * (reference_level * 10 ** (-snr / 20) / rms(pink))


def noise(audio, rng, snr):
    return audio + _pink_noise(len(audio), rng, snr, level(audio))


def room(audio, rng):
    # Dry path at t=0. A few discrete reflections precede a diffuse tail.
    t = np.arange(RATE // 2) / RATE
    ir = rng.standard_normal(len(t)) * 10 ** (-3 * t / 0.45)
    ir[t < 0.02] = 0
    ir *= 0.45 / np.linalg.norm(ir)
    ir[[128, 215, 298]] = [0.4, -0.32, 0.25]
    ir[0] = 1
    n = 1 << (len(audio) + len(ir) - 2).bit_length()
    return np.fft.irfft(np.fft.rfft(audio, n) * np.fft.rfft(ir, n), n)[: len(audio)]


def narrow_band(audio, low=250, high=3400):
    # Symmetric magnitude response with no change in the recording time base.
    padded = np.pad(audio, RATE // 8)
    freq = np.fft.rfftfreq(len(padded), 1 / RATE)
    response = np.ones_like(freq)
    if low:
        response *= 1 - np.exp(-((freq / low) ** 4))
    if high:
        response /= np.sqrt(1 + (freq / high) ** 12)
    return np.fft.irfft(np.fft.rfft(padded) * response, n=len(padded))[
        RATE // 8 : -RATE // 8
    ]


def opus(audio):
    encoded = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-b:a",
            "32k",
            "-f",
            "ogg",
            "pipe:1",
        ],
        input=audio.astype("<f4").tobytes(),
        check=True,
        capture_output=True,
    )
    return decode(encoded.stdout)


def condition(audio, name, seed):
    rng = np.random.default_rng(seed)
    if name == "clean":
        return audio
    if name == "quiet":
        return (np.round(audio * 32768 * 10 ** (-18 / 20)) / 32768).astype("f")
    if name == "band":
        result = narrow_band(audio)
    elif name == "highpass":
        result = narrow_band(audio, high=None)
    elif name == "lowpass":
        result = narrow_band(audio, low=None)
    elif name == "widebass":
        result = narrow_band(audio, low=80)
    elif name == "opus":
        return opus(audio)
    elif name == "clip":
        limit = 2 * level(audio)
        return np.clip(audio, -limit, limit).astype("f")
    elif name in ("noise20", "noise10"):
        result = noise(audio, rng, int(name[-2:]))
    elif name == "room":
        result = room(audio, rng)
    elif name == "combined":
        result = noise(narrow_band(room(audio, rng)), rng, 15)
    else:
        raise ValueError(name)
    # Keep digital overload confined to the clipping condition.
    return (result / max(1.0, np.max(np.abs(result)))).astype("f")


@lru_cache(maxsize=1)
def models():
    return dict(np.load(ROOT / "native.npz")), dict(np.load(ROOT / "probes.npz"))


def fill_pitch(audio, row, data):
    """Revisit only missing mora on the original timeline. Never change a measured value."""
    processed = suppress_noise(audio)
    if processed is audio or data["warning"]:
        return data["hz"]
    times, f0 = pitch_track(processed)
    kana = [m["kana"] for m in row["mora"]]
    fallback = np.array(mora_pitches(times, f0, data["spans"], kana), dtype=float)
    # Avoid estimates very far from this take's measured register.
    plausible = np.abs(12 * np.log2(fallback / data["median"])) <= 7
    return np.where(np.isnan(data["hz"]) & plausible, fallback, data["hz"])


def measure(row, audio, recover=False):
    reference, probes = models()
    try:
        data = extract(row, audio)
    except ValueError as exc:
        return dict(error=str(exc))
    if recover:
        data["hz"] = fill_pitch(audio, row, data)
    raw = feature_matrix(row, data, reference)
    tested = {}
    for kind in FEATURES:
        ix = locations(row, kind)
        values = scores(raw, kind, probes[kind])[ix, 2]
        tested[kind] = [round(x, 6) if np.isfinite(x) else None for x in values]
    return dict(
        warning=data["warning"],
        probe=tested,
        hz=[round(x, 2) if np.isfinite(x) else None for x in data["hz"]],
        gop=data["gop"].round(5).tolist(),
        spans=data["spans"].round(4).tolist(),
    )


def profile(audio):
    frames = audio[: len(audio) // 400 * 400].reshape(-1, 400)
    db = 10 * np.log10(1e-12 + np.mean(frames**2, axis=1))
    low, high = np.percentile(db, [10, 90])
    return dict(
        contrast=high - low,
        loud=high,
        clipped=float(np.mean(np.abs(audio) >= 0.999)),
        peak=float(20 * np.log10(max(1e-9, np.max(np.abs(audio))))),
    )


def suppress_noise(audio):
    """Estimate stationary noise from low-energy windows and limit attenuation."""
    # A wide level range already provides a quiet floor. Preserve clean takes
    # exactly, especially short closures and naturally devoiced vowels.
    if profile(audio)["contrast"] >= 32:
        return audio
    width, hop = 512, 128
    window = np.hanning(width)
    padded = np.pad(audio, width, mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, width)[::hop]
    spectra = np.fft.rfft(frames * window)
    power = np.abs(spectra) ** 2
    energy = power.sum(axis=1)
    floor = power[energy <= np.quantile(energy, 0.15)].mean(axis=0)
    # Smooth over neighboring frames to avoid isolated tonal noise.
    adjacent = np.pad(power, ((1, 1), (0, 0)), mode="edge")
    prev, following = adjacent[:-2], adjacent[2:]
    smoothed = (prev + 2 * power + following) / 4
    gain = np.clip(1 - 1.5 * floor / np.maximum(smoothed, 1e-12), 0.12, 1)
    cleaned = np.fft.irfft(spectra * gain, n=width) * window
    result = np.zeros(len(padded))
    weights = np.zeros(len(padded))
    for i, frame in enumerate(cleaned):
        region = slice(i * hop, i * hop + width)
        result[region] += frame
        weights[region] += window**2
    return (result[width:-width] / weights[width:-width]).astype("f")


BAND_TESTS = ("highpass", "lowpass", "widebass")


def run_one(item, conditions=CONDITIONS):
    row, raw = item
    audio = decode(raw)
    out = dict(id=row["id"], speaker=row["speaker"], split=row["split"])
    out["conditions"] = {
        name: measure(row, condition(audio, name, crc32(row["id"].encode())))
        for name in conditions
    }
    return out


def bandwidth(item):
    return run_one(item, BAND_TESTS)


def jvs_sources():
    selected = {r["id"] for r in rows_at(Path("models/context/pair/jvs.jsonl"))}
    with ZipFile(Path.home() / "data/audio/jvs_ver1.zip") as archive:
        for path, row in rows(archive, set(), Counter()):
            if row["id"] in selected and row["subset"] == "nonpara30":
                yield row, archive.read(path)


def sources():
    yield from jvs_sources()
    for record in rows_at(Path("recordings/learner-v1/manifest.jsonl")):
        row = example(record, "learner")
        yield row, row["audio"].read_bytes()


@lru_cache(maxsize=1)
def background():
    """Loop the quiet tail after speech in the local reference, relative to speech level."""
    audio = decode(Path("japanese.wav").read_bytes())
    tail = audio[round(4.34 * RATE) : round(5.24 * RATE)].copy()
    tail -= np.mean(tail)
    n = RATE // 50
    w = np.linspace(0, 1, n)
    tail[:n] = w * tail[:n] + (1 - w) * tail[-n:]
    return tail[:-n] / level(audio)


def evaluate_ambient(item):
    row, raw = item
    audio = decode(raw)
    segment = background()
    start = crc32(row["id"].encode()) % len(segment)
    mix = audio + level(audio) * np.take(
        segment, start + np.arange(len(audio)), mode="wrap"
    )
    return dict(id=row["id"], ambient=measure(row, mix))


def evaluate_filter(item):
    row, raw = item
    audio = decode(raw)
    seed = crc32(row["id"].encode())
    out = dict(id=row["id"], split=row["split"], profile=profile(audio), conditions={})
    for name in (
        ("clean",)
        if row["split"] == "near"
        else ("clean", "noise20", "noise10", "combined")
    ):
        x = condition(audio, name, seed)
        y = suppress_noise(x)
        if y is not x:
            out["conditions"][name] = measure(row, y)
    return out


def recovery(item):
    row, raw = item
    audio = decode(raw)
    out = dict(id=row["id"], split=row["split"], conditions={})
    for name in ("clean", "noise20", "noise10", "combined"):
        x = condition(audio, name, crc32(row["id"].encode()))
        if profile(x)["contrast"] < 32:
            out["conditions"][name] = measure(row, x, True)
    return out


def audit_sources():
    yield from sources()
    vocab = set(models()[0]["tokens"])
    for record in rows_at(Path("models/asr/cv25/nearby-test.jsonl")):
        row = example(record, "near")
        if row and all(m["kana"] in vocab for m in row["mora"]):
            yield row, row["audio"].read_bytes()


def edit_inputs():
    # Use the frozen test interventions from the earlier study, including
    # its specific same-speaker donors. Keep recordings in memory only.
    native = {r["id"]: (r, a) for r, a in jvs_sources()}
    for trial in rows_at(ROOT / "paired.jsonl"):
        if trial["split"] != "test":
            continue
        donors = []
        if trial["kind"] == "consonant":
            for source, j in trial["edit"]:
                donor, raw = native[source]
                donors.append((raw, donor["mora"][j]))
        yield trial, *native[trial["id"]], donors


def edit_pair(item, recover=False):
    trial, row, raw, donors = item
    audio = decode(raw)
    index = trial["index"]
    kind = trial["kind"]
    unit = row["mora"][index]
    position = locations(row, kind).index(index)
    out = dict(
        id=row["id"],
        kind=kind,
        index=index,
        clean=[v[2] for v in trial["scores"]],
        noisy=[],
        filtered=[],
    )
    if recover:
        out["recovered"] = []
    for level in (0, 1):
        if kind == "consonant":
            source, m = donors[level]
            a, b = edges(m)
            changed = transplant(audio, unit, decode(source)[a:b])
        elif kind == "pitch":
            changed = shift_pitch(audio, unit, trial["edit"] * (0.5, 5)[level])
        else:
            changed = shorten(audio, unit, (0.10, 0.70)[level])
        noisy = condition(changed, "noise10", crc32(row["id"].encode()))
        variants = (
            (("recovered", noisy),)
            if recover
            else (("noisy", noisy), ("filtered", suppress_noise(noisy)))
        )
        for name, x in variants:
            evidence = measure(row, x, recover)
            out[name].append(
                None
                if evidence.get("warning", True)
                else evidence["probe"][kind][position]
            )
    return out


def recovery_inputs():
    yield from sources()
    for item in edit_inputs():
        if item[0]["kind"] == "pitch":
            yield item


def recovery_case(item):
    if len(item) == 2:
        return recovery(item)
    return edit_pair(item, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument(
        "--stage",
        choices=["bandwidth", "ambient", "matched", "filtered", "edits", "recovery"],
        default="matched",
    )
    args = parser.parse_args()
    run, inputs = {
        "recovery": (recovery_case, recovery_inputs),
        "filtered": (evaluate_filter, audit_sources),
        "matched": (run_one, sources),
        "ambient": (evaluate_ambient, jvs_sources),
        "bandwidth": (bandwidth, sources),
        "edits": (edit_pair, edit_inputs),
    }[args.stage]
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("x") as f:
        for i, item in enumerate(pool.map(run, inputs()), 1):
            print(json.dumps(item, allow_nan=False), file=f, flush=True)
            if i % 25 == 0:
                print(i, flush=True)
