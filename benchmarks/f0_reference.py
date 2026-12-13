"""Compare microphone F0 to the paired PTDB-TUG laryngograph tracks."""

import argparse
from collections import defaultdict
import io
import json
from pathlib import Path
import random
import time
import wave
import zipfile

import numpy as np

from pitch_accent.acoustics import _yin, pitch_track


def legacy_pitch(audio):
    """The independent-frame baseline used in the original reference experiment."""
    return _yin(audio, 65, 450, 0.25)


def clips(path, development, limit):
    # Symmetric low-pass before 48 to 16 kHz decimation. Keep sample zero
    # aligned and avoid launching a separate decoder for each utterance.
    kernel = np.sinc(np.arange(-48, 49) * 0.3) * np.hanning(97)
    kernel /= kernel.sum()
    with zipfile.ZipFile(path) as archive:
        files = defaultdict(list)
        for name in sorted(archive.namelist()):
            if name.endswith(".f0"):
                speaker = name.split("/")[-2]
                if (int(speaker[1:]) <= 4) == development:
                    files[speaker].append(name)
        for speaker, group in files.items():
            random.Random(speaker).shuffle(group)
            for name in group[:limit]:
                ref = np.loadtxt(io.BytesIO(archive.read(name)))[:, 0]
                mic = (
                    name.replace("/REF/", "/MIC/")
                    .replace("/ref_", "/mic_")
                    .replace(".f0", ".wav")
                )
                with wave.open(io.BytesIO(archive.read(mic))) as stream:
                    assert (
                        stream.getframerate(),
                        stream.getnchannels(),
                        stream.getsampwidth(),
                    ) == (48000, 1, 2)
                    raw = (
                        np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
                        / 32768
                    )
                x = np.convolve(raw, kernel, mode="same")[::3].astype("f")
                yield speaker, x, ref


def counts(ref, estimate):
    voiced = ref > 0
    given = estimate > 0
    both = voiced & given
    cents = np.abs(1200 * np.log2(estimate[both] / ref[both]))
    return np.array(
        [
            len(ref),
            voiced.sum(),
            both.sum(),
            (given & ~voiced).sum(),
            (cents > 100).sum(),
            (cents > 300).sum(),
            (np.abs(cents - 1200) < 100).sum(),
            (np.abs(cents - 1902) < 100).sum(),
        ]
    )


def report(rows):
    frames, voiced, both, false, wrong, gross, octave, third = np.sum(
        rows, axis=0
    ).tolist()
    return dict(
        frames=frames,
        voiced=voiced,
        both=both,
        false_voiced=false,
        over_100_cents=wrong,
        over_300_cents=gross,
        octaves=octave,
        third_harmonics=third,
        miss_pct=round(100 * (voiced - both) / voiced, 3),
        false_voice_pct=round(100 * false / (frames - voiced), 3),
        gross_pct=round(100 * gross / both, 3) if both else None,
        error_pct=round(100 * (wrong + voiced - both + false) / frames, 3),
    )


def benchmark(samples, trackers, offsets):
    metrics = defaultdict(list)
    speakers = defaultdict(lambda: defaultdict(list))
    costs = defaultdict(float)
    clips = 0
    for speaker, audio, ref in samples:
        clips += 1
        for name, tracker in trackers.items():
            start = time.perf_counter()
            _, pitch = tracker(audio)
            costs[name] += time.perf_counter() - start
            for shift in offsets:
                score = counts(ref, pitch[shift : shift + len(ref)])
                label = f"{name}@{shift}"
                metrics[label].append(score)
                speakers[speaker][label].append(score)
    if not clips:
        raise ValueError("No paired tracks found")
    return dict(
        clips=clips,
        seconds=costs,
        overall={k: report(v) for k, v in metrics.items()},
        speakers={s: {k: report(v) for k, v in a.items()} for s, a in speakers.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--development", action="store_true")
    parser.add_argument("--limit", type=int, help="Recordings per speaker")
    parser.add_argument(
        "--external",
        nargs="+",
        choices=["praat", "world", "crepe", "edges"],
        help="Also score the selected optional trackers (CREPE uses the tiny model)",
    )
    args = parser.parse_args()
    samples = clips(args.archive, args.development, args.limit)
    trackers = dict(legacy=legacy_pitch, sequence=pitch_track)
    if args.external:
        from benchmarks import f0_external

        # torchcrepe dithers the frequency bins using SciPy's NumPy RNG.
        np.random.seed(135)
        trackers.update({name: getattr(f0_external, name) for name in args.external})
    offsets = range(6) if args.development else (1, 2, 3, 4)
    print(
        json.dumps(
            benchmark(samples, trackers, offsets),
            indent=2,
        )
    )
