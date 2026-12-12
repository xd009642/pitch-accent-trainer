"""Compare SoX waveform perturbations against feature augmentation for mora CTC."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import random
import subprocess

import numpy as np
import torch

from .acoustics import RATE
from .adapt_mora import restore
from .local_model import features
from .prepare_jvs import speaker_split
from .reference import split_mora
from .train_fleurs import load_fleurs, train_epoch
from .train_kokoro import (
    TOKENS,
    dataset,
    export,
    fleurs_examples,
    read_mono,
    sound_library,
    validate,
)


def perturb(audio, rate, effect, factor):
    """Change speech before feature extraction, retaining its original sampling rate."""
    if effect == "speed":
        args = ["speed", str(factor)]
    elif effect == "tempo":
        args = ["tempo", "-s", str(factor)]
    elif effect == "pitch":
        args = ["pitch", str(1200 * np.log2(factor))]
    else:
        raise ValueError(f"Unknown effect {effect}")
    # Leave headroom for interpolation peaks when SoX converts to fixed point.
    result = subprocess.run(
        [
            "sox",
            "-D",
            "-t",
            "f32",
            "-c",
            "1",
            "-r",
            str(rate),
            "-",
            "-t",
            "f32",
            "-r",
            str(rate),
            "-",
            *args,
        ],
        input=(audio * 0.5).tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    return np.frombuffer(result.stdout, dtype=np.float32) * 2


@dataclass
class Clip:
    audio: np.ndarray
    rate: int
    target: torch.Tensor
    original: torch.Tensor


def training_audio(fleurs, jvs):
    for _, audio, target in fleurs_examples(fleurs / "train.jsonl", "train"):
        yield audio, RATE, target
    lib = sound_library()
    with (jvs / "train.jsonl").open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            if row["split"] != "train" or speaker_split(row["speaker"]) != "train":
                raise ValueError(f"{row['id']} outside the JVS training speakers.")
            if row["subset"] == "nonpara30":
                target = torch.tensor(
                    [TOKENS.index(k) for k in split_mora(row["reading"])]
                )
                yield read_mono(lib, jvs / row["audio"], 24000), 24000, target


def schedule(mode, seed, size):
    """Cycle each clip through three views, balancing directions across the corpus."""
    rng = random.Random(seed)
    for _ in range(size):
        if mode == "speed":
            views = [None, ("speed", 0.9), ("speed", 1.1)]
        elif mode == "separate":
            views = [
                None,
                ("tempo", rng.choice((0.9, 1.1))),
                ("pitch", rng.choice((0.9, 1.1))),
            ]
        else:
            views = [None] * 3
        rng.shuffle(views)
        yield views


def epoch_samples(clips, plan, epoch):
    for clip, views in zip(clips, plan, strict=True):
        view = views[epoch]
        mel = clip.original
        if view:
            audio = perturb(clip.audio, clip.rate, *view)
            mel = torch.from_numpy(features(audio, clip.rate))
        yield mel, clip.target


def compare(base, fleurs, jvs, output, seed):
    output.mkdir(parents=True)
    clips = [
        Clip(a, rate, y, torch.from_numpy(features(a, rate)))
        for a, rate, y in training_audio(fleurs, jvs)
    ]
    # Sort before assigning perturbations so all arms see the same batches.
    clips.sort(key=lambda c: len(c.original))
    dev = sorted(
        (pair for _, pair in load_fleurs(fleurs, "dev")), key=lambda p: len(p[0])
    )
    native = dataset(jvs / "dev.jsonl", "dev", jvs=True, subset="nonpara30")
    print(
        f"{len(clips)} training clips, {len(dev)} FLEURS and {len(native)} JVS dev",
        flush=True,
    )
    for mode in ("original", "features", "speed", "separate"):
        torch.manual_seed(seed)
        net, language = restore(base)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.00015)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 3, eta_min=0.00003
        )
        plan = list(schedule(mode, seed, len(clips)))
        if mode == "original":
            print(
                f"base dev FLEURS {validate(net, dev):.5f} JVS {validate(net, native):.5f}",
                flush=True,
            )
        for epoch in range(3):
            random.seed(seed + epoch)
            samples = list(epoch_samples(clips, plan, epoch))
            train_epoch(net, optimizer, samples, feature_augment=mode == "features")
            scheduler.step()
            print(
                f"{mode} pass {epoch + 1} dev FLEURS {validate(net, dev):.5f} JVS {validate(net, native):.5f}",
                flush=True,
            )
        export(net, output / f"{mode}.npz", language)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("fleurs", type=Path)
    parser.add_argument("jvs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    compare(args.base, args.fleurs, args.jvs, args.output, args.seed)


if __name__ == "__main__":
    main()
