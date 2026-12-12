"""Compare natural and pitch-balanced FLEURS adaptation with JVS replay."""

import argparse
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F

from .acoustics import pitch_track, trim
from .adapt_mora import restore
from .local_model import features
from .train_kokoro import (
    augment,
    batches,
    dataset,
    export,
    fleurs_examples,
    validate,
)


def load_fleurs(root, split):
    """Measure pitch from training audio only. Keep the entire training utterance."""
    data = []
    for key, audio, target in fleurs_examples(root / f"{split}.jsonl", split):
        if split == "train":
            _, f0 = pitch_track(audio)
            voiced = f0[f0 > 0]
            if not len(voiced):
                raise ValueError(f"No measurable pitch on {key}.")
            hz = float(np.median(voiced))
        else:
            audio, _ = trim(audio)
            hz = None
        data.append((hz, (torch.from_numpy(features(audio)), target)))
    return data


def sample_bands(low, high, rng):
    """Match the original epoch size, cycling each band before repeating clips."""
    if not low or not high:
        raise ValueError("Pitch balancing needs recordings on both sides of 150 Hz.")
    size = len(low) + len(high)
    result = []
    for group, count in ((low, size // 2), (high, size - size // 2)):
        while count:
            take = min(count, len(group))
            result.extend(rng.sample(group, take))
            count -= take
    return result


def train_epoch(net, optimizer, samples, *, feature_augment=True):
    # restore() keeps folded normalization fixed, including during updates.
    for x, lengths, y, counts in batches(samples, 16, True):
        if feature_augment:
            x, lengths = augment(x, lengths)
        optimizer.zero_grad(set_to_none=True)
        scores = net(x).permute(2, 0, 1).log_softmax(2)
        loss = F.ctc_loss(scores, y, lengths, counts)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()


def compare(base, fleurs, jvs, output, epochs):
    output.mkdir(parents=True)
    data = load_fleurs(fleurs, "train")
    low = [pair for hz, pair in data if hz < 150]
    high = [pair for hz, pair in data if hz >= 150]
    replay = dataset(jvs / "train.jsonl", "train", jvs=True, subset="nonpara30")
    dev = sorted(
        (pair for _, pair in load_fleurs(fleurs, "dev")), key=lambda p: len(p[0])
    )
    native = dataset(jvs / "dev.jsonl", "dev", jvs=True, subset="nonpara30")
    print(
        f"FLEURS <150 Hz {len(low)}, >=150 Hz {len(high)}, JVS pool {len(replay)}",
        flush=True,
    )
    for name in ("balanced", "natural"):
        torch.manual_seed(42)
        random.seed(42)
        sampler = random.Random(42)
        replay_rng = random.Random(42)
        net, language = restore(base)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.00015)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, epochs, eta_min=0.00003
        )
        best = float("inf")
        for epoch in range(epochs + 1):
            if epoch:
                samples = (
                    sample_bands(low, high, sampler)
                    if name == "balanced"
                    else low + high
                )
                samples.extend(replay_rng.sample(replay, min(len(data), len(replay))))
                samples.sort(key=lambda pair: len(pair[0]))
                train_epoch(net, optimizer, samples)
                scheduler.step()
            newer, original = validate(net, dev), validate(net, native)
            print(
                f"{name} epoch {epoch} dev FLEURS {newer:.5f} JVS {original:.5f}",
                flush=True,
            )
            if newer + original < best:
                export(net, output / f"{name}.npz", language)
                best = newer + original


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("fleurs", type=Path)
    parser.add_argument("jvs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Use positive epoch and thread counts.")
    torch.set_num_threads(args.threads)
    compare(args.base, args.fleurs, args.jvs, args.output, args.epochs)


if __name__ == "__main__":
    main()
