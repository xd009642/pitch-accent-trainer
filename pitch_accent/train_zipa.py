"""Train a Japanese mora CTC head on frozen ZIPA representations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .acoustics import RATE, decode, trim
from .autoresearch import QUOTAS, SEED, save
from .prepare_jsut import jsut_split
from .prepare_jvs import speaker_split
from .reference import tokenize_mora
from .train_kokoro import TOKENS, Block, batches, export, language_model, validate
from .zipa_features import embeddings, encoder, expose_encoder

BANDS = 96


def examples(root, corpus, split):
    if split not in ("train", "dev"):
        raise ValueError("Only training and development data enter head selection.")
    manifest = root / corpus / f"{split}.jsonl"
    with manifest.open(encoding="utf-8") as source:
        for i, row in enumerate(map(json.loads, source)):
            if corpus == "kokoro" and split == "train" and i >= 12000:
                break
            if row["split"] != split:
                raise ValueError(f"{row['id']} is outside the {split} split.")
            if corpus == "jvs":
                if speaker_split(row["speaker"]) != split:
                    raise ValueError(f"Unexpected JVS speaker {row['speaker']}.")
                if split == "dev" and row["subset"] != "nonpara30":
                    continue
            if corpus == "jsut" and jsut_split(row["reading"]) != split:
                raise ValueError(f"Unexpected JSUT reading {row['id']}.")
            if set(tokenize_mora(row["reading"])).difference(TOKENS):
                continue
            yield row


def perturb(x, key):
    """Add one repeatable speed, room and channel variation per training clip."""
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:16], 16)
    rng = np.random.default_rng(seed)
    speed = rng.uniform(0.88, 1.12)
    x = np.interp(np.arange(0, len(x), speed), np.arange(len(x)), x)
    rms = np.sqrt(np.mean(x**2))
    n = round(rng.uniform(0.14, 0.46) * RATE)
    # A direct path and an exponentially decaying reverberation tail.
    h = rng.normal(size=n) * np.exp(-6.91 * np.arange(n) / n)
    h[: rng.integers(40, 200)] = 0
    h *= rng.uniform(0.18, 0.75) / np.linalg.norm(h)
    h[0] = 1.0
    size = 1 << (len(x) + n - 1).bit_length()
    freq = np.fft.rfftfreq(size, 1 / RATE)
    noise = rng.normal(size=len(x))
    signal = np.fft.rfft(x, n=size) * np.fft.rfft(h, n=size)
    noise_spec = np.fft.rfft(noise, n=size) / (
        1 + freq / rng.uniform(80, 900)
    ) ** rng.uniform(0.3, 1.4)
    noise_rms = np.std(np.fft.irfft(noise_spec)[: len(x)])
    signal += noise_spec * (rms / noise_rms) * 10 ** (-rng.uniform(12, 32) / 20)
    signal *= np.minimum(1.0, np.maximum(0.0, (rng.uniform(3800, 8800) - freq) / 500))
    y = np.fft.irfft(signal)[: len(x)]
    y *= 0.065 / np.sqrt(np.mean(y**2))
    return np.pad(y.astype("f"), 1920)


def extract(root, model, cache, workers, *, augment=False):
    cache.mkdir(parents=True, exist_ok=False)
    session = encoder(model)

    def process(task):
        corpus, row = task
        audio = decode((root / corpus / row["audio"]).read_bytes())
        if augment:
            if corpus == "jvs" and row["subset"] != "nonpara30":
                return
            audio = perturb(audio, row["id"])
        elif corpus == "fleurs" and row["split"] == "dev":
            audio, _ = trim(audio)
        x = embeddings(session, audio)
        np.save(cache / corpus / (row["id"] + ".npy"), x.astype(np.float16))

    with ThreadPoolExecutor(workers) as pool:
        for corpus in ("fleurs", "jvs") if augment else QUOTAS:
            (cache / corpus).mkdir()
            for split in ("train",) if augment else ("train", "dev"):
                tasks = ((corpus, row) for row in examples(root, corpus, split))
                for _ in pool.map(process, tasks):
                    pass
                print("Extracted", corpus, split, flush=True)


def projection(root, cache, *, robust):
    # Learn the basis on a fixed training subset, independent of the dev
    # speakers and of the size of the subsequent head training run.
    rng = random.Random(43 if robust else SEED)
    frames = []
    sources = ("fleurs", "jvs", "jsut", "kokoro") if robust else ("fleurs", "jsut")
    for name in sources:
        rows = list(examples(root, name, "train"))
        if name == "jvs":
            rows = [r for r in rows if r["subset"] == "nonpara30"]
        if name == "fleurs" and not robust:
            rows = rows[:512]
        for row in rng.sample(rows, 120 if robust else 150):
            x = np.load(cache / name / (row["id"] + ".npy"))
            frames.append(x[::2].astype(np.float32))
    values, vectors = np.linalg.eigh(np.cov(np.concatenate(frames).T))
    # Partial whitening retains some of the encoder's relative feature scales.
    if robust:
        return (vectors[:, -128:] / values[-128:] ** 0.35 * 2.5).astype(np.float32)
    matrix = vectors[:, -BANDS:] / values[-BANDS:] ** 0.3
    return matrix.astype(np.float32) * (20 / 6)


def head(width, blocks, dropout, *, bands=BANDS):
    # ZIPA has already subsampled to a 20 ms stride.
    return nn.Sequential(
        nn.Conv1d(bands, width, 5, padding=2, bias=False),
        nn.BatchNorm1d(width),
        nn.ReLU(),
        *(Block(width, dropout) for _ in range(blocks)),
        nn.Conv1d(width, len(TOKENS), 1),
    )


def load_data(root, cache, matrix, kokoro, augmented):
    training, dev = [], {}
    for name in QUOTAS:
        for split in ("train", "dev"):
            rows = list(examples(root, name, split))
            if name == "kokoro" and split == "train":
                rows = rows[-kokoro:] if augmented is None else rows[:kokoro]
            if augmented is not None and name == "jvs":
                rows = [r for r in rows if r["subset"] == "nonpara30"]
            sources = [cache]
            if augmented is not None and split == "train" and name in ("jvs", "fleurs"):
                sources.append(augmented)
            data = []
            for row in rows:
                y = torch.tensor(
                    [TOKENS.index(k) for k in tokenize_mora(row["reading"])]
                )
                for source in sources:
                    raw = np.load(source / name / (row["id"] + ".npy"))
                    x = torch.from_numpy(raw.astype(np.float32) @ matrix)
                    data.append((x, y))
            print(name, split, len(data), flush=True)
            if split == "train":
                training.extend(data)
            else:
                dev[name] = sorted(data, key=lambda pair: len(pair[0]))
    training.sort(key=lambda pair: len(pair[0]))
    return training, dev


def train(
    root, cache, output, *, kokoro, epochs, width, blocks, dropout, lr, augmented=None
):
    output.mkdir(parents=True, exist_ok=False)
    robust = augmented is not None
    seed = 43 if robust else SEED
    random.seed(seed)
    torch.manual_seed(seed)
    matrix = projection(root, cache, robust=robust)
    training, dev = load_data(root, cache, matrix, kokoro, augmented)
    language = language_model(root / "kokoro/train.jsonl")
    np.save(output / "projection.npy", matrix)
    net = head(width, blocks, dropout, bands=matrix.shape[1])
    if robust:
        dilations = (1, 1, 2, 4)
        for block, factor in zip(net[3:-1], dilations, strict=True):
            for i in (0, 4):
                conv = block.layers[i]
                conv.dilation = conv.padding = (factor,)
        np.save(output / "dilations.npy", dilations)
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=lr / 10
    )
    report = dict(
        seed=seed,
        kokoro=kokoro,
        clips=len(training),
        epochs=epochs,
        width=width,
        blocks=blocks,
        dropout=dropout,
        lr=lr,
        history=[],
    )
    best = float("inf")
    start = time.monotonic()
    for epoch in range(1, epochs + 1):
        net.train()
        for x, lengths, y, counts in batches(training, 32, True, stride=1):
            optimizer.zero_grad(set_to_none=True)
            scores = net(x).permute(2, 0, 1).log_softmax(2)
            loss = F.ctc_loss(scores, y, lengths, counts)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            optimizer.step()
        scheduler.step()
        errors = {key: validate(net, group, stride=1) for key, group in dev.items()}
        score = sum(errors.values()) / len(errors)
        if score < best:
            best = score
            report["selected_epoch"] = epoch
            export(net, output / "head.npz", language)
        result = dict(
            epoch=epoch,
            errors=errors,
            score=score,
            seconds=round(time.monotonic() - start, 1),
        )
        report["history"].append(result)
        save(output / "training.json", report)
        print(result, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("cache", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        help="expose the encoder and build a fresh cache from model.onnx",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--kokoro", type=int, default=2048)
    parser.add_argument("--epochs", type=int, default=7)
    parser.add_argument("--width", type=int, default=96)
    parser.add_argument(
        "--augmented-cache",
        type=Path,
        help="train the dilated variant with extra noisy FLEURS and nonparallel JVS clips",
    )
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=0.003)
    args = parser.parse_args()
    if not 1 <= args.kokoro <= 12000 or min(args.threads, args.epochs, args.width) < 1:
        parser.error("Use 1 to 12000 Kokoro examples and positive counts.")
    torch.set_num_threads(args.threads)
    model = args.output.parent / "encoder.onnx"
    if args.source:
        model.parent.mkdir(parents=True, exist_ok=True)
        expose_encoder(args.source, model)
        extract(args.data, model, args.cache, args.threads)
    if args.augmented_cache and not args.augmented_cache.exists():
        extract(args.data, model, args.augmented_cache, args.threads, augment=True)
    train(
        args.data,
        args.cache,
        args.output,
        kokoro=args.kokoro,
        epochs=args.epochs,
        width=args.width,
        blocks=4 if args.augmented_cache else 3,
        augmented=args.augmented_cache,
        dropout=args.dropout,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
