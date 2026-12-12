"""Train a compact mora CTC recognizer on CPU using Kokoro Speech and optional JSUT, JVS and FLEURS."""

import argparse
import ctypes
from ctypes.util import find_library
from itertools import groupby
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from .acoustics import RATE, decode
from .evaluate import edit_distance
from .local_model import BANDS, BLOCKS, WIDTH, features
from .prepare_jsut import jsut_split
from .prepare_jvs import speaker_split
from .prepare_kokoro import KANA
from .reference import split_mora, tokenize_mora

TOKENS = ["", *sorted(set(KANA.values()) | {"ー"})]


class Block(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Conv1d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm1d(width),
        )

    def forward(self, x):
        return F.relu(x + self.layers(x))


def network(*, width=WIDTH, blocks=BLOCKS, dropout=0.1):
    return nn.Sequential(
        nn.Conv1d(BANDS, width, 5, stride=2, padding=2, bias=False),
        nn.BatchNorm1d(width),
        nn.ReLU(),
        *(Block(width, dropout) for _ in range(blocks)),
        nn.Conv1d(width, len(TOKENS), 1),
    )


def batches(data, batch_size, shuffle, *, stride=2):
    groups = [data[i : i + batch_size] for i in range(0, len(data), batch_size)]
    if shuffle:
        random.shuffle(groups)
    for group in groups:
        x, y = zip(*group)
        yield (
            pad_sequence(x, batch_first=True).transpose(1, 2).contiguous(),
            torch.tensor([(len(a) + stride - 1) // stride for a in x]),
            pad_sequence(y, batch_first=True),
            torch.tensor(list(map(len, y))),
        )


@torch.no_grad()
def validate(net, dev, *, stride=2):
    net.eval()
    errors = size = 0
    for x, lengths, y, counts in batches(dev, 32, False, stride=stride):
        predictions = net(x).argmax(dim=1)
        for seq, n, target, count in zip(predictions, lengths, y, counts, strict=True):
            guess = [k for k, _ in groupby(seq[:n].tolist()) if k]
            errors += edit_distance(target[:count].tolist(), guess)
            size += int(count)
    return errors / size


def augment(x, lengths):
    """Vary speed and vocal-tract scale without changing the transcript."""
    if random.random() < 0.75:
        speed = random.uniform(0.82, 1.15)
        size = round(x.size(2) / speed)
        lengths = (lengths * size / x.size(2)).round().long().clamp(max=(size + 1) // 2)
        x = F.interpolate(x, size=size, mode="linear", align_corners=False)
    if random.random() < 0.75:
        # Resample the log-mel axis. Keep the lowest band fixed.
        scale = random.uniform(0.90, 1.10)
        bins = torch.arange(BANDS) * scale
        left = bins.long().clamp(max=BANDS - 1)
        right = (left + 1).clamp(max=BANDS - 1)
        x = torch.lerp(x[:, left], x[:, right], (bins - left)[None, :, None])
    return x, lengths


def train_epoch(net, optimizer, data, batch_size, start=None):
    net.train()
    losses = []
    for x, lengths, y, counts in batches(data, batch_size, True):
        x, lengths = augment(x, lengths)
        optimizer.zero_grad(set_to_none=True)
        out = net(x).permute(2, 0, 1).log_softmax(2)
        loss = F.ctc_loss(out, y, lengths, counts)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0, error_if_nonfinite=True)
        optimizer.step()
        losses.append(loss.item())
        if start is not None and len(losses) % 100 == 0:
            print(
                f"{len(losses)} batches, loss {np.mean(losses[-100:]):.3f}, {time.monotonic() - start:.1f}s",
                flush=True,
            )


def train(data, dev, output, epochs, batch_size, language):
    net = network()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=0.0003
    )
    best = float("inf")
    for epoch in range(epochs):
        start = time.monotonic()
        train_epoch(net, optimizer, data, batch_size, start)
        scheduler.step()
        rate = validate(net, dev)
        print(
            f"epoch {epoch + 1}, dev mora error {rate:.4f}, {time.monotonic() - start:.1f}s",
            flush=True,
        )
        if rate < best:
            best = rate
            output.parent.mkdir(exist_ok=True, parents=True)
            export(net, output, language)


@torch.no_grad()
def export(net, output, language):
    """Fold evaluation-time batch normalization into the convolution kernels."""
    arrays = {"tokens": np.array(TOKENS), "language": language}
    shape = (net[0].out_channels, len(net[3:-1]))
    if shape != (WIDTH, BLOCKS):
        arrays["architecture"] = np.array(shape)
    layers = [nn.utils.fusion.fuse_conv_bn_eval(net[0], net[1])]
    for block in net[3:-1]:
        for index in (0, 4):
            layers.append(
                nn.utils.fusion.fuse_conv_bn_eval(
                    block.layers[index], block.layers[index + 1]
                )
            )
    layers.append(net[-1])
    for i, layer in enumerate(layers):
        arrays[f"w{i}"] = layer.weight.detach().flatten(1).T.contiguous().numpy()
        arrays[f"b{i}"] = layer.bias.detach().numpy()
    with output.open("wb") as stream:
        np.savez_compressed(stream, **arrays)


class SoundInfo(ctypes.Structure):
    _fields_ = [
        ("frames", ctypes.c_int64),
        ("samplerate", ctypes.c_int),
        ("channels", ctypes.c_int),
        ("format", ctypes.c_int),
        ("sections", ctypes.c_int),
        ("seekable", ctypes.c_int),
    ]


def sound_library():
    # Training opens thousands of FLACs. Avoid a decoder subprocess per file.
    name = find_library("sndfile")
    if not name:
        raise RuntimeError("Install libsndfile for Kokoro training.")
    lib = ctypes.CDLL(name)
    lib.sf_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.POINTER(SoundInfo)]
    lib.sf_open.restype = ctypes.c_void_p
    lib.sf_readf_float.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    lib.sf_readf_float.restype = ctypes.c_int64
    lib.sf_close.argtypes = [ctypes.c_void_p]
    return lib


def read_mono(lib, path, rate):
    info = SoundInfo()
    handle = lib.sf_open(bytes(path), 0x10, ctypes.byref(info))  # SFM_READ
    if not handle:
        raise OSError(f"Could not open {path}")
    try:
        if (
            info.channels != 1
            or info.samplerate != rate
            or not 0 < info.frames <= 15 * rate
        ):
            raise ValueError(
                f"Expected a mono {rate} Hz recording up to 15 seconds long at {path}."
            )
        audio = np.empty(info.frames, dtype=np.float32)
        if lib.sf_readf_float(handle, audio.ctypes.data, info.frames) != info.frames:
            raise OSError(f"Incomplete recording at {path}")
        return audio
    finally:
        lib.sf_close(handle)


def fleurs_examples(manifest, split):
    """Load entire 16 kHz utterances, including training readings beyond the UI limit."""
    lib = sound_library()
    found = False
    with manifest.open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            path = Path(row["audio"])
            if (
                row["split"] != split
                or path != Path(split, path.name)
                or row["id"] != f"fleurs-ja-{split}-{path.stem}"
            ):
                raise ValueError(f"{row['id']} outside the FLEURS {split} split.")
            audio = read_mono(lib, manifest.parent / path, RATE)
            units = tokenize_mora(row["reading"])
            target = torch.tensor([TOKENS.index(k) for k in units])
            found = True
            yield row["id"], audio, target
    if not found:
        raise ValueError(f"Empty FLEURS {split} split.")


def dataset(manifest, split, limit=None, *, jsut=False, jvs=False, subset=None):
    lib = None if jsut else sound_library()
    data = []
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] != split:
                raise ValueError(f"{row['id']} does not belong to the {split} split.")
            if subset is not None and row["subset"] != subset:
                continue
            path = manifest.parent / row["audio"]
            units = split_mora(row["reading"])
            if jsut:
                if row["speaker"] != "JSUT" or jsut_split(row["reading"]) != split:
                    raise ValueError(f"{row['id']} is outside the JSUT {split} split.")
                unknown = set(units).difference(TOKENS)
                if unknown:
                    print(
                        f"Skipping {row['id']}, unsupported mora {sorted(unknown)}",
                        file=sys.stderr,
                    )
                    continue
                # The 48 kHz source would truncate a 30 ms window in our 1024-point FFT.
                # Resample with the same decoder used at inference.
                mel = features(decode(path.read_bytes()))
            else:
                rate = 24000 if jvs else 22050
                if jvs and speaker_split(row["speaker"]) != split:
                    raise ValueError(
                        f"{row['id']} outside the JVS {split} speaker split."
                    )
                mel = features(read_mono(lib, path, rate), rate)
            mel = mel.astype(np.float16)
            target = [TOKENS.index(k) for k in units]
            data.append((torch.from_numpy(mel).float(), torch.tensor(target)))
            if len(data) == limit:
                break
    if not data:
        raise ValueError(f"Empty {split} manifest.")
    return sorted(data, key=lambda item: len(item[0]))


def language_model(manifest):
    """Interpolate sparse three-mora counts with the preceding-mora distribution."""
    ids = {token: i for i, token in enumerate(TOKENS)}
    counts = np.zeros((len(ids),) * 3, dtype=np.float32)
    with manifest.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["split"] != "train":
                raise ValueError(f"{row['id']} does not belong to the train split.")
            # Two blanks denote the initial context. Do not join utterances.
            sequence = [0, 0] + [ids[k] for k in split_mora(row["reading"])]
            for a, b, c in zip(sequence, sequence[1:], sequence[2:]):
                counts[a, b, c] += 1
    bigrams = counts.sum(axis=0) + 0.1
    bigrams /= bigrams.sum(axis=-1, keepdims=True)
    smoothed = counts + 10 * bigrams
    return np.log(smoothed / smoothed.sum(axis=-1, keepdims=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("dev", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--jsut-train",
        type=Path,
        help="add a prepare_jsut --split train manifest to acoustic training",
    )
    parser.add_argument(
        "--jvs-train",
        type=Path,
        help="add the prepare_jvs training manifest to acoustic training",
    )
    parser.add_argument(
        "--fleurs-train",
        type=Path,
        help="add the prepare_asr fleurs training manifest, including --long-train",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=12000,
        help="number of training recordings, uses all train transcripts for the language model",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if min(args.limit, args.epochs, args.threads) < 1:
        parser.error("Use positive limits, epochs and CPU thread counts.")
    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    data = dataset(args.train, "train", args.limit)
    print(f"Loaded {len(data)} Kokoro recordings.", flush=True)
    for corpus, manifest in (("jsut", args.jsut_train), ("jvs", args.jvs_train)):
        if manifest:
            extra = dataset(
                manifest, "train", jsut=corpus == "jsut", jvs=corpus == "jvs"
            )
            print(f"Loaded {len(extra)} {corpus.upper()} recordings.", flush=True)
            data.extend(extra)
    if args.fleurs_train:
        before = len(data)
        for _, audio, target in fleurs_examples(args.fleurs_train, "train"):
            data.append((torch.from_numpy(features(audio)), target))
        print(f"Loaded {len(data) - before} FLEURS recordings.", flush=True)
    data.sort(key=lambda item: len(item[0]))
    dev = dataset(args.dev, "dev")
    train(data, dev, args.output, args.epochs, 32, language_model(args.train))


if __name__ == "__main__":
    main()
