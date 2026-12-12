"""Fit a mora language model on the joint training transcripts only."""

import argparse
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from .autoresearch import SEED
from .reference import tokenize_mora
from .train_kokoro import TOKENS


def data(root, name, split):
    seen = set()
    xs = []
    with (root / name / f"{split}.jsonl").open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            if row["split"] != split:
                raise ValueError(f"{row['id']} is outside the {split} split.")
            if row["reading"] in seen:
                continue
            seen.add(row["reading"])
            units = tokenize_mora(row["reading"])
            if set(units).difference(TOKENS):
                continue
            xs.append(torch.tensor([0] + [TOKENS.index(k) for k in units] + [0]))
    return xs


class MoraLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(len(TOKENS), 96)
        self.dropout = nn.Dropout(0.20)
        self.rnn = nn.LSTM(96, 160, 2, batch_first=True, dropout=0.20)
        self.head = nn.Linear(160, len(TOKENS))

    def forward(self, x):
        hidden, _ = self.rnn(self.dropout(self.embedding(x)))
        return self.head(self.dropout(hidden))


def batches(rows):
    rows.sort(key=len)
    return [
        pad_sequence(rows[i : i + 128], batch_first=True, padding_value=-1)
        for i in range(0, len(rows), 128)
    ]


def loss(net, seq, reduction):
    scores = net(seq[:, :-1].clamp(min=0))
    return nn.functional.cross_entropy(
        scores.transpose(1, 2), seq[:, 1:], ignore_index=-1, reduction=reduction
    )


@torch.no_grad()
def evaluate(net, groups):
    net.eval()
    rates = {}
    for name, group in groups.items():
        total = sum(loss(net, seq, "sum").item() for seq in group)
        count = sum(int((seq[:, 1:] >= 0).sum()) for seq in group)
        rates[name] = round(total / count, 5)
    return rates


def train(root, output):
    random.seed(SEED)
    torch.manual_seed(SEED)
    training = []
    dev = {}
    # Repeated readings by different speakers supply no new text. Replay
    # some shorter corpora so literary Kokoro does not dominate the prior.
    for name, repeats in [("kokoro", 1), ("jsut", 2), ("jvs", 1), ("fleurs", 3)]:
        training.extend(data(root, name, "train") * repeats)
        dev[name] = batches(data(root, name, "dev"))
    net = MoraLSTM()
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 12, eta_min=0.0003)
    chunks = batches(training)
    best = float("inf")
    for epoch in range(12):
        random.shuffle(chunks)
        net.train()
        for seq in chunks:
            optimizer.zero_grad(set_to_none=True)
            loss(net, seq, "mean").backward()
            nn.utils.clip_grad_norm_(net.parameters(), 2, error_if_nonfinite=True)
            optimizer.step()
        schedule.step()
        scores = evaluate(net, dev)
        print(epoch + 1, scores, flush=True)
        if sum(scores.values()) < best:
            best = sum(scores.values())
            with output.open("wb") as stream:
                np.savez(stream, **{k: v.numpy() for k, v in net.state_dict().items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh language model path.")
    torch.set_num_threads(args.threads)
    train(args.data, args.output)


if __name__ == "__main__":
    main()
