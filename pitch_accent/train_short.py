"""Fine-tune a separate short-utterance head on frozen ZIPA features."""

import argparse
from itertools import groupby
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .evaluate import edit_distance
from .reference import split_mora
from .short_features import check_split
from .train_kokoro import batches
from .zipa_mora import dilations, load


class ShortHead(nn.Module):
    """Restore the exported, batch-norm-folded residual convolutions for transfer."""

    @torch.no_grad()
    def __init__(self, layers, factors):
        super().__init__()
        self.convs = nn.ModuleList()
        kernels = [5] + [3] * (len(layers) - 2) + [1]
        dilated = [1] + [d for d in factors for _ in range(2)] + [1]
        for (w, b), kernel, d in zip(layers, kernels, dilated, strict=True):
            conv = nn.Conv1d(
                w.shape[0] // kernel,
                len(b),
                kernel,
                dilation=d,
                padding=d * (kernel // 2),
            )
            conv.weight.copy_(torch.from_numpy(w.T).reshape_as(conv.weight))
            conv.bias.copy_(torch.from_numpy(b))
            self.convs.append(conv)

    def forward(self, x, lengths):
        # Bias in the padded tail otherwise leaks into valid edge frames
        # through the next dilated convolution, especially on two-mora clips.
        keep = torch.arange(x.size(2))[None, None, :] < lengths[:, None, None]
        x = F.relu(self.convs[0](x)) * keep
        for i in range(1, len(self.convs) - 1, 2):
            h = F.relu(self.convs[i](x)) * keep
            x = F.relu(x + self.convs[i + 1](h)) * keep
        return self.convs[-1](x)

    def export(self, path):
        arrays = {}
        for i, conv in enumerate(self.convs):
            arrays[f"w{i}"] = conv.weight.detach().flatten(1).T.contiguous().numpy()
            arrays[f"b{i}"] = conv.bias.detach().numpy()
        np.savez(path, **arrays)


def examples(paths, split, tokens):
    data = []
    for path in paths:
        with np.load(path) as cache:
            rows = json.loads(str(cache["rows"]))
            lengths = cache["lengths"]
            features = cache["features"]
        if sum(lengths) != len(features):
            raise ValueError(f"Invalid feature lengths in {path}")
        for row, x in zip(rows, np.split(features, lengths.cumsum()[:-1]), strict=True):
            check_split(row, split)
            y = [tokens.index(k) for k in split_mora(row["reading"])]
            data.append((torch.from_numpy(x), torch.tensor(y)))
    return sorted(data, key=lambda item: len(item[0]))


@torch.no_grad()
def measure(net, data):
    net.eval()
    edits = count = exact = 0
    for x, lengths, y, sizes in batches(data, 32, False, stride=1):
        sequences = net(x, lengths).argmax(1)
        for seq, n, ref, k in zip(sequences, lengths, y, sizes, strict=True):
            guess = [t for t, _ in groupby(seq[:n].tolist()) if t]
            distance = edit_distance(ref[:k].tolist(), guess)
            edits += distance
            count += int(k)
            exact += int(distance == 0)
    return dict(edits=edits, mora=count, exact=exact, clips=len(data))


def train(base, sources, validation, output, *, depth, lr, epochs, seed):
    torch.manual_seed(seed)
    random.seed(seed)
    _, tokens, layers, _ = load(base)
    net = ShortHead(layers, dilations(base))
    if depth == "linear":
        net.convs[:-1].requires_grad_(False)
    elif depth == "last":
        net.convs[:-3].requires_grad_(False)
    training = examples(sources, "train", tokens)
    dev = {p.stem: examples([p], "dev", tokens) for p in validation}
    if len(dev) != len(validation):
        raise ValueError("Choose distinct development cache names.")
    optimizer = torch.optim.AdamW(net.parameters(), lr=lr)
    output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    with (output / "history.jsonl").open("w") as f:
        for epoch in range(epochs + 1):
            if epoch:
                net.train()
                for x, lengths, y, sizes in batches(training, 32, True, stride=1):
                    optimizer.zero_grad(set_to_none=True)
                    scores = net(x, lengths).permute(2, 0, 1).log_softmax(2)
                    loss = F.ctc_loss(scores, y, lengths, sizes)
                    loss.backward()
                    nn.utils.clip_grad_norm_(
                        net.parameters(), 5, error_if_nonfinite=True
                    )
                    optimizer.step()
            results = {k: measure(net, v) for k, v in dev.items()}
            score = sum(
                r["edits"] / r["mora"] + 1 - r["exact"] / r["clips"]
                for r in results.values()
            ) / (2 * len(results))
            if score < best:
                best = score
                net.export(output / "weights.npz")
            record = dict(
                epoch=epoch,
                seed=seed,
                depth=depth,
                lr=lr,
                clips=len(training),
                sources=[p.stem for p in sources],
                dev=results,
                score=score,
            )
            print(json.dumps(record), file=f, flush=True)
            print(
                output.name,
                epoch,
                round(score, 5),
                [(k, v["edits"], v["exact"]) for k, v in results.items()],
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--base", type=Path, default=Path("models/context/robust"))
    parser.add_argument("--train", nargs="+", type=Path, required=True)
    parser.add_argument("--dev", nargs="+", type=Path, required=True)
    parser.add_argument("--depth", choices=["linear", "last", "full"], default="full")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    train(
        args.base,
        args.train,
        args.dev,
        args.output,
        depth=args.depth,
        lr=args.lr,
        epochs=args.epochs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
