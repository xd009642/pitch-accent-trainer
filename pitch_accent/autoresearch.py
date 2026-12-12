"""Run a bounded development-only search for a CPU mora recognizer."""

import argparse
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from .adapt_mora import restore
from .local_model import BLOCKS, WIDTH, features
from .train_fleurs import load_fleurs
from .train_fleurs import train_epoch as fine_tune_epoch
from .train_kokoro import (
    dataset,
    export,
    fleurs_examples,
    language_model,
    network,
    train_epoch,
    validate,
)

# Keep the pilot mix close to the joint corpus. Draw before pooling because
# dataset() sorts by duration and a simple prefix would select short clips.
QUOTAS = {"kokoro": 2240, "jsut": 576, "jvs": 1024, "fleurs": 256}
SEED = 42


@dataclass(frozen=True)
class Recipe:
    width: int = WIDTH
    blocks: int = BLOCKS
    lr: float = 0.003
    dropout: float = 0.1


def best(rows):
    return min(rows, key=lambda row: (row["score"], row["parameters"]))


def propose(rows):
    """Compare architectures first, then tune the winning shape and learning rate."""
    base = Recipe()
    initial = [base, replace(base, width=128), replace(base, blocks=7)]
    if len(rows) < len(initial):
        return initial[len(rows)]
    architecture = Recipe(**best(rows[:3])["recipe"])
    if len(rows) < 5:
        return replace(architecture, lr=(0.002, 0.0045)[len(rows) - 3])
    tuned = Recipe(**best(rows[:5])["recipe"])
    return replace(tuned, dropout=(0.05, 0.2)[len(rows) - 5])


def corpus(root, *, refine=False):
    train, dev, pilot = [], {}, []
    rng = random.Random(SEED)
    for name, count in QUOTAS.items():
        folder = root / name
        if name == "fleurs":
            examples = [
                (torch.from_numpy(features(audio)), y)
                for _, audio, y in fleurs_examples(folder / "train.jsonl", "train")
            ]
            held = [pair for _, pair in load_fleurs(folder, "dev")]
        else:
            flags = {"jsut": name == "jsut", "jvs": name == "jvs"}
            limit = {"kokoro": 768, "jsut": 512} if refine else {"kokoro": 12000}
            examples = dataset(
                folder / "train.jsonl",
                "train",
                limit.get(name),
                subset="nonpara30" if refine and name == "jvs" else None,
                **flags,
            )
            held = dataset(
                folder / "dev.jsonl",
                "dev",
                subset="nonpara30" if name == "jvs" else None,
                **flags,
            )
        if refine:
            if name == "jvs":
                examples = rng.sample(examples, count)
        else:
            pilot.extend(rng.sample(examples, count))
        print(f"{name} train {len(examples)}, dev {len(held)}", flush=True)
        train.extend(examples)
        dev[name] = sorted(held, key=lambda pair: len(pair[0]))
    for items in (train, pilot):
        items.sort(key=lambda pair: len(pair[0]))
    return pilot, train, dev


def evaluate(net, dev):
    errors = {name: validate(net, examples) for name, examples in dev.items()}
    return dict(
        errors=errors,
        score=sum(errors.values()) / len(errors),
        parameters=sum(p.numel() for p in net.parameters()),
    )


class BidirectionalContext(torch.nn.Module):
    def __init__(self, width):
        super().__init__()
        self.rnn = torch.nn.LSTM(
            width, width // 2, bidirectional=True, batch_first=True
        )
        self.norm = torch.nn.LayerNorm(width)

    def forward(self, x):
        out, _ = self.rnn(x.transpose(1, 2))
        return self.norm(out).transpose(1, 2)


def context_pilots(pilot, dev, output):
    """Match the earlier wide pilot, varying only the temporal context."""
    recipe = Recipe(width=128, lr=0.002)
    output.mkdir(parents=True, exist_ok=False)
    for variant in ("dilated", "lstm", "plain"):
        _, result = trial(recipe, pilot, dev, 4, variant, context=variant)
        save(output / f"{variant}.json", result)


def trial(recipe, train, dev, epochs, label, *, seed=SEED, context="plain"):
    torch.manual_seed(seed)
    random.seed(seed)
    net = network(width=recipe.width, blocks=recipe.blocks, dropout=recipe.dropout)
    if context == "dilated":
        for block, dilation in zip(net[3:-1], (1, 1, 2, 4, 2), strict=True):
            for index in (0, 4):
                conv = block.layers[index]
                conv.dilation = conv.padding = (dilation,)
    elif context == "lstm":
        net = torch.nn.Sequential(
            *net[:-1], BidirectionalContext(recipe.width), net[-1]
        )
    elif context != "plain":
        raise ValueError(f"Unknown context experiment {context}")
    optimizer = torch.optim.AdamW(net.parameters(), lr=recipe.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, epochs, eta_min=recipe.lr / 10
    )
    start = time.monotonic()
    history = []
    print(label, recipe, flush=True)
    for epoch in range(epochs):
        train_epoch(net, optimizer, train, 32)
        scheduler.step()
        result = evaluate(net, dev)
        history.append(result["errors"])
        print(
            f"{label} epoch {epoch + 1} mean {result['score']:.5f} "
            f"{time.monotonic() - start:.1f}s",
            flush=True,
        )
    return net, dict(
        recipe=asdict(recipe),
        **result,
        history=history,
        seconds=round(time.monotonic() - start, 1),
    )


def fingerprint(root, base):
    digest = hashlib.sha256(base.read_bytes())
    for name in QUOTAS:
        for split in ("train", "dev"):
            digest.update((root / name / f"{split}.jsonl").read_bytes())
    return digest.hexdigest()


def save(path, state):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def refine_pair(root, base, output):
    """Test the same FLEURS-heavy replay schedule on both full checkpoints."""
    state = json.loads((output / "search.json").read_text(encoding="utf-8"))
    if "finalist" not in state or state["fingerprint"] != fingerprint(root, base):
        raise ValueError("Refinement requires a completed search with the same data.")
    path = output / "refinement.json"
    if path.exists():
        raise FileExistsError(f"Refinement already recorded in {path}.")
    _, train, dev = corpus(root, refine=True)
    trials = []
    for label, source in (("baseline", base), ("finalist", output / "candidate.npz")):
        random.seed(SEED)
        torch.manual_seed(SEED)
        net, language = restore(source)
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.00006)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, 3, eta_min=0.000012
        )
        lowest = float("inf")
        for epoch in range(4):
            if epoch:
                fine_tune_epoch(net, optimizer, train)
                scheduler.step()
            result = evaluate(net, dev)
            print(label, epoch, result, flush=True)
            if epoch and result["score"] < lowest:
                export(net, output / f"{label}-refined.npz", language)
                lowest = result["score"]
            trials.append(dict(source=label, epoch=epoch, **result))
    winner = best(trials)
    if winner["epoch"]:
        checkpoint = output / f"{winner['source']}-refined.npz"
    else:
        checkpoint = (
            base if winner["source"] == "baseline" else output / "candidate.npz"
        )
    save(path, dict(trials=trials, winner=winner, checkpoint=str(checkpoint)))


def search(root, base, output, resume):
    output.mkdir(parents=True, exist_ok=resume)
    path = output / "search.json"
    key = fingerprint(root, base)
    if resume:
        state = json.loads(path.read_text(encoding="utf-8"))
        if state["fingerprint"] != key:
            raise ValueError("The training manifests or base checkpoint changed.")
        if "finalist" in state:
            print("Search already completed.")
            return
    else:
        state = dict(fingerprint=key, pilots=[])
        save(path, state)
    pilot, train, dev = corpus(root)
    baseline, prior = restore(base)
    language = language_model(root / "kokoro/train.jsonl")
    if not (language == prior).all():
        raise ValueError("Use the joint checkpoint and its original language model.")
    state["baseline"] = evaluate(baseline, dev)
    print("Joint baseline", state["baseline"], flush=True)
    save(path, state)
    rows = state["pilots"]
    while len(rows) < 7:
        _, result = trial(propose(rows), pilot, dev, 4, f"pilot-{len(rows) + 1}")
        rows.append(result)
        save(path, state)
        print("Leading pilot", best(rows)["recipe"], flush=True)

    # The full-budget baseline already exists. Evaluate the strongest alternative
    # even when the baseline leads the short runs.
    recipe = Recipe(**best(rows[1:])["recipe"])
    net, result = trial(recipe, train, dev, 12, "finalist")
    export(net, output / "candidate.npz", language)
    state["finalist"] = result
    state["improved"] = result["score"] < state["baseline"]["score"]
    save(path, state)
    print("Finalist", result["errors"], "improved", state["improved"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("base", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="reuse completed trials")
    mode.add_argument(
        "--refine", action="store_true", help="fine-tune both full models after search"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Use a positive thread count.")
    torch.set_num_threads(args.threads)
    if args.refine:
        refine_pair(args.data, args.base, args.output)
    else:
        search(args.data, args.base, args.output, args.resume)


if __name__ == "__main__":
    main()
