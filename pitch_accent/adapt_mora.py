"""Fine-tune a private copy of a mora recognizer from learner collection rounds 1 and 2."""

import argparse
import json
from pathlib import Path
import random

import torch
from torch.nn import functional as F

from .acoustics import decode, trim
from .collection import plan
from .evaluate import validate_labels
from .local_model import features, load_mora_model
from .train_kokoro import TOKENS, augment, export, network


def restore(path):
    """Restore the folded inference kernels without changing frame scores."""
    tokens, layers, language = load_mora_model(path)
    if tokens != TOKENS:
        raise ValueError("This checkpoint does not use the training vocabulary.")
    # eval keeps dropout off and running statistics fixed even during backprop.
    # Per-take batch statistics would change predictions at export.
    net = network(width=layers[0][1].size, blocks=(len(layers) - 2) // 2).eval()
    pairs = [(net[0], net[1])]
    for block in net[3:-1]:
        pairs.extend((block.layers[i], block.layers[i + 1]) for i in (0, 4))
    pairs.append((net[-1], None))
    with torch.no_grad():
        for (conv, norm), (weight, bias) in zip(pairs, layers, strict=True):
            conv.weight.copy_(torch.from_numpy(weight.T).view_as(conv.weight))
            if norm is None:
                conv.bias.copy_(torch.from_numpy(bias))
            else:
                # The folded layer is already normalized. Start with unit
                # denominator, carrying its entire offset in the affine bias.
                norm.running_var.fill_(1 - norm.eps)
                norm.bias.copy_(torch.from_numpy(bias))
    return net, language


def examples(manifest):
    prompts = {p["id"]: p for p in plan() if p["split"] == "dev"}
    with manifest.open(encoding="utf-8") as source:
        for row in map(json.loads, source):
            key = row["id"]
            prompt = prompts.pop(key, None)
            if (
                not prompt
                or row["split"] != "dev"
                or row["round"] != prompt["round"]
                or row["reading"] != prompt["reading"]
                or row["audio"] != f"{key}.wav"
            ):
                raise ValueError(f"{key} is not a unique development take.")
            audio = decode((manifest.parent / row["audio"]).read_bytes())
            speech, _ = trim(audio)
            mel = torch.from_numpy(features(speech)).T.unsqueeze(0)
            target = torch.tensor([TOKENS.index(k) for k in validate_labels(row)])
            yield mel, target


def adapt(base, manifest, output):
    if output.exists():
        raise FileExistsError(f"Choose a new checkpoint path. {output} exists.")
    random.seed(42)
    torch.manual_seed(42)
    data = list(examples(manifest))
    if not data:
        raise ValueError("No development takes found.")
    net, language = restore(base)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.00015)
    for _ in range(15):
        random.shuffle(data)
        for mel, target in data:
            x, _ = augment(mel, torch.tensor([(mel.size(2) + 1) // 2]))
            optimizer.zero_grad()
            scores = net(x).permute(2, 0, 1).log_softmax(2)
            loss = F.ctc_loss(scores, target, [scores.size(0)], [len(target)])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            optimizer.step()
    export(net, output, language)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        adapt(args.base, args.manifest, args.output)
    except (ValueError, OSError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
