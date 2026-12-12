"""Train and check an experimental internal-drop classifier on JSUT phrases."""

import argparse
import copy
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from .accent_model import (
    AccentNet,
    SCREEN_SCORE,
    inputs,
    load_accent_model,
    predictions,
)
from .prepare_jsut import jsut_split
from .prepare_jvs import speaker_split
from .prosody import estimate_accent


def train_epoch(model, optimizer, x, y):
    model.train()
    for indices in torch.randperm(len(x)).split(128):
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(x[indices]), y[indices])
        loss.backward()
        optimizer.step()


def train(x, y, dev_x, dev_y, pretrain=None):
    torch.manual_seed(42)
    model = AccentNet()
    if pretrain is not None:
        # Keep template supervision out of checkpoint selection. Reset Adam's
        # moments before fine-tuning on the manual JSUT categories.
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
        for _ in range(4):
            train_epoch(model, optimizer, *pretrain)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    best = float("inf")
    for _ in range(18):
        train_epoch(model, optimizer, x, y)
        model.eval()
        with torch.no_grad():
            validation = F.cross_entropy(model(dev_x), dev_y).item()
        if validation < best:
            best = validation
            state = copy.deepcopy(model.state_dict())
    model.load_state_dict(state)
    return model


def summary(truth, answers):
    """Track coverage separately so an abstaining classifier cannot hide its misses."""
    right = sum(a == b for a, b in zip(truth, answers, strict=True))
    issued = sum(a is not None for a in answers)
    hits = sum(a == b and a != 0 for a, b in zip(truth, answers, strict=True))
    return dict(
        total=len(truth),
        issued=issued,
        correct=right,
        coverage=issued / len(truth),
        accuracy_when_issued=right / issued if issued else None,
        true_internal=sum(t != 0 for t in truth),
        predicted_internal=sum(a not in (0, None) for a in answers),
        correct_internal=hits,
    )


def jsut_rows(path, split):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        raise ValueError(f"Empty {split} manifest.")
    for row in rows:
        if row["split"] != split or jsut_split(row["source_reading"]) != split:
            raise ValueError(f"{row['id']} outside JSUT {split} split.")
    return rows


def reference_scores(rows, truth, guesses, scores):
    confident = [
        g if s >= SCREEN_SCORE else None for g, s in zip(guesses, scores, strict=True)
    ]
    # Asking for n-1 possible drops gives exactly the class set we can
    # observe inside n mora, regardless of grammatical role.
    heuristic = []
    for row in rows:
        estimate = estimate_accent(row["pitches"], particle=True)
        heuristic.append(estimate["candidates"][0] if estimate else None)
    return {
        "score_at_least_0.90": summary(truth, confident),
        "always_no_internal_drop": summary(truth, [0] * len(truth)),
        "two_level_fit": summary(truth, heuristic),
    }


def jvs_rows(path, split):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if not rows:
        raise ValueError(f"Empty JVS {split} manifest.")
    for row in rows:
        if row["split"] != split or speaker_split(row["speaker"]) != split:
            raise ValueError(f"{row['id']} outside JVS {split} speaker split.")
    return rows


def benchmark(folder, output, jvs_train=None):
    rows = {
        split: jsut_rows(folder / f"{split}.jsonl", split)
        for split in ("train", "dev", "test")
    }
    x = {s: inputs(r) for s, r in rows.items()}
    y = {
        s: torch.tensor([row["internal_drop"] for row in group])
        for s, group in rows.items()
    }
    report = {"counts": {s: len(r) for s, r in rows.items()}}
    pretrain = None
    if jvs_train:
        weak = jvs_rows(jvs_train, "train")
        protected = {
            row["id"].rsplit("-", 1)[0]
            for split in ("dev", "test")
            for row in rows[split]
        }
        if any(row["prompt_id"] in protected for row in weak):
            raise ValueError("JVS pretraining includes held-out JSUT prompts.")
        pretrain = inputs(weak), torch.tensor([row["template_drop"] for row in weak])
        report["counts"]["jvs_pretrain"] = len(weak)
    for name in ("full", "without_pitch_values"):
        if name == "without_pitch_values":
            for data in x.values():
                data[:, :, :4] = 0
            if pretrain is not None:
                pretrain[0][:, :, :4] = 0
        model = train(x["train"], y["train"], x["dev"], y["dev"], pretrain)
        if name == "full":
            torch.save(model.state_dict(), output)
        for split in ("dev", "test"):
            results = report.setdefault(split, {})
            truth = y[split].tolist()
            guesses, scores = predictions(model, x[split])
            results[name] = summary(truth, guesses)
            if name == "full":
                results.update(reference_scores(rows[split], truth, guesses, scores))
    print(json.dumps(report, indent=2))


def screening_result(row, guess, score):
    """Preserve conflicts for inspection. No automatic decision creates an observed label."""
    result = {
        k: row[k]
        for k in (
            "id",
            "reading",
            "word",
            "dictionary_accents",
            "source_start",
            "source_end",
        )
    }
    result.update(predicted_internal_drop=guess, model_score=round(score, 6))
    if score >= SCREEN_SCORE and row["dictionary_accents"] == [guess]:
        result["provisional_accent"] = guess
    return result


def apply_model(manifest, weights, *, evaluate):
    if evaluate:
        rows = jsut_rows(manifest, "test")
    else:
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
    guesses, scores = predictions(load_accent_model(weights), inputs(rows))
    if evaluate:
        truth = [row["internal_drop"] for row in rows]
        results = reference_scores(rows, truth, guesses, scores)
        results["full"] = summary(truth, guesses)
        print(json.dumps(results, indent=2))
        return
    for row, guess, score in zip(rows, guesses, scores, strict=True):
        result = screening_result(row, guess, score)
        print(json.dumps(result, ensure_ascii=False))


def score_templates(manifest, weights):
    rows = jvs_rows(manifest, "test")
    report = {}
    for subset in ("nonpara30", "parallel100"):
        group = [r for r in rows if r["subset"] == subset]
        if group:
            guesses, scores = predictions(load_accent_model(weights), inputs(group))
            truth = [r["template_drop"] for r in group]
            report[subset] = reference_scores(group, truth, guesses, scores)
            report[subset]["full"] = summary(truth, guesses)
    print(json.dumps({"jvs_template_agreement": report}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    fit = commands.add_parser(
        "benchmark", help="fit on train and report dev and test results"
    )
    fit.add_argument(
        "folder", type=Path, help="JSUT phrase files train.jsonl, dev.jsonl, test.jsonl"
    )
    fit.add_argument("output", type=Path, help="output model weights")
    fit.add_argument(
        "--jvs-train", type=Path, help="pretrain on JVS training speakers before JSUT"
    )
    for name, description in (
        ("templates", "measure agreement with automatic JVS test templates"),
        ("screen", "compare predictions to Kokoro dictionary candidates"),
        ("evaluate", "score a JSUT test manifest with a saved model"),
    ):
        apply = commands.add_parser(name, help=description)
        apply.add_argument("manifest", type=Path)
        apply.add_argument("weights", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.action == "benchmark":
        benchmark(args.folder, args.output, args.jvs_train)
    elif args.action == "templates":
        score_templates(args.manifest, args.weights)
    else:
        apply_model(args.manifest, args.weights, evaluate=args.action == "evaluate")


if __name__ == "__main__":
    main()
