"""Select a fixed listening panel from the local practice and drill archives."""

import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from random import Random
from secrets import randbits
from statistics import mean

from .analysis import analyze
from .prepare_asr import pronunciation


def predictions(result):
    support = [
        m["pronunciation"]["score"]
        for m in result["mora"]
        if m["pronunciation"] and m["pronunciation"]["score"] is not None
    ]
    matched = [x["match"] for x in result["feedback"] if x["match"] is not None]
    return dict(
        prompt=result["prompt"],
        native_speaker=result.get("native_speaker"),
        method=result["method"],
        warning=result["alignment_warning"],
        mora=len(result["mora"]),
        graded=len(support),
        articulation=(result.get("pace") or {}).get("articulation"),
        mean_support=mean(support) if support else None,
        pitch_pairs=len(matched),
        pitch_match=mean(matched) if matched else None,
    )


@dataclass
class Take:
    name: str
    audio: Path
    inputs: dict
    revision: Path | None = None
    native_speaker: bool | None = None

    def prediction(self, models):
        if models is not None:
            try:
                return analyze(self.audio.read_bytes(), **self.inputs, **models)
            except ValueError as exc:
                # Recognition failures are especially important for a listening test.
                return {"error": str(exc)}
        if self.revision:
            saved = json.loads(self.revision.read_text(encoding="utf-8"))
            return (
                saved["analysis"] if "analysis" in saved else {"error": saved["error"]}
            )
        return {"error": "No saved analysis"}


def discover(root):
    """One entry per recording, even when a prompt has been corrected repeatedly."""
    if not root.is_dir():
        raise ValueError(f"No recording directory at {root}")
    practice = root / "practice-v1" if (root / "practice-v1").is_dir() else root
    for wav in sorted(practice.glob("*/audio.wav")):
        revision = max(wav.parent.glob("*.json"), default=None)
        saved = json.loads(revision.read_text(encoding="utf-8")) if revision else {}
        yield Take(
            wav.parent.name,
            wav,
            saved.get("inputs", {}),
            revision,
            saved.get("native_speaker"),
        )

    drills = root / "learner-v1" if (root / "learner-v1").is_dir() else root
    manifest = drills / "manifest.jsonl"
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as stream:
            for row in map(json.loads, stream):
                inputs = {k: row[k] for k in ("prompt", "reading", "particle")}
                yield Take(
                    row["id"],
                    drills / row["audio"],
                    inputs,
                    native_speaker=row.get("native_speaker"),
                )


def select(takes, count, rng, uniform=False):
    if count < 1:
        raise ValueError("Select at least one clip.")
    count = min(count, len(takes))
    if uniform:
        return rng.sample(takes, count)
    # Sample prompts before attempts. Repeated practice of one word should
    # not crowd out the rest of a small panel.
    groups = defaultdict(list)
    for take in takes:
        prompt = (
            take.inputs.get("prompt", "").strip()
            or take.inputs.get("reading", "").strip()
        )
        groups[prompt or take.name].append(take)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while len(selected) < count:
        available = [group for group in groups.values() if group]
        rng.shuffle(available)
        selected.extend(group.pop() for group in available[: count - len(selected)])
    return selected


def sample(args):
    if args.study.exists():
        raise FileExistsError(
            f"Choose a new study directory. {args.study} already exists."
        )
    takes = list(discover(args.archive))
    seed = args.seed if args.seed is not None else randbits(64)
    chosen = select(takes, args.count, Random(seed), args.uniform)
    models = None
    if args.rescore:
        from .__main__ import bundled_models

        context, reazon = bundled_models()
        if not context or not reazon:
            raise ValueError(
                "Run --rescore with the practice environment and bundled models."
            )
        try:
            from unidic_lite import DICDIR
        except ImportError as exc:
            raise ValueError("Install the practice extra for --rescore.") from exc

        models = dict(
            mora_model=context, reazon_dir=reazon, dictionary_dir=Path(DICDIR)
        )

    def entries():
        for take in chosen:
            result = take.prediction(models)
            prompt = take.inputs.get("prompt", "").strip()
            reading = take.inputs.get("reading", "").strip()
            if "error" in result:
                if prompt and not reading:
                    reading, _ = pronunciation(prompt, allow_long=True)
                item = dict(
                    warning=result["error"],
                    mean_support=None,
                    pitch_match=None,
                    articulation=None,
                )
            else:
                item = predictions(result)
                # The recognizer cannot supply its own ground truth on free speech.
                if prompt or reading:
                    reading = result["reading"]
            item.update(
                prompt=prompt, reading=reading, native_speaker=take.native_speaker
            )
            yield take.name, take.audio, item

    return entries(), dict(
        population=len(takes), seed=seed, uniform=args.uniform, rescored=args.rescore
    )
