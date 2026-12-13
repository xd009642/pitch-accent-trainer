"""Prepare an offline pronunciation study and compare returned listener ratings."""

import argparse
import json
from base64 import b64encode
from collections import Counter
from pathlib import Path
from secrets import SystemRandom, token_hex
from statistics import correlation, mean

from .acoustics import RATE, decode, pcm_wav
from .coaching import equivalent
from .evaluate import edit_distance
from .frontend import offline_page
from .listening_sample import predictions, sample
from .prepare_asr import pronunciation
from .reference import tokenize_mora

DIMENSIONS = ("sounds", "pitch", "timing")


def archived_take(folder):
    revisions = sorted(folder.glob("*.json"))
    if not revisions:
        raise ValueError(f"No analysis for {folder}")
    latest = json.loads(revisions[-1].read_text(encoding="utf-8"))
    if "error" in latest:
        raise ValueError(f"Check the latest analysis for {folder}")
    return (
        folder.name,
        folder / "audio.wav",
        dict(latest["analysis"], native_speaker=latest.get("native_speaker")),
    )


def prepare(folder, takes):
    write_study(
        folder, ((name, path, predictions(result)) for name, path, result in takes)
    )


def write_study(folder, entries, *, sampling=None):
    study = token_hex(12)
    key = {}
    sounds = []
    seen = set()
    for name, path, item in entries:
        if name in seen:
            raise ValueError(f"Repeated take {name}")
        seen.add(name)
        clip = token_hex(8)
        key[clip] = dict(take=name, **item)
        # Strip all source metadata. Only anonymous IDs and sound leave the key.
        wav = pcm_wav(decode(path.read_bytes()), RATE)
        sounds.append([clip, b64encode(wav).decode("ascii")])
    if not sounds:
        raise ValueError("Select at least one take. Check the source directory.")
    SystemRandom().shuffle(sounds)
    page = offline_page("listen.html").replace(
        "__STUDY__",
        json.dumps(dict(study=study, sounds=sounds, detailed=sampling is not None)),
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    private = dict(study=study, clips=key)
    if sampling is not None:
        private["sampling"] = sampling
        (folder / "responses").mkdir()
    (folder / "private.json").write_text(
        json.dumps(private, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (folder / "listen.html").write_text(page, encoding="utf-8")
    return len(sounds)


def ranks(values):
    # Averaging tied ranks matters for short clips with many scores of 100.
    groups = {}
    for rank, value in enumerate(sorted(values), 1):
        groups.setdefault(value, []).append(rank)
    return [mean(groups[x]) for x in values]


def association(rows, metric, dimension=None):
    pairs = []
    for row in rows:
        mos = (row[dimension] if dimension else row)["mos"]
        if mos is not None and row[metric] is not None:
            pairs.append((mos, row[metric]))
    rho = None
    if len(pairs) >= 3:
        human, model = zip(*pairs)
        if len(set(human)) > 1 and len(set(model)) > 1:
            rho = correlation(ranks(human), ranks(model))
    return dict(paired_clips=len(pairs), spearman=rho)


def ratings(answers, field):
    scores = [a[field] for a in answers if a[field] is not None]
    if any(type(score) is not int or not 1 <= score <= 5 for score in scores):
        raise ValueError("Ratings must be 1–5 or null for a skipped clip.")
    return dict(n=len(scores), mos=mean(scores) if scores else None, scores=scores)


def transcription(text, reference):
    """Keep skips, unintelligible speech and unresolved spellings distinct."""
    if text is None:
        return dict(status="skip")
    if not isinstance(text, str):
        raise ValueError("Expected a transcription or null.")
    text = text.strip()
    if not text:
        return dict(status="unintelligible")
    if not reference:
        return dict(status="no_reference", text=text)
    heard, _ = pronunciation(text, allow_long=True)
    if heard is None:
        return dict(status="review", text=text)
    try:
        target = tokenize_mora(reference)
    except ValueError:
        # An invalid manually entered reading can itself cause an archived failure.
        return dict(status="no_reference", text=text)
    units = tokenize_mora(heard)
    if len(target) == len(units) and all(
        equivalent(a, b, target[i - 1] if i else None)
        for i, (a, b) in enumerate(zip(target, units, strict=True))
    ):
        return dict(status="match", text=text, reading=heard)
    return dict(
        status="review",
        text=text,
        reading=heard,
        mora_edits=edit_distance(target, units),
    )


def report(key, responses):
    clips = key["clips"]
    detailed = "sampling" in key
    required = {"score", "heard", *DIMENSIONS} if detailed else {"score"}
    listeners = {}
    for response in responses:
        if (
            response["study"] != key["study"]
            or response["ratings"].keys() != clips.keys()
        ):
            raise ValueError("Incomplete response or wrong study.")
        listener = response["listener"]
        if not listener or listener in listeners:
            raise ValueError("Missing or duplicate listener code.")
        for answer in response["ratings"].values():
            if not required.issubset(answer):
                raise ValueError("Missing answer. Use null for a skipped question.")
        listeners[listener] = response["ratings"]
    rows = []
    for clip, item in clips.items():
        by_listener = {name: ballot[clip] for name, ballot in listeners.items()}
        answers = by_listener.values()
        row = dict(
            **item,
            clip=clip,
            **ratings(answers, "score"),
            notes=[a["note"] for a in answers if a.get("note")],
        )
        if detailed:
            for field in DIMENSIONS:
                row[field] = ratings(answers, field)
            # Keep the association between an individual listener's reading
            # and ratings, including when that listener abstains on one scale.
            row["responses"] = [
                dict(
                    listener=listener,
                    transcription=transcription(a["heard"], item["reading"]),
                    **{field: a[field] for field in ("score", *DIMENSIONS)},
                    comments=a.get("comments", {}),
                )
                for listener, a in by_listener.items()
            ]
            row["transcription_counts"] = Counter(
                response["transcription"]["status"] for response in row["responses"]
            )
        rows.append(row)
    comparisons = {k: association(rows, k) for k in ("mean_support", "pitch_match")}
    if detailed:
        comparisons.update(
            sounds_vs_support=association(rows, "mean_support", "sounds"),
            pitch_vs_match=association(rows, "pitch_match", "pitch"),
            timing_vs_rate=association(rows, "articulation", "timing"),
        )
    result = dict(listeners=len(listeners), comparisons=comparisons, clips=rows)
    if detailed:
        result["listener_means"] = {
            listener: {
                field: ratings(answers.values(), field)["mos"]
                for field in ("score", *DIMENSIONS)
            }
            for listener, answers in listeners.items()
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, label in (("prepare", "takes"), ("report", "responses")):
        task = commands.add_parser(name)
        task.add_argument("study", type=Path)
        task.add_argument(label, type=Path, nargs="+" if name == "prepare" else "*")
    task = commands.add_parser(
        "sample", help="Build a blind, multi-pass round from recorded takes"
    )
    task.add_argument(
        "study",
        type=Path,
        nargs="?",
        default=Path("recordings/listening") / ("round-" + token_hex(4)),
    )
    task.add_argument(
        "--archive",
        type=Path,
        default=Path("recordings"),
        help="recordings root, practice archive or drill directory",
    )
    task.add_argument(
        "--count", type=int, default=8, help="maximum clips per listener (default 8)"
    )
    task.add_argument(
        "--seed", type=int, help="repeat a selection from an unchanged archive"
    )
    task.add_argument(
        "--uniform",
        action="store_true",
        help="sample takes uniformly instead of spreading them across prompts",
    )
    task.add_argument(
        "--rescore",
        action="store_true",
        help="run current practice models on the selected audio",
    )
    args = parser.parse_args()
    try:
        if args.action in ("prepare", "sample"):
            if args.action == "sample":
                entries, sampling = sample(args)
                count = write_study(args.study, entries, sampling=sampling)
                print(
                    f"Sampled {count} of {sampling['population']} recordings. Seed {sampling['seed']}."
                )
            else:
                prepare(args.study, map(archived_take, args.takes))
            print(
                f"Listener page at {args.study / 'listen.html'}. Keep private.json local."
            )
        else:
            key = json.loads((args.study / "private.json").read_text(encoding="utf-8"))
            paths = args.responses or sorted(
                (args.study / "responses").glob("ratings-*.json")
            )
            if not paths:
                raise ValueError(
                    "No ratings-*.json files in the study responses directory."
                )
            result = report(
                key, (json.loads(p.read_text(encoding="utf-8")) for p in paths)
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (
        OSError,
        RuntimeError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
