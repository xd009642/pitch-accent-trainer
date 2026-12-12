"""Prepare an offline pronunciation study and compare returned listener ratings."""

import argparse
from base64 import b64encode
import json
from pathlib import Path
from secrets import SystemRandom, token_hex
from statistics import mean, correlation

from .acoustics import RATE, decode, pcm_wav


def predictions(result):
    support = [
        m["pronunciation"]["score"]
        for m in result["mora"]
        if m["pronunciation"] and m["pronunciation"]["score"] is not None
    ]
    matched = [x["match"] for x in result["feedback"] if x["match"] is not None]
    return dict(
        prompt=result["prompt"],
        method=result["method"],
        warning=result["alignment_warning"],
        mora=len(result["mora"]),
        graded=len(support),
        mean_support=mean(support) if support else None,
        pitch_pairs=len(matched),
        pitch_match=mean(matched) if matched else None,
    )


def archived_take(folder):
    revisions = sorted(folder.glob("*.json"))
    if not revisions:
        raise ValueError(f"No analysis for {folder}")
    latest = json.loads(revisions[-1].read_text(encoding="utf-8"))
    if "error" in latest:
        raise ValueError(f"Check the latest analysis for {folder}")
    return folder.name, folder / "audio.wav", latest["analysis"]


def prepare(folder, takes):
    study = token_hex(12)
    key = {}
    sounds = []
    seen = set()
    for name, path, result in takes:
        if name in seen:
            raise ValueError(f"Repeated take {name}")
        seen.add(name)
        clip = token_hex(8)
        key[clip] = dict(take=name, **predictions(result))
        # Strip all source metadata. Only anonymous IDs and sound leave the key.
        wav = pcm_wav(decode(path.read_bytes()), RATE)
        sounds.append([clip, b64encode(wav).decode("ascii")])
    if not sounds:
        raise ValueError("Select at least one take.")
    SystemRandom().shuffle(sounds)
    template = Path(__file__).with_name("static").joinpath("listen.html")
    page = template.read_text(encoding="utf-8").replace(
        "__STUDY__", json.dumps(dict(study=study, sounds=sounds))
    )
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    (folder / "private.json").write_text(
        json.dumps(dict(study=study, clips=key), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (folder / "listen.html").write_text(page, encoding="utf-8")


def ranks(values):
    # Averaging tied ranks matters for short clips with many scores of 100.
    groups = {}
    for rank, value in enumerate(sorted(values), 1):
        groups.setdefault(value, []).append(rank)
    return [mean(groups[x]) for x in values]


def association(rows, metric):
    pairs = [
        (row["mos"], row[metric])
        for row in rows
        if row["mos"] is not None and row[metric] is not None
    ]
    rho = None
    if len(pairs) >= 3:
        human, model = zip(*pairs)
        if len(set(human)) > 1 and len(set(model)) > 1:
            rho = correlation(ranks(human), ranks(model))
    return dict(paired_clips=len(pairs), spearman=rho)


def report(key, responses):
    clips = key["clips"]
    votes = {clip: [] for clip in clips}
    listeners = set()
    for response in responses:
        if (
            response["study"] != key["study"]
            or response["ratings"].keys() != clips.keys()
        ):
            raise ValueError("Incomplete response or wrong study.")
        listener = response["listener"]
        if not listener or listener in listeners:
            raise ValueError("Missing or duplicate listener code.")
        listeners.add(listener)
        for clip, answer in response["ratings"].items():
            score = answer["score"]
            if score is not None and (type(score) is not int or not 1 <= score <= 5):
                raise ValueError("Ratings must be 1–5 or null for a skipped clip.")
            votes[clip].append(answer)
    rows = []
    for clip, item in clips.items():
        scores = [a["score"] for a in votes[clip] if a["score"] is not None]
        rows.append(
            dict(
                **item,
                clip=clip,
                n=len(scores),
                mos=mean(scores) if scores else None,
                scores=scores,
                notes=[a["note"] for a in votes[clip] if a.get("note")],
            )
        )
    return dict(
        listeners=len(listeners),
        comparisons={k: association(rows, k) for k in ("mean_support", "pitch_match")},
        clips=rows,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name, label in (("prepare", "takes"), ("report", "responses")):
        task = commands.add_parser(name)
        task.add_argument("study", type=Path)
        task.add_argument(label, type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if args.action == "prepare":
            prepare(args.study, map(archived_take, args.takes))
            print(
                f"Listener page at {args.study / 'listen.html'}. Keep private.json local."
            )
        else:
            key = json.loads((args.study / "private.json").read_text(encoding="utf-8"))
            result = report(
                key, (json.loads(p.read_text(encoding="utf-8")) for p in args.responses)
            )
            print(json.dumps(result, indent=2, ensure_ascii=False))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
