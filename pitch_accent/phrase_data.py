"""Measure phrase contours for JSUT and JVS accent experiments and Kokoro screening."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path
import sys

from .acoustics import contour, decode, mora_pitches, pitch_track
from .evaluate import validate_labels
from .local_model import load_mora_model, recognize_mora
from .prepare_jsut import jsut_split
from .prepare_jvs import speaker_split
from .review_kokoro import align_example


def jsut_phrases(row, model=None):
    if row["speaker"] != "JSUT" or row["split"] != jsut_split(row["reading"]):
        raise ValueError(f"Incorrect JSUT split or speaker for {row['id']}")
    return aligned_phrases(row, model, Path(row["audio"]))


def jvs_phrases(row, root, model=None):
    if row["split"] != speaker_split(row["speaker"]):
        raise ValueError(f"Incorrect JVS speaker split for {row['id']}")
    examples = aligned_phrases(row, model, root / row["audio"])
    for example in examples:
        # JVS contexts travel with the prompt. Individual performances
        # can differ, so preserve the weak label's provenance.
        example["template_drop"] = example.pop("internal_drop")
        example.update(
            speaker=row["speaker"], subset=row["subset"], prompt_id=row["prompt_id"]
        )
    return examples


def aligned_phrases(row, model, path):
    kana = validate_labels(row)
    audio = decode(path.read_bytes())
    if model is None:
        spans = [(m["start"], m["end"]) for m in row["mora"]]
    else:
        vocabulary, _, _ = load_mora_model(model.resolve())
        if set(kana).difference(vocabulary):
            print(f"{row['id']} outside CTC vocabulary", file=sys.stderr)
            return []
        _, spans, _, warning = recognize_mora(audio, row["reading"], model)
        if warning:
            print(f"{row['id']} failed CTC alignment check", file=sys.stderr)
            return []
    times, f0 = pitch_track(audio)
    pitches = mora_pitches(times, f0, spans, kana)
    examples = []
    for phrase in row["phrases"]:
        n = phrase["mora_count"]
        if not 2 <= n <= 9:
            continue
        start = phrase["mora_offset"]
        end = start + n
        accent = phrase["hts_accent"]
        if not 0 <= accent <= n or not 0 <= start < end <= len(kana):
            raise ValueError(f"Invalid phrase in {row['id']}")
        # HTS can encode an unaccented phrase as an accent on mora n.
        # Neither has a drop *within* the phrase.
        examples.append(
            dict(
                id=f"{row['id']}-{start}",
                split=row["split"],
                source_reading=row["reading"],
                reading="".join(kana[start:end]),
                internal_drop=accent if accent < n else 0,
                **contour(times, f0, spans[start:end], pitches[start:end]),
            )
        )
    return examples


def kokoro_phrase(row, model):
    aligned = align_example(row, model)
    if aligned is None:
        return []
    _, spans, _, times, f0, pitches = aligned
    return [
        dict(
            id=row["id"],
            reading=row["reading"],
            word=row["word"],
            dictionary_accents=row["dictionary_accents"],
            source_start=round(float(spans[0, 0]), 4),
            source_end=round(float(spans[-1, 1]), 4),
            **contour(times, f0, spans, pitches),
        )
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", choices=["jsut", "kokoro", "jvs"])
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument(
        "--mora-model",
        type=Path,
        help="override corpus timings on JSUT/JVS or choose the Kokoro aligner",
    )
    args = parser.parse_args()
    if args.corpus == "jsut":
        extract = partial(jsut_phrases, model=args.mora_model)
    elif args.corpus == "jvs":
        extract = partial(jvs_phrases, root=args.manifest.parent, model=args.mora_model)
    else:
        extract = partial(
            kokoro_phrase, model=args.mora_model or Path("models/mora.npz")
        )
    count = 0
    with (
        args.manifest.open(encoding="utf-8") as source,
        ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        for examples in pool.map(extract, map(json.loads, source), chunksize=12):
            for example in examples:
                print(json.dumps(example, ensure_ascii=False))
                count += 1
    print(f"Extracted {count} phrases.", file=sys.stderr)
    if not count:
        sys.exit(1)


if __name__ == "__main__":
    main()
