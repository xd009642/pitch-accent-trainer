"""Compare open mora decoding on the same audio, including overlong predictions."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
import multiprocessing
from pathlib import Path

from .acoustics import decode, trim
from .evaluate import edit_distance, validate_labels
from .local_model import decode_mora, features, load_mora_model, predict
from .reference import tokenize_mora


@lru_cache(maxsize=1)
def checkpoints(paths):
    # Keep the whole comparison resident in each worker. The app caches two models.
    return {str(path): load_mora_model(path) for path in paths}


def measure(row, root, models):
    reference = validate_labels(row)
    result = {"id": row["id"], "mora": len(reference)}
    audio = decode((root / row["audio"]).read_bytes())
    try:
        speech, _ = trim(audio)
    except ValueError as exc:
        result["error"] = str(exc)
        return result
    mel = features(speech)
    predictions = {}
    for model, (tokens, layers, language) in checkpoints(models).items():
        heard = decode_mora(predict(mel, layers), tokens, language)
        hypothesis = tokenize_mora(heard) if heard else []
        predictions[model] = dict(
            heard=heard, edits=edit_distance(reference, hypothesis)
        )
    result["predictions"] = predictions
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("models", nargs="+", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    score = partial(measure, root=args.manifest.parent, models=tuple(args.models))
    with (
        args.manifest.open(encoding="utf-8") as source,
        ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        for result in pool.map(score, map(json.loads, source), chunksize=12):
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
