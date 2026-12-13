"""Compare ReazonSpeech K2 v2 transcripts with unprompted ZIPA readings."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import gzip
import json
from pathlib import Path
import string

import numpy as np

from .acoustics import decode, trim
from .evaluate import edit_distance
from .local_model import mora_ids
from .long_vowels import spell
from .prepare_asr import pronunciation
from .reference import tokenize_mora
from .words import noun_readings
from .zipa_features import cpu_session, fbank
from .zipa_mora import (
    acoustics,
    decode_heads,
    practice_model,
    score,
    sequence_scores,
    speech_frames,
)

REAZON_DIR = Path("models/reazon-k2")
GRAPHS = tuple(
    f"{part}-epoch-99-avg-1.int8.onnx" for part in ("encoder", "decoder", "joiner")
)
DIGITS = str.maketrans("0123456789", "０１２３４５６７８９")
LETTERS = str.maketrans({c: chr(ord(c) + 0xFEE0) for c in string.ascii_letters})


def advance(paths, logits, width, ignored):
    """Advance a one-symbol-per-frame transducer, merging equal text prefixes."""
    logp = logits - logits.max(axis=1, keepdims=True)
    logp -= np.log(np.exp(logp).sum(axis=1, keepdims=True))
    updated = {}
    for (prefix, weight), row in zip(paths.items(), logp, strict=True):
        for symbol in np.argpartition(row, -width)[-width:]:
            key = prefix if symbol in ignored else prefix + (int(symbol),)
            updated[key] = np.logaddexp(updated.get(key, -np.inf), weight + row[symbol])
    best = sorted(updated, key=updated.get, reverse=True)[:width]
    return {key: updated[key] for key in best}


class Transducer:
    def __init__(self, directory):
        self.tokens = {}
        for line in (directory / "tokens.txt").read_text(encoding="utf-8").splitlines():
            symbol, index = line.rsplit("\t", 1)
            self.tokens[int(index)] = symbol
        if self.tokens[0] != "<blk>":
            raise ValueError(
                "Expected ReazonSpeech K2 v2 vocabulary with blank ID zero."
            )
        self.ignored = {
            i for i, s in self.tokens.items() if s in {"<blk>", "<unk>", "<sos/eos>"}
        }
        self.encoder, self.decoder, self.joiner = (
            cpu_session(directory / name) for name in GRAPHS
        )
        meta = self.decoder.get_modelmeta().custom_metadata_map
        self.context = int(meta["context_size"])
        self.history = self.decoder.get_inputs()[0].name
        self.inputs = [i.name for i in self.joiner.get_inputs()]

    def encode(self, audio):
        features = fbank(audio)
        x, lengths = self.encoder.get_inputs()
        dtype = {"tensor(int32)": np.int32, "tensor(int64)": np.int64}[lengths.type]
        frames, size = self.encoder.run(
            None,
            {
                x.name: features[None],
                lengths.name: np.array([len(features)], dtype=dtype),
            },
        )
        return frames[0, : size[0]]

    def hypotheses(self, frames, width):
        # The prediction network sees a left-padded blank before the first symbol.
        initial = (-1,) * (self.context - 1) + (0,)
        paths = {initial: 0.0}

        @lru_cache(maxsize=128)
        def predict(history):
            return self.decoder.run(
                None, {self.history: np.array([history], dtype=np.int64)}
            )[0]

        for frame in frames:
            state = np.concatenate([predict(p[-self.context :]) for p in paths])
            acoustic = np.repeat(frame[None], len(state), axis=0)
            (logits,) = self.joiner.run(
                None, dict(zip(self.inputs, (acoustic, state), strict=True))
            )
            paths = advance(paths, logits, width, self.ignored)
        return [
            ("".join(self.tokens[k] for k in path[self.context :]), float(weight))
            for path, weight in paths.items()
        ]

    def transcribe(self, frames, width):
        return self.hypotheses(frames, width)[0][0]


def _candidate_reading(text):
    text = text.translate(DIGITS)
    kana, _ = pronunciation(text, allow_long=True)
    # IPADIC has pronunciations for full-width letters and some acronyms.
    if kana is None:
        wide = text.translate(LETTERS)
        if wide != text:
            kana, _ = pronunciation(wide, allow_long=True)
    return kana


def _reading_weights(hypotheses):
    """Pool homophones before applying any acoustic score to a reading."""
    candidates = {}
    for text, weight in hypotheses:
        kana = _candidate_reading(text)
        if kana:
            candidates[kana] = np.logaddexp(candidates.get(kana, -np.inf), weight)
    return candidates


def _select_reading(hypotheses, units, scores=None):
    candidates = _reading_weights(hypotheses)
    if len(candidates) < 2:
        return next(iter(candidates), None)
    readings = {kana: tokenize_mora(kana) for kana in candidates}
    # One log unit per mora edit was selected on FLEURS development audio.
    for kana, mora in readings.items():
        candidates[kana] -= edit_distance(units, mora)
    if scores is not None:
        logits, tokens, _ = scores
        # A custom head may lack tokens for one of the competing readings.
        if not set(tokens).issuperset(m for mora in readings.values() for m in mora):
            return max(candidates, key=candidates.get)
        paths = [mora_ids(mora, tokens) for mora in readings.values()]
        acoustic = sequence_scores(logits, paths)
        # When every path is impossible, keep the text and agreement scores.
        if np.isfinite(acoustic).any():
            for kana, weight in zip(candidates, acoustic, strict=True):
                candidates[kana] += 0.1 * weight
    return max(candidates, key=candidates.get)


def rerank(hypotheses, zipa):
    """Score agreement for benchmarks that only have cached ZIPA readings."""
    best = _select_reading(hypotheses, tokenize_mora(zipa) if zipa else [])
    return best or zipa, best is None


def disambiguate(text, default, logits, tokens, dictionary_dir=None):
    """Resolve a winning spelling without using the practice prompt or changing text."""
    if dictionary_dir is None:
        try:
            from unidic_lite import DICDIR
        except ImportError:
            return default
        dictionary_dir = DICDIR
    readings = noun_readings(text, dictionary_dir)
    if default not in readings or len(readings) < 2:
        return default
    names = []
    candidates = []
    for reading in readings:
        mora = tokenize_mora(reading)
        if all(k in tokens for k in mora):
            names.append(reading)
            candidates.append(mora_ids(mora, tokens))
    if default not in names or len(names) < 2:
        return default
    scores = sequence_scores(logits, candidates)
    if not np.isfinite(scores[names.index(default)]):
        return default
    runner_up, winner = scores.argsort()[-2:]
    # Shorter readings can win on clipped vowels alone. Require a clear
    # lead over every other pronunciation, including the original one.
    if scores[winner] > scores[runner_up] + 8 and np.any(
        logits[:, candidates[winner]] > logits[:, :1]
    ):
        return names[winner]
    return default


@lru_cache(maxsize=1)
def spelling_table(directory):
    with gzip.open(directory / "spelling.json.gz", "rt", encoding="utf-8") as stream:
        return json.load(stream)


def recognize_audio(model, audio, directory):
    """Run the two recognizers independently, without a baseline file or prompt."""
    speech, _ = trim(audio)
    session, primary, secondary, lm = practice_model(directory)
    frames = speech_frames(session, audio, speech)
    scores = acoustics(frames, primary)
    acoustic = decode_heads(frames, scores, lm, secondary)
    return combine(model, audio, spell(acoustic, spelling_table(directory)), scores)


@lru_cache(maxsize=1)
def load_transducer(directory):
    try:
        return Transducer(directory)
    except Exception as exc:
        raise RuntimeError(
            f"Could not load ReazonSpeech in {directory}. {exc}"
        ) from exc


def combine(model, audio, zipa, scores, dictionary_dir=None):
    # Wider search cost exact matches on short drills. Gate on independent
    # ZIPA mora so a typed prompt cannot steer the recognizer.
    units = tokenize_mora(zipa) if zipa else []
    sentence = len(units) > 6
    guesses = model.hypotheses(model.encode(audio), 12 if sentence else 4)
    kana = _select_reading(guesses, units, scores if sentence else None)
    # Only attach a lexical pitch target to a spelling of the winning reading.
    transcript = (
        None
        if kana is None
        else next(text for text, _ in guesses if _candidate_reading(text) == kana)
    )
    if transcript:
        logits, tokens, _ = scores
        kana = disambiguate(transcript, kana, logits, tokens, dictionary_dir)
    return dict(
        top_transcript=guesses[0][0],
        transcript=transcript,
        zipa=zipa,
        reading=kana or zipa,
        fallback=kana is None,
    )


def compare(row, text, baseline):
    # Apply exactly the corpus G2P to the ASR's words. Do not silently discard
    # utterances where there is no usable reading (e.g. English proper names).
    reading, reason = pronunciation(text.translate(DIGITS), allow_long=True)
    result = score(row, reading or "")
    fallback = baseline["dictionary"]
    hybrid = score(row, reading or fallback)
    if (
        result["mora"] != baseline["mora"]
        or score(row, fallback)["edits"] != baseline["dictionary_edits"]
    ):
        raise ValueError(f"Different references for {row['id']}")
    return dict(
        **result,
        text=text,
        fallback=reason,
        hybrid_edits=hybrid["edits"],
        zipa_edits=baseline["dictionary_edits"],
    )


def summarize(results):
    total = sum(r["mora"] for r in results)
    summary = dict(
        clips=len(results),
        mora=total,
        fallbacks=sum(bool(r["fallback"]) for r in results),
    )
    columns = ["zipa_edits", "edits", "hybrid_edits"]
    if "reranked_edits" in results[0]:
        columns.append("reranked_edits")
        summary["reranked_fallbacks"] = sum(r["reranked_fallback"] for r in results)
    for name in columns:
        count = sum(r[name] for r in results)
        summary[name] = count
        summary[name + "_percent"] = round(100 * count / total, 3)
    return summary


def benchmark(model, manifest, baseline, output, widths, workers, *, rescore=False):
    with baseline.open(encoding="utf-8") as source:
        previous = {r["id"]: r for r in map(json.loads, source) if "error" not in r}
    with manifest.open(encoding="utf-8") as source:
        rows = [r for r in map(json.loads, source) if r["id"] in previous]
    if len(rows) != len(previous) or {r["id"] for r in rows} != previous.keys():
        raise ValueError("Expected exactly one recording per scored ZIPA clip.")

    def process(row):
        audio = decode((manifest.parent / row["audio"]).read_bytes())
        frames = model.encode(audio)
        base = previous[row["id"]]
        results = {}
        for width in widths:
            guesses = model.hypotheses(frames, width)
            result = compare(row, guesses[0][0], base)
            if rescore:
                heard, fallback = rerank(guesses, base["dictionary"])
                result.update(
                    reranked=heard,
                    reranked_fallback=fallback,
                    reranked_edits=score(row, heard)["edits"],
                )
            results[width] = result
        return results

    results = {w: [] for w in widths}
    with (
        output.open("x", encoding="utf-8") as stream,
        ThreadPoolExecutor(workers) as pool,
    ):
        for result in pool.map(process, rows):
            for width, row in result.items():
                print(
                    json.dumps(dict(width=width, **row), ensure_ascii=False),
                    file=stream,
                    flush=True,
                )
                results[width].append(row)
    for width, values in results.items():
        print(
            json.dumps(dict(output=str(output), width=width, **summarize(values))),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "input", type=Path, help="recording or a JSONL evaluation manifest"
    )
    parser.add_argument(
        "baseline",
        type=Path,
        nargs="?",
        help="Scored ZIPA pair JSONL for the same clips",
    )
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=5)
    parser.add_argument(
        "--rerank", action="store_true", help="combine homophones and rescore with ZIPA"
    )
    parser.add_argument("--widths", nargs="+", type=int, choices=range(1, 17))
    args = parser.parse_args()
    if args.input.suffix != ".jsonl":
        if args.baseline or args.output or args.widths or args.rerank:
            parser.error(
                "For a single recording, provide just the model directory and audio file."
            )
        result = recognize_audio(
            Transducer(args.model),
            decode(args.input.read_bytes()),
            Path("models/context"),
        )
        print(json.dumps(result, ensure_ascii=False))
        return
    if not args.baseline or not args.output:
        parser.error("A JSONL benchmark requires the ZIPA baseline and an output path.")
    benchmark(
        Transducer(args.model),
        args.input,
        args.baseline,
        args.output,
        args.widths or [1, 4],
        args.workers,
        rescore=args.rerank,
    )


if __name__ == "__main__":
    main()
