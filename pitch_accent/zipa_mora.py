"""Recognize Japanese mora with a frozen ZIPA encoder and a local CTC head."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import gzip
import json
from pathlib import Path

import numpy as np

from .acoustics import RATE, decode, trim
from .local_model import decode_mora, load_mora_model, mora_paths, mora_spans, predict
from .long_vowels import spell
from .mora_lm import PrefixScores, load_language
from .reference import split_mora, tokenize_mora
from .coaching import spoken_form, support
from .zipa_features import embeddings, encoder

PADDING = round(0.12 * RATE)
# Median boundary correction for the robust head on 277 JVS dev recordings.
TIMING_CORRECTION = 0.050


def speech_frames(session, audio, speech):
    # Keep weak consonants outside the VAD interval. Estimate gain on speech
    # alone so adding silence to a take does not change its amplification.
    gain = 0.08 / (np.sqrt(np.mean(speech**2)) + 1e-6)
    return embeddings(session, np.pad(audio * gain, PADDING))


@lru_cache(maxsize=2)
def load(directory):
    matrix = np.load(directory / "projection.npy")
    tokens, layers, language = load_mora_model(
        directory / "head.npz", bands=matrix.shape[1]
    )
    return matrix, tokens, layers, language


@lru_cache(maxsize=2)
def dilations(directory):
    path = directory / "dilations.npy"
    return np.load(path).tolist() if path.is_file() else None


def sequence_scores(logits, candidates):
    """Sum all CTC alignments in log space. Only differences between readings matter."""
    lengths = np.array(list(map(len, candidates)))
    size = 2 * lengths.max() + 1
    ids = np.zeros((len(candidates), size), dtype=int)
    for row, prefix in zip(ids, candidates, strict=True):
        row[1 : 2 * len(prefix) : 2] = prefix

    # Adjacent copies of the same token require an intervening blank.
    skip = (ids[:, 2:] != ids[:, :-2]) & (ids[:, 2:] != 0)
    cost = np.full(ids.shape, -np.inf)
    cost[:, 0] = 0
    for frame in logits:
        update = cost.copy()
        update[:, 1:] = np.logaddexp(update[:, 1:], cost[:, :-1])
        np.logaddexp(update[:, 2:], cost[:, :-2], out=update[:, 2:], where=skip)
        cost = update + frame[ids]
    idx = np.arange(len(lengths))
    final_symbol = np.where(lengths > 0, cost[idx, 2 * lengths - 1], -np.inf)
    return np.logaddexp(cost[idx, 2 * lengths], final_symbol)


def rescore(primary, secondary, tokens, prior, lm, *, shifted=None):
    """Score whole readings because emissions can move between heads and views."""
    pairs = [(primary, secondary)]
    if shifted is not None:
        pairs.append(shifted)
    candidates = {}
    for logits in (head for pair in pairs for head in pair):
        recurrent = PrefixScores(lm, prior)
        for seq, _ in mora_paths(logits, tokens, prior, recurrent=recurrent):
            if seq not in candidates:
                candidates[seq] = sum(
                    float(recurrent.scores[seq[:i]][k])
                    for i, k in enumerate(seq + (0,))
                )
    sequences = list(candidates)
    # Average the acoustic evidence so an extra view keeps the LM weight fixed.
    scores = sum(
        0.625 * sequence_scores(first, sequences)
        + 0.375 * sequence_scores(second, sequences)
        for first, second in pairs
    ) / len(pairs)
    scores += 0.7 * np.array(list(candidates.values()))
    best = sequences[scores.argmax()]
    return "".join(tokens[k] for k in best)


def acoustics(frames, directory):
    matrix, tokens, layers, language = load(directory)
    logits = predict(frames @ matrix, layers, stride=1, dilations=dilations(directory))
    return logits, tokens, language


def decode_heads(frames, primary, lm, secondary, *, shifted=None):
    logits, tokens, language = primary
    if secondary is not None:
        other, vocab, _ = acoustics(frames, secondary)
        if tokens != vocab:
            raise ValueError("Both heads must use the same mora vocabulary.")
        heard = rescore(logits, other, tokens, language, lm, shifted=shifted)
    else:
        recurrent = PrefixScores(lm, language) if lm is not None else None
        heard = decode_mora(logits, tokens, language, recurrent=recurrent)
    return heard


def recognize(
    frames, directory, *, lm=None, spelling=None, secondary=None, shifted_frames=None
):
    shifted = None
    if shifted_frames is not None:
        shifted = tuple(acoustics(shifted_frames, d)[0] for d in (directory, secondary))
    heard = decode_heads(
        frames, acoustics(frames, directory), lm, secondary, shifted=shifted
    )
    return spell(heard, spelling) if spelling is not None else heard


@lru_cache(maxsize=2)
def practice_model(directory):
    single = directory.name == "robust"
    root = directory.parent if single else directory
    primary = root / "robust"
    secondary = None if single else root / "fusion"
    try:
        session = encoder(root / "encoder.onnx")
        lm = load_language(root / "fusion/language.npz")
        _, tokens, layers, _ = load(primary)
        # A missing dilation file is valid for the original undilated heads.
        # The robust head would silently run with a different receptive field.
        factors = dilations(primary)
        if factors is None or 2 * len(factors) + 2 != len(layers):
            raise ValueError(
                "Expected one dilation per robust block in robust/dilations.npy."
            )
        if secondary and load(secondary)[1] != tokens:
            raise ValueError("Both heads must use the same mora vocabulary.")
    except ImportError as exc:
        raise RuntimeError(
            "Install the practice dependencies with python -m pip install '.[practice]'."
        ) from exc
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the ZIPA mora model in {root}. {exc}"
        ) from exc
    return session, primary, secondary, lm


@dataclass
class PracticeEvidence:
    transcript: str | None
    acoustic_reading: str
    scores: dict[int, tuple[float, str | None]]
    reductions: dict[int, str]


def short_utterance(seconds, heard, acoustic):
    # A short typed prompt must never make a longer recording eligible.
    return seconds <= 1.1 and all(
        not s or len(tokenize_mora(s)) <= 6 for s in (heard, acoustic)
    )


def _offset_logits(session, audio, primary):
    # The original pass supplies offset zero of the 20 ms emission step.
    for ms in (5, 10, 15):
        shifted = np.pad(audio, (ms * RATE // 1000, 0))
        try:
            speech, _ = trim(shifted)
        except ValueError:
            # Marginal speech can fail detection on a different frame grid.
            # Only the original recording determines whether the take is valid.
            continue
        frames = speech_frames(session, shifted, speech)
        yield acoustics(frames, primary)[0]


def recognize_practice(audio, reading, directory, reazon_dir=None):
    speech, _ = trim(audio)
    session, primary, secondary, lm = practice_model(directory)
    frames = speech_frames(session, audio, speech)
    scores = acoustics(frames, primary)
    # Decode independently of the prompt. Only the robust head supplies timings,
    # even when another head helps choose the recognized sequence.
    acoustic = decode_heads(frames, scores, lm, secondary)
    transcript = None
    heard = acoustic
    if reazon_dir:
        from .reazon import combine, load_transducer, spelling_table

        prediction = combine(
            load_transducer(reazon_dir),
            audio,
            spell(acoustic, spelling_table(directory)),
        )
        heard = prediction["reading"]
        if not prediction["fallback"]:
            transcript = prediction["transcript"]
            # The transducer can recover weak mora. Apply the same whole-path
            # disagreement check as for a supplied transcript, independent
            # of which individual sounds the language model corrected.
            if not reading and heard:
                reading = heard

    logits, tokens, _ = scores
    reduced = {}
    if reading:
        expected = split_mora(reading)
        if all(k in tokens for k in expected):
            spoken, anchors, reduced = spoken_form(expected, logits, tokens)
            reading = "".join(spoken)
    mora, spans, heard, warning = mora_spans(
        *scores,
        reading,
        len(audio) / RATE,
        heard=heard,
        frame_origin=TIMING_CORRECTION - PADDING / RATE,
    )
    evidence = {}
    if not warning:
        positions = anchors if reduced else range(len(mora))
        offsets = ()
        if short_utterance(len(speech) / RATE, heard, acoustic):
            offsets = _offset_logits(session, audio, primary)
        values = support(mora, tokens, logits, *offsets)
        evidence = dict(zip(positions, values, strict=True))
    if reduced:
        # Preserve dictionary indices. A collapsed beat has no audio to replay
        # and must never borrow its neighbor's pitch or count toward pace.
        mapped = np.zeros((len(expected), 2))
        mapped[anchors] = spans
        for i in range(1, len(mapped)):
            if not mapped[i, 1]:
                mapped[i] = mapped[i - 1, 1]
        mora, spans = expected, mapped
    return (
        mora,
        spans,
        heard,
        warning,
        PracticeEvidence(transcript, acoustic, evidence, reduced),
    )


def score(row, heard):
    from .evaluate import edit_distance, validate_labels

    reference = validate_labels(row)
    units = tokenize_mora(heard) if heard else []
    return dict(
        id=row["id"],
        mora=len(reference),
        heard=heard,
        edits=edit_distance(reference, units),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, help="head directory beside encoder.onnx")
    parser.add_argument(
        "input", type=Path, help="recording or a JSONL evaluation manifest"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--language", type=Path, help="add recurrent language scores")
    parser.add_argument(
        "--spelling",
        type=Path,
        help="estimate IPADIC long vowel spelling with a training text table",
    )
    parser.add_argument(
        "--rescore", type=Path, help="second acoustic head for rescoring whole readings"
    )
    parser.add_argument(
        "--shift", action="store_true", help="also score a second pass shifted by 10 ms"
    )
    args = parser.parse_args()
    if args.rescore and not args.language:
        parser.error("--rescore requires --language")
    if args.shift and not args.rescore:
        parser.error("--shift requires --rescore")
    session = encoder(args.model.parent / "encoder.onnx")
    load(args.model)
    lm = load_language(args.language) if args.language else None
    spelling = None
    if args.spelling:
        with gzip.open(args.spelling, "rt", encoding="utf-8") as stream:
            spelling = json.load(stream)

    def transcribe(audio, speech):
        frames = speech_frames(session, audio, speech)
        shifted = None
        if args.shift:
            shifted = speech_frames(session, np.pad(audio, (RATE // 100, 0)), speech)
        return recognize(
            frames,
            args.model,
            lm=lm,
            spelling=spelling,
            secondary=args.rescore,
            shifted_frames=shifted,
        )

    if args.input.suffix != ".jsonl":
        audio = decode(args.input.read_bytes())
        speech, _ = trim(audio)
        print(transcribe(audio, speech))
        return

    def evaluate(row):
        audio = decode((args.input.parent / row["audio"]).read_bytes())
        try:
            speech, _ = trim(audio)
        except ValueError as exc:
            return dict(id=row["id"], error=str(exc))
        return score(row, transcribe(audio, speech))

    with (
        args.input.open(encoding="utf-8") as source,
        ThreadPoolExecutor(args.workers) as pool,
    ):
        for row in pool.map(evaluate, map(json.loads, source)):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
