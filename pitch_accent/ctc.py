"""Optional Japanese kana CTC recognition and forced alignment on CPU."""

from functools import lru_cache
from itertools import groupby
import json
from pathlib import Path

import numpy as np

from .acoustics import RATE, trim
from .reference import split_mora, to_hiragana

# XLSR's seven convolutional layers have a 320-sample stride and a
# 400-sample receptive field. The first logit is centered at sample 199.5.
STRIDE = 320 / RATE
FIRST_CENTER = 199.5 / RATE
# Relative logit gap corresponding to roughly 12:1 odds against the
# forced symbol even at its best frame. Revisit after real-model calibration.
UNSUPPORTED_TOKEN_GAP = 2.5
VOWEL_STRETCH = {
    **dict.fromkeys("あぁかがさざただなはばぱまやゃらわゎ", "あ"),
    **dict.fromkeys("いぃきぎしじちぢにひびぴみりゐ", "い"),
    **dict.fromkeys("うぅくぐすずつづぬふぶぷむゆゅるゔ", "う"),
    **dict.fromkeys("えぇけげせぜてでねへべぺめれゑ", "えい"),
    **dict.fromkeys("おぉこごそぞとどのほぼぽもよょろを", "おう"),
}


def viterbi(logits, ids, blank):
    frames = len(logits)
    states = np.full(2 * len(ids) + 1, blank, dtype=int)
    states[1::2] = ids
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    score = np.full(len(states), -np.inf)
    score[0] = 0
    trace = np.empty((frames, len(states)), dtype=np.uint8)
    for i, frame in enumerate(logits):
        previous = np.stack(
            (score, np.r_[-np.inf, score[:-1]], np.r_[-np.inf, -np.inf, score[:-2]])
        )
        previous[2, ~skip] = -np.inf
        trace[i] = np.argmax(previous, axis=0)
        score = np.max(previous, axis=0) + frame[states]
    state = len(states) - 2 + int(score[-1] > score[-2])
    if not np.isfinite(score[state]):
        raise ValueError("Recording is too short to align the selected reading.")
    path = np.empty(frames, dtype=int)
    for i in range(frames - 1, -1, -1):
        path[i] = state
        state -= trace[i, state]
    starts = np.searchsorted(path, np.arange(1, len(states), 2))
    ends = np.searchsorted(path, np.arange(2, len(states), 2))
    return starts, ends


@lru_cache(maxsize=2)
def load(model_dir):
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise RuntimeError("Install onnxruntime to enable kana recognition.") from exc
    try:
        vocab = json.loads((model_dir / "vocab.json").read_text())
        if (
            not isinstance(vocab, dict)
            or not vocab
            or any(type(index) is not int or index < 0 for index in vocab.values())
            or len(set(vocab.values())) != len(vocab)
        ):
            raise ValueError(
                "vocab.json should map tokens to distinct non-negative integer IDs."
            )
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        network = ort.InferenceSession(
            str(model_dir / "w2v_ja.onnx"),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        return vocab, network
    except Exception as exc:
        raise RuntimeError(
            f"Could not load the Japanese CTC model in {model_dir}. {exc}"
        ) from exc


def spellings_match(requested, heard):
    if len(requested) != len(heard):
        return False

    prior = ""
    for expected, recognized in zip(requested, heard, strict=True):
        if expected != recognized:
            if "ー" not in (expected, recognized):
                return False
            alternate = recognized if expected == "ー" else expected
            if len(alternate) != 1 or alternate not in VOWEL_STRETCH.get(prior, ""):
                return False
        if not expected.endswith("ー"):
            prior = expected[-1]
    return True


def kana_spans(logits, vocabulary, reading, duration, offset=0):
    blank = vocabulary.get("[PAD]", vocabulary.get("<pad>"))
    if blank is None:
        raise ValueError("The CTC vocabulary needs a [PAD] or <pad> blank token.")
    tokens = {number: token for token, number in vocabulary.items()}

    def is_kana(token):
        return len(token) == 1 and ("ぁ" <= to_hiragana(token) <= "ゖ" or token == "ー")

    # CTC collapses repetitions before removing blanks.
    winners = logits.argmax(axis=1)
    recognized = [
        (tokens.get(token, ""), token)
        for token, _ in groupby(winners.tolist())
        if token != blank and is_kana(tokens.get(token, ""))
    ]
    heard = "".join(to_hiragana(token) for token, _ in recognized)
    if reading is None:
        if not heard:
            raise ValueError(
                "The recognizer did not find kana. Try a clearer recording."
            )
        mora = split_mora(heard)
        ids = [number for _, number in recognized]
        check_evidence = False
    else:
        mora = split_mora(reading)
        try:
            heard_mora = split_mora(heard)
        except ValueError:
            heard_mora = []
        check_evidence = not spellings_match(mora, heard_mora)
        if not check_evidence:
            ids = [number for _, number in recognized]
        else:
            valid = {
                to_hiragana(token): number
                for token, number in vocabulary.items()
                if is_kana(token)
            }
            try:
                ids = [valid[ch] for ch in "".join(mora)]
            except KeyError as exc:
                raise ValueError(
                    f"The CTC vocabulary has no {exc.args[0]} token. Try a kana reading override."
                ) from exc

    starts, ends = viterbi(logits, ids, blank)
    warning = None
    if check_evidence:
        best_per_frame = logits[np.arange(len(winners)), winners]
        for first, last, token in zip(starts, ends, ids, strict=True):
            gap = best_per_frame[first:last] - logits[first:last, token]
            if np.min(gap) > UNSUPPORTED_TOKEN_GAP:
                warning = "The recognition does not support this reading. Check the prompt and record again."
                break

    # CTC spikes mark emission positions. Put the boundary halfway between
    # neighboring spikes, leaving long blank runs unassigned.
    left = (starts - 0.5) * STRIDE + FIRST_CENTER
    right = (ends - 0.5) * STRIDE + FIRST_CENTER
    gaps = np.minimum((left[1:] - right[:-1]) / 2, 0.070)
    right[:-1] += gaps
    left[1:] -= gaps
    left[0] -= 0.070
    right[-1] += 0.070
    stops = np.cumsum([len(k) for k in mora])
    begins = np.r_[0, stops[:-1]]
    spans = np.column_stack((left[begins], right[stops - 1]))
    return mora, np.clip(spans, 0, duration) + offset, heard, warning


def recognize(audio, reading, model_dir):
    vocabulary, network = load(Path(model_dir).resolve())
    clipped, offset = trim(audio)
    if len(clipped) < RATE // 5:
        raise ValueError("Record a slightly longer sample for kana recognition.")
    normalized = (clipped - clipped.mean()) / np.sqrt(clipped.var() + 1e-7)
    try:
        (logits,) = network.run(
            ["logits"], {"input_values": normalized.astype(np.float32)[None, :]}
        )
    except Exception as exc:
        raise RuntimeError(
            f"The kana CTC model could not run on this audio. {exc}"
        ) from exc
    if (
        logits.ndim != 3
        or logits.shape[0] != 1
        or logits.shape[1] == 0
        or logits.shape[2] <= max(vocabulary.values())
        or not np.isfinite(logits).all()
    ):
        raise RuntimeError(
            "The kana CTC model returned incompatible logits. Check the model and vocabulary."
        )
    return kana_spans(logits[0], vocabulary, reading, len(clipped) / RATE, offset)
