"""Small CPU acoustic model for Japanese mora recognition."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from .acoustics import RATE, trim
from .ctc import viterbi
from .reference import split_mora

BANDS = 48
WIDTH = 96
BLOCKS = 5
STRIDE = 0.020


@lru_cache(maxsize=4)
def filterbank(rate):
    # Fixed physical frequency range across corpus FLACs and 16 kHz microphone audio.
    edges = 700 * np.expm1(
        np.linspace(np.log1p(60 / 700), np.log1p(7500 / 700), BANDS + 2)
    )
    freqs = np.fft.rfftfreq(1024, 1 / rate)
    up = (freqs - edges[:-2, None]) / (edges[1:-1] - edges[:-2])[:, None]
    down = (edges[2:, None] - freqs) / (edges[2:] - edges[1:-1])[:, None]
    return np.maximum(0, np.minimum(up, down)).T.astype(np.float32)


def features(audio, rate=RATE):
    width = 2 * round(rate * 0.015)
    frames = sliding_window_view(np.pad(audio, width // 2), width)[:: round(rate / 100)]
    power = (
        np.abs(np.fft.rfft(frames * np.hanning(width).astype(np.float32), n=1024)) ** 2
    )
    energies = power @ filterbank(rate)
    mel = np.log(np.maximum(energies, max(1e-10, energies.max() * 1e-8)))
    return (mel - mel.mean(axis=0)) / np.maximum(mel.std(axis=0), 0.5)


@lru_cache(maxsize=2)
def load_mora_model(path, *, bands=BANDS):
    try:
        with np.load(path, allow_pickle=False) as archive:
            tokens = archive["tokens"].tolist()
            language = archive["language"]
            # Existing checkpoints predate configurable residual networks.
            width, blocks = WIDTH, BLOCKS
            if "architecture" in archive:
                shape = archive["architecture"]
                if shape.shape != (2,) or shape.dtype.kind not in "iu":
                    raise ValueError("Invalid mora architecture.")
                width, blocks = shape.tolist()
                if min(width, blocks) < 1:
                    raise ValueError("Invalid mora architecture.")
            if sum(k.startswith("w") for k in archive.files) != 2 * blocks + 2:
                raise ValueError("Incompatible convolution count.")
            layers = [
                (archive[f"w{i}"], archive[f"b{i}"]) for i in range(2 * blocks + 2)
            ]
        if (
            not isinstance(tokens, list)
            or not tokens
            or tokens[0] != ""
            or not all(isinstance(k, str) for k in tokens)
            or len(set(tokens)) != len(tokens)
        ):
            raise ValueError("Invalid mora vocabulary.")
        for (weight, bias), size in zip(
            layers,
            [(bands * 5, width)]
            + [(width * 3, width)] * (2 * blocks)
            + [(width, len(tokens))],
            strict=True,
        ):
            if weight.shape != size or bias.shape != (size[1],):
                raise ValueError("Incompatible convolution weights.")
        if language.shape != (len(tokens),) * 3 or not np.isfinite(language).all():
            raise ValueError("Incompatible language scores.")
        return tokens, layers, language
    except (OSError, ValueError, KeyError, TypeError, EOFError, BadZipFile) as exc:
        raise RuntimeError(f"Could not load the mora model in {path}. {exc}") from exc


def convolve(x, layer, width=3, stride=1, *, dilation=1):
    w, b = layer
    radius = (width // 2) * dilation
    padded = np.pad(x, ((radius, radius), (0, 0)))
    windows = sliding_window_view(padded, 2 * radius + 1, axis=0)[
        ::stride, :, ::dilation
    ]
    return windows.reshape(len(windows), -1) @ w + b


def predict(mel, layers, *, stride=2, dilations=None):
    x = np.maximum(convolve(mel, layers[0], 5, stride), 0)
    blocks = range(1, len(layers) - 1, 2)
    if dilations is None:
        dilations = [1] * len(blocks)
    for i, dilation in zip(blocks, dilations, strict=True):
        hidden = np.maximum(convolve(x, layers[i], dilation=dilation), 0)
        x = np.maximum(x + convolve(hidden, layers[i + 1], dilation=dilation), 0)
    w, b = layers[-1]
    return x @ w + b


def mora_paths(logits, tokens, language, *, recurrent=None):
    """Return the final beam of CTC paths with optional recurrent scoring."""
    # The last frame label distinguishes a repeated frame from a new mora
    # after a blank. Only new mora incur a language score and insertion bonus.
    paths = {((), 0): 0.0}
    beam, cutoff = (8, -7) if recurrent is None else (10, -8)
    for frame in logits - logits.max(axis=1, keepdims=True):
        candidates = (np.flatnonzero(frame[1:] > cutoff) + 1).tolist()
        if not candidates and all(last == 0 for _, last in paths):
            continue
        if recurrent is not None and candidates:
            recurrent.extend(paths)
        updated = {}
        for (prefix, last), score in paths.items():
            blank = (prefix, 0)
            updated[blank] = max(updated.get(blank, -np.inf), score + frame[0])
            for token in candidates:
                value = score + frame[token]
                if token == last:
                    key = (prefix, last)
                else:
                    if not prefix and tokens[token] in {"ー", "っ"}:
                        continue
                    if prefix and tokens[token] == "っ" and prefix[-1] == token:
                        continue
                    if recurrent is None:
                        prior = language[((0, 0) + prefix)[-2:]]
                        value += 0.5 * (prior[token] + 4.5)
                    else:
                        value += recurrent.scores[prefix][token]
                    key = (prefix + (token,), token)
                updated[key] = max(updated.get(key, -np.inf), value)
        paths = dict(sorted(updated.items(), key=lambda pair: -pair[1])[:beam])
    if recurrent is not None:
        recurrent.extend(paths)
        for key in paths:
            paths[key] += recurrent.scores[key[0]][0]
    return paths


def decode_mora(logits, tokens, language, *, recurrent=None):
    paths = mora_paths(logits, tokens, language, recurrent=recurrent)
    best, _ = max(paths, key=paths.get)
    return "".join(tokens[k] for k in best)


MAX_GAP = 3.5
MISMATCH = "The audio and the reading disagree. Check the prompt and record again."


@dataclass
class MoraPath:
    starts: np.ndarray
    ends: np.ndarray
    gap: float
    extra: float
    token_gaps: np.ndarray
    uncertain: set[int]

    def intervals(self, duration, frame_origin):
        starts, ends = self.starts, self.ends
        # Map emissions into real audio before clipping away any encoder padding.
        # Leave the middle of long blank runs available for pauses.
        left = (starts - 0.5) * STRIDE + frame_origin
        right = (ends - 0.5) * STRIDE + frame_origin
        gaps = np.minimum((left[1:] - right[:-1]) / 2, 0.090)
        right[:-1] += gaps
        left[1:] -= gaps
        left[0] -= 0.090
        right[-1] += 0.090
        spans = np.column_stack((left, right))
        return np.clip(spans, 0, duration)


def mora_ids(mora, tokens):
    vocabulary = {k: i for i, k in enumerate(tokens)}
    try:
        return [vocabulary[k] for k in mora]
    except KeyError as exc:
        raise ValueError(
            f"No {exc.args[0]} token in the mora model. Try a phonetic reading."
        ) from exc


def forced_path(logits, ids):
    starts, ends = viterbi(logits, ids, 0)
    # Compare complete paths. Forcing a short prompt over extra words replaces
    # their emissions with blanks, even when every requested token was present.
    forced = np.zeros(len(logits), dtype=int)
    for start, end, token in zip(starts, ends, ids, strict=True):
        forced[start:end] = token
    selected = logits[np.arange(len(logits)), forced]
    gaps = logits.max(axis=1) - selected
    # A competing label can still locate a sound. Only mark a beat missing
    # when every forced frame strongly favors blank over the requested label.
    blank = (logits.argmax(axis=1) == 0) & (gaps > MAX_GAP)
    runs = list(zip(starts, ends, strict=True))
    return MoraPath(
        starts,
        ends,
        gaps.sum() / len(ids),
        gaps[forced == 0].sum() / len(ids),
        np.array([gaps[a:b].min() for a, b in runs]),
        {i for i, (a, b) in enumerate(runs) if blank[a:b].all()},
    )


def mora_spans(
    logits, tokens, language, reading, duration, offset=0, *, heard=None, frame_origin=0
):
    """Align one CTC emission per mora. A yōon is already a single token."""
    if heard is None:
        heard = decode_mora(logits, tokens, language)
    if reading is None and not heard:
        raise ValueError("No mora were recognized. Try a clearer recording.")
    mora = split_mora(reading if reading is not None else heard)
    ids = mora_ids(mora, tokens)
    path = forced_path(logits, ids)
    warning = None
    if reading is None:
        # Even the winning path can be an unsupported guess on a new voice.
        # Check acoustic evidence independently of the language model.
        probability = np.exp(logits - logits.max(axis=1, keepdims=True))
        probability /= probability.sum(axis=1, keepdims=True)
        support = [
            probability[a:b, k].max()
            for a, b, k in zip(path.starts, path.ends, ids, strict=True)
        ]
        if np.mean(support) < 0.70:
            warning = "The guessed reading is uncertain. Edit the kana and analyze this take again."
    elif path.gap > MAX_GAP:
        warning = MISMATCH
    return mora, path.intervals(duration, frame_origin) + offset, heard, warning


def recognize_mora(audio, reading, path):
    tokens, layers, language = load_mora_model(Path(path).resolve())
    speech, offset = trim(audio)
    logits = predict(features(speech), layers)
    if not np.isfinite(logits).all():
        raise RuntimeError("The mora model produced invalid scores.")
    return mora_spans(logits, tokens, language, reading, len(speech) / RATE, offset)
