"""Mora-level reference distributions and synthetic error probes, offline only."""

import numpy as np

from .pronunciation_data import phrase_levels


def context(row, data):
    """Predict timing and pitch without giving the model the answer from forced labels."""
    spans = data["spans"]
    duration = np.maximum(0.02, spans[:, 1] - spans[:, 0])
    typical = np.median(duration)
    register = data["median"]
    pitch = 12 * np.log2(data["hz"] / register)
    pattern = phrase_levels(row)
    position = np.concatenate([np.arange(p["mora_count"]) for p in row["phrases"]])
    initial = position == 0
    final = np.r_[initial[1:], True]
    high = np.array([k == "H" for k in pattern])
    previous = np.r_[False, high[:-1]]
    following = np.r_[high[1:], False]
    change = np.diff(pitch, prepend=np.nan)
    change[initial] = np.nan
    features = np.column_stack(
        [
            np.ones(len(spans)),
            np.full(len(spans), np.log(typical / 0.12)),
            np.full(len(spans), np.log2(register / 160)),
            initial,
            final,
            position == 1,
            np.minimum(position / 6, 1),
            high,
            high & ~previous & ~initial,
            ~high & previous & ~initial,
            high & ~following & ~final,
            np.arange(len(spans)) == 0,
            np.arange(len(spans)) == len(spans) - 1,
        ]
    )
    # A closure or long vowel can lose its own CTC frames to either neighbor.
    # Model joint durations as well as the individual time interval.
    targets = np.column_stack(
        [
            np.log(duration),
            np.log(duration + np.r_[duration[0], duration[:-1]]),
            np.log(duration + np.r_[duration[1:], duration[-1]]),
            pitch,
            change,
        ]
    )
    return features, targets


def normalized(array):
    return array / np.maximum(np.linalg.norm(array, axis=1, keepdims=True), 1e-8)


def fit_reference(examples, tokens):
    """Ridge regressions for timing and pitch plus a prototype for each sound."""
    xs, ys, units, vectors = [], [], [], []
    for row, data in examples:
        x, y = context(row, data)
        xs.append(x)
        ys.append(y)
        units.extend(tokens.index(m["kana"]) for m in row["mora"])
        vectors.append(normalized(data["vector"]))
    indicator = np.eye(len(tokens))[units]
    features = np.column_stack([np.vstack(xs), indicator])
    centers = normalized(indicator.T @ np.vstack(vectors))
    weights = []
    for y in np.vstack(ys).T:
        valid = np.isfinite(y)
        x = features[valid]
        weights.append(
            np.linalg.solve(x.T @ x + 5 * np.eye(x.shape[1]), x.T @ y[valid])
        )
    return dict(tokens=np.array(tokens), centers=centers, weights=np.array(weights).T)


def measures(row, data, reference):
    x, y = context(row, data)
    tokens = reference["tokens"].tolist()
    ids = [tokens.index(m["kana"]) for m in row["mora"]]
    pred = np.column_stack([x, np.eye(len(tokens))[ids]]) @ reference["weights"]
    duration, left, right, hz, delta = (y - pred).T
    similarities = normalized(data["vector"]) @ reference["centers"].T
    idx = np.arange(len(ids)), ids
    target = similarities[idx]
    similarities[idx] = -np.inf
    p = data["gop"].clip(1e-6, 1 - 1e-6)
    gop = np.log((1 - p) / p)
    return dict(
        gop=gop,
        distance=1 - target,
        margin=similarities.max(1) - target,
        short=-duration,
        left=-left,
        right=-right,
        pitch=np.abs(hz),
        movement=np.abs(delta),
        neighbor=np.maximum(np.r_[gop[0], gop[:-1]], np.r_[gop[1:], gop[-1]]),
    )


FEATURES = {
    "length": ("gop", "distance", "margin", "short", "left", "right", "neighbor"),
    "closure": ("gop", "distance", "margin", "short", "left", "right", "neighbor"),
    "consonant": ("gop", "distance", "margin"),
    "pitch": ("pitch", "movement"),
}


def fit_probe(x, y):
    """Regularized binary logistic model. Logits are rankings, not MOS values."""
    mean = np.nanmean(x, axis=0)
    scale = np.maximum(np.nanstd(x, axis=0), 1e-6)
    x = np.nan_to_num((x - mean) / scale)
    x = np.column_stack([np.ones(len(x)), x])
    w = np.zeros(x.shape[1])
    for _ in range(30):
        p = 1 / (1 + np.exp(-np.clip(x @ w, -40, 40)))
        hessian = x.T @ (x * (p * (1 - p))[:, None]) + np.eye(len(w)) * 2
        step = np.linalg.solve(hessian, x.T @ (p - y) + 2 * w)
        w -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return np.vstack([np.r_[0, mean], np.r_[1, scale], w])


def probe_scores(x, model):
    mean, scale, w = model
    features = np.nan_to_num((x - mean[1:]) / scale[1:])
    return features @ w[1:] + w[0]
