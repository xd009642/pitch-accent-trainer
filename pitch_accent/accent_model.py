"""Experimental pitch classifier for a single aligned Japanese phrase."""

from functools import lru_cache
import pickle
import numpy as np
import torch
from torch import nn

from .acoustics import contour
from .words import accent_pattern

MAX_MORA = 9
SCREEN_SCORE = 0.9


def inputs(rows):
    """Four relative pitch bins per mora, voicing mask, duration and phrase boundaries."""
    x = np.zeros((len(rows), MAX_MORA, 12), dtype=np.float32)
    for i, row in enumerate(rows):
        hz = np.asarray(row["bins"], dtype=float)
        n = len(hz)
        if not 2 <= n <= MAX_MORA or hz.shape != (n, 4):
            raise ValueError(
                f"Expected 2–9 mora and four pitch bins per mora for {row['id']}."
            )
        voiced = np.isfinite(hz)
        if voiced.any():
            pitches = hz[voiced]
            x[i, :n, :4][voiced] = np.clip(
                4 * np.log2(pitches / np.median(pitches)), -3, 3
            )
        x[i, :n, 4:8] = voiced
        x[i, :n, 8] = np.log(np.asarray(row["durations"]) / 0.12)
        x[i, 0, 9] = 1
        x[i, n - 1, 10] = 1
        x[i, :n, 11] = 1
    return torch.from_numpy(x)


class AccentNet(nn.Module):
    """One logit per possible internal drop plus one for no internal drop."""

    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(12, 48, 3, padding=1),
            nn.ReLU(),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Conv1d(48, 48, 3, padding=1),
            nn.ReLU(),
        )
        self.after = nn.Conv1d(48, 1, 1)
        self.none = nn.Linear(48, 1)

    def forward(self, x):
        mask = x[:, :, 11]
        hidden = self.layers(x.transpose(1, 2))
        mean = (hidden * mask[:, None, :]).sum(2) / mask.sum(1, keepdim=True)
        # For n mora there are n-1 interior boundaries. A boundary exists
        # only if the following mora is present.
        after = self.after(hidden)[:, 0, :-1].masked_fill(mask[:, 1:] == 0, -torch.inf)
        return torch.cat([self.none(mean), after], dim=1)


@torch.no_grad()
def predictions(model, x):
    scores, positions = model(x).softmax(dim=1).max(dim=1)
    return positions.tolist(), scores.tolist()


@lru_cache(maxsize=2)
def load_accent_model(path):
    model = AccentNet()
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(weights)
    except (
        OSError,
        RuntimeError,
        EOFError,
        ValueError,
        TypeError,
        pickle.UnpicklingError,
    ) as error:
        raise RuntimeError(
            f"Could not load the accent model at {path}. {error}"
        ) from error
    return model.eval()


def interpret_drop(drop, score, count, particle):
    """No internal fall leaves flat and final indistinguishable without the particle."""
    if score < SCREEN_SCORE:
        return None
    candidates = [0, count] if drop == 0 and not particle else [drop]
    return {
        "levels": accent_pattern(count, drop),
        "candidates": candidates,
        "model": "JSUT phrase CNN",
        "score": round(score, 6),
    }


def classify_accent(path, times, f0, spans, pitches, particle):
    count = len(pitches)
    if not 2 <= count <= MAX_MORA or count - int(particle) > 8:
        return None
    if sum(p is not None for p in pitches) < 2 or (particle and pitches[-1] is None):
        return None
    if any(end - start < 0.035 for start, end in spans):
        return None
    row = contour(times, f0, spans, pitches)
    positions, scores = predictions(load_accent_model(path), inputs([row]))
    return interpret_drop(positions[0], scores[0], count, particle)
