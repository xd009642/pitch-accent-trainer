"""Estimate a single Tokyo accent pattern from measured mora pitch."""

import numpy as np

from .words import accent_pattern


def estimate_accent(pitches, *, particle=False):
    """Fit the word's possible two-level contours and abstain on a close fit."""
    word_length = len(pitches) - int(particle)
    if not 1 <= word_length <= 8:
        return None
    voiced = np.array([pitch is not None for pitch in pitches])
    if voiced.sum() < 2 or voiced.mean() < 2 / 3:
        return None

    # A candidate describes the full take, but only its measured mora may
    # provide evidence. Identical shapes can correspond to multiple accents.
    shapes = {}
    for accent in range(word_length + 1):
        levels = accent_pattern(len(pitches), accent)
        shapes.setdefault(levels, []).append(accent)

    measured = 12 * np.log2([pitch for pitch in pitches if pitch is not None])
    fits = []
    for levels in shapes:
        high = (np.array(list(levels)) == "H")[voiced]
        if high.all() or not high.any():
            continue
        high_mean = measured[high].mean()
        low_mean = measured[~high].mean()
        # Small differences can come from microprosody or measurement error.
        if high_mean - low_mean < 1.5:
            continue
        error = measured - np.where(high, high_mean, low_mean)
        rms_error = float(np.sqrt(np.mean(error**2)))
        fits.append((rms_error, levels))

    if not fits:
        return None
    fits.sort()
    error, levels = fits[0]
    if error > 1.0 or (len(fits) > 1 and fits[1][0] - error < 0.45):
        return None
    return {"levels": levels, "candidates": shapes[levels]}
