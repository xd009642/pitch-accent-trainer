"""Optional offline F0 estimators on the same timeline as the practice tracker."""

import numpy as np

from pitch_accent.acoustics import HOP, RATE, STEP, pitch_track, praat_pitch as praat

__all__ = ["crepe", "edges", "praat", "world"]


def world(audio):
    import pyworld

    signal = audio.astype(np.float64)
    f0, times = pyworld.dio(
        signal, RATE, f0_floor=65, f0_ceil=450, frame_period=1000 * STEP
    )
    # Match exact floating-point timestamps at half-open mora boundaries.
    return np.arange(len(f0)) * STEP, pyworld.stonemask(signal, f0, times, RATE)


def crepe_frames(audio, model="tiny"):
    import torch
    import torchcrepe

    # Decode the complete utterance so a batch boundary cannot reset Viterbi.
    with torch.inference_mode():
        frames = torchcrepe.preprocess(
            torch.tensor(audio, dtype=torch.float32)[None],
            RATE,
            HOP,
            batch_size=128 if model == "tiny" else 32,
        )
        probabilities = torch.cat([torchcrepe.infer(batch, model) for batch in frames])
        pitch, periodicity = torchcrepe.postprocess(
            probabilities.T[None], 65, 450, return_periodicity=True
        )
    return pitch[0].numpy(), periodicity[0].numpy()


def crepe(audio):
    hz, confidence = crepe_frames(audio)
    return np.arange(len(hz)) * STEP, np.where(confidence >= 0.50, hz, 0.0)


def edges(audio):
    return pitch_track(audio, praat=True)
