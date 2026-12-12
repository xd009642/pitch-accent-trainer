"""Generate a local audio cue for a high/low practice target."""

import io
import wave

import numpy as np

from .acoustics import RATE
from .analysis import resolve_prompt, targets
from .reference import split_mora

MORA_SECONDS = 0.22
LOW_HZ = 144
HIGH_HZ = LOW_HZ * 2 ** (4 / 12)


def pitch_plan(*, prompt="", reading="", target="", dictionary_dir=None):
    """Resolve the same mora, levels and phrase breaks for the chart and tones."""
    reading, target, dictionary_reading, choices, _ = resolve_prompt(
        prompt, reading, target, dictionary_dir
    )
    if not reading:
        raise ValueError("Choose a word or enter a kana reading for the pitch guide.")
    mora = split_mora(reading)
    target, source, choices, phrases = targets(
        prompt, mora, target, dictionary_reading, choices
    )
    if not target:
        if choices:
            raise ValueError(
                "Choose a target pattern from " + " or ".join(choices) + "."
            )
        raise ValueError(
            "No matching pitch target. Check the reading or enter an H/L pattern."
        )
    return dict(mora=mora, target=target, target_source=source, phrases=phrases)


def pitch_guide(*, prompt="", reading="", target="", dictionary_dir=None):
    plan = pitch_plan(
        prompt=prompt, reading=reading, target=target, dictionary_dir=dictionary_dir
    )
    samples = round(MORA_SECONDS * RATE)
    time = np.arange(samples) / RATE
    # A small gap marks each beat. Fade both edges to avoid click transients.
    envelope = np.minimum(time / 0.025, (MORA_SECONDS - 0.04 - time) / 0.045)
    envelope = np.clip(envelope, 0, 1) ** 2
    tones = {"L": LOW_HZ, "H": HIGH_HZ}
    waves = []
    breaks = {phrase["offset"] for phrase in plan["phrases"][1:]}
    for i, (kana, level) in enumerate(zip(plan["mora"], plan["target"], strict=True)):
        if i in breaks:
            waves.append(np.zeros(round(0.12 * RATE), dtype="<i2"))
        if kana == "っ":
            waves.append(np.zeros(samples, dtype="<i2"))
        else:
            phase = 2 * np.pi * tones[level] * time
            signal = envelope * (0.17 * np.sin(phase) + 0.04 * np.sin(2 * phase))
            waves.append(np.rint(signal * 32767).astype("<i2"))

    output = io.BytesIO()
    with wave.open(output, "wb") as audio:
        audio.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        audio.writeframes(np.concatenate(waves).tobytes())
    return output.getvalue()
