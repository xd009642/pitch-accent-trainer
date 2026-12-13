"""Timing and decoding checks for the optional offline pitch benchmarks."""

from importlib.util import find_spec
import unittest

import numpy as np

from benchmarks.f0_external import crepe_frames, praat, world
from pitch_accent.acoustics import HOP, RATE, STEP


def interrupted_tone(samples, hz):
    t = np.arange(samples) / RATE
    phase = 2 * np.pi * hz * t
    audio = 0.18 * (np.sin(phase) + 0.28 * np.sin(2 * phase))
    audio[(t < 0.34) | ((t > 0.76) & (t < 1.05)) | (t > 1.8)] = 0
    return audio.astype(np.float32)


class ExternalTrackerTests(unittest.TestCase):
    @unittest.skipUnless(find_spec("parselmouth"), "requires praat-parselmouth")
    def test_praat_preserves_frame_centers(self):
        """Starting Praat at zero would advance voicing into the previous mora."""
        import parselmouth

        for length, hz in [(32000, 112), (34670, 214)]:
            with self.subTest(length=length):
                audio = interrupted_tone(length, hz)
                times, f0 = praat(audio)
                source = parselmouth.Sound(audio, sampling_frequency=RATE).to_pitch_ac(
                    time_step=STEP, pitch_floor=65, pitch_ceiling=450
                )
                voiced = source.selected_array["frequency"] > 0
                np.testing.assert_allclose(
                    times[f0 > 0], source.xs()[voiced], atol=STEP / 2 + 1e-10, rtol=0
                )
                self.assertAlmostEqual(float(np.median(f0[f0 > 0])), hz, delta=1)

    @unittest.skipUnless(find_spec("pyworld"), "requires pyworld")
    def test_world_uses_the_app_grid_and_leaves_silence_unvoiced(self):
        """A half-open mora cut must include the same frame for every estimator."""
        audio = interrupted_tone(34670, 214)
        times, f0 = world(audio)
        np.testing.assert_array_equal(times, np.arange(1 + len(audio) // HOP) * STEP)
        self.assertFalse(f0[(times > 0.82) & (times < 1)].any())
        self.assertAlmostEqual(float(np.median(f0[f0 > 0])), 214, delta=1)

    @unittest.skipUnless(find_spec("torchcrepe"), "requires torchcrepe")
    def test_crepe_inference_batches_keep_one_pitch_path(self):
        """Batched inference must reproduce the library's complete utterance decode."""
        import torch
        import torchcrepe

        audio = interrupted_tone(32000, 112)
        # A register change near the batch boundary puts pressure on decoding.
        audio[20480:] = interrupted_tone(32000, 214)[20480:]
        state = np.random.get_state()
        try:
            np.random.seed(42)
            actual = crepe_frames(audio)
            np.random.seed(42)
            expected = torchcrepe.predict(
                torch.from_numpy(audio[None]),
                RATE,
                HOP,
                65,
                450,
                model="tiny",
                return_periodicity=True,
            )
        finally:
            np.random.set_state(state)
        for observed, reference in zip(actual, expected, strict=True):
            np.testing.assert_allclose(observed, reference[0].numpy(), atol=1e-4)
