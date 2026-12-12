"""Frozen ZIPA encoder features for training a Japanese mora CTC head."""

from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np

from .acoustics import HOP, RATE

# AnySpeech ZIPA small CR-CTC 300k, revision 2f458a4dd4102d49d2c7e54d9ccf69c660866256.
# This is the input to the final phone projection in that particular graph.
ENCODER_OUTPUT = "/Transpose_1_output_0"
MODEL_SHA256 = "b7955abbf80065fdeeb90e80fe4e76c6e61f59a305b6015c48e34d7375f91e69"
WINDOW = (np.hanning(400) ** 0.85).astype(np.float32)


@lru_cache(maxsize=1)
def mel_filters():
    # Lhotse FbankConfig places the last edge 400 Hz below Nyquist and
    # interpolates the triangles in mel units, including between FFT bins.
    mel = np.log1p(np.fft.rfftfreq(512, 1 / RATE) / 700)
    edges = np.linspace(np.log1p(20 / 700), np.log1p(7600 / 700), 82)
    distance = np.abs(mel[:, None] - edges[1:-1]) / (edges[1] - edges[0])
    return np.maximum(0, 1 - distance).astype(np.float32)


def fbank(audio):
    """Lhotse's 80-band, no-dither features for normalized 16 kHz samples."""
    # snip_edges=False centers the first frame half a hop into the clip.
    count = (len(audio) + HOP // 2) // HOP
    padded = np.pad(audio, (120, 200), mode="symmetric")
    windows = np.lib.stride_tricks.sliding_window_view(padded, len(WINDOW))
    frames = windows[::HOP][:count]
    x = frames - frames.mean(axis=1, keepdims=True)
    x[:, 1:] -= 0.97 * x[:, :-1]
    x[:, 0] *= 0.03
    power = np.abs(np.fft.rfft(x * WINDOW, n=512)) ** 2
    mel = power.astype(np.float32) @ mel_filters()
    return np.log(np.maximum(mel, np.finfo(np.float32).eps))


def expose_encoder(source, destination):
    """Add an output to the pinned model once, leaving the original intact."""
    import onnx

    with source.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Expected the pinned ZIPA small CR-CTC 300k checkpoint.")
    model = onnx.load(source)
    hidden = onnx.helper.make_tensor_value_info(
        ENCODER_OUTPUT, onnx.TensorProto.FLOAT, ["N", "T_out", 512]
    )
    model.graph.output.append(hidden)
    with destination.open("xb") as stream:
        stream.write(model.SerializeToString())


def cpu_session(path: Path):
    import onnxruntime as ort

    with path.open("rb") as stream:
        if stream.read(64).startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise RuntimeError(
                f"{path} is a Git LFS pointer. Install Git LFS and run git lfs pull."
            )
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


@lru_cache(maxsize=1)
def encoder(path: Path):
    return cpu_session(path)


def embeddings(session, audio):
    features = fbank(audio)
    frames, lengths = session.run(
        [ENCODER_OUTPUT, "log_probs_len"],
        {"x": features[None], "x_lens": np.array([len(features)], dtype=np.int64)},
    )
    return frames[0, : lengths[0]]
