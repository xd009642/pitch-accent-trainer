"""Local Tokyo sentence targets from Mecari's WebAssembly build."""

import atexit
import json
import logging
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path
from select import select
from threading import Lock

from .reference import SMALL, tokenize_mora
from .words import accent_pattern

RUNNER = Path(__file__).with_suffix(".cjs")
MODEL_DIR = Path("models/mecari")
ASSETS = (
    "mecari_wasm_wrapper.js",
    "mecari_wasm_wrapper.wasm",
    "mecari_prons_pitch.bin.xz",
)


def phrases_from_parts(parts):
    """Map token-local drops to the whole phrase, including joined particles."""
    if not parts:
        return ()
    # って may start a token or even a phrase. Validate its っ in the context
    # of the whole reading, then partition the mora at the token boundaries.
    mora = tokenize_mora("".join(part["pronunciation"] for part in parts))
    groups = []
    surface = ""
    start = offset = drop = 0
    for part in parts:
        if part["phraseStart"] and offset:
            groups.append(
                (
                    surface,
                    tuple(mora[start:offset]),
                    accent_pattern(offset - start, drop),
                )
            )
            start, drop, surface = offset, 0, ""
        surface += part["surface"]
        size = sum(ch not in SMALL for ch in part["pronunciation"])
        pos = part["accentType"]
        if pos:
            if drop or not 1 <= pos <= size:
                raise ValueError("Unexpected Mecari downstep.")
            drop = offset - start + pos
        offset += size
    if offset != len(mora):
        raise ValueError("Unsupported Mecari reading.")
    groups.append((surface, tuple(mora[start:]), accent_pattern(offset - start, drop)))
    return tuple(groups)


def installed(directory):
    if not shutil.which("node"):
        return False
    for name in ASSETS:
        path = directory / name
        if not path.is_file():
            return False
        with path.open("rb") as stream:
            if stream.read(64).startswith(
                b"version https://git-lfs.github.com/spec/v1"
            ):
                logging.warning("Run git lfs pull to enable Mecari.")
                return False
    return True


class Mecari:
    """Share one loaded model across the practice server's request threads."""

    def __init__(self, directory):
        self.directory = directory
        self.lock = Lock()
        self.process = None
        self.available = installed(directory)

    def close(self):
        if self.process is not None:
            with self.process:
                self.process.kill()
            self.process = None

    def predict(self, text):
        with self.lock:
            if not self.available:
                return ()
            try:
                if self.process is None:
                    self.process = subprocess.Popen(
                        ["node", RUNNER, self.directory],
                        stdin=subprocess.PIPE,
                        stdout=subprocess.PIPE,
                    )
                worker = self.process
                worker.stdin.write(json.dumps([text]).encode() + b"\n")
                worker.stdin.flush()
                if not select([worker.stdout], [], [], 10)[0]:
                    raise TimeoutError("Mecari prediction timed out.")
                line = worker.stdout.readline()
                if not line:
                    raise RuntimeError("Mecari exited before returning a prediction.")
                parts = json.loads(line)["parts"][0]
            except (OSError, RuntimeError, json.JSONDecodeError) as exc:
                self.close()
                self.available = False
                logging.warning(
                    "Mecari unavailable, falling back to Open JTalk. %s", exc
                )
                return ()
        try:
            return phrases_from_parts(parts)
        except ValueError:
            # An unsupported reading applies only to this prompt.
            return ()


engine = Mecari(MODEL_DIR)
atexit.register(engine.close)


@lru_cache(maxsize=32)
def mecari_phrases(text):
    if not text.strip():
        return ()
    if len(text) > 200 or "\x00" in text:
        raise ValueError("Use a short Japanese prompt.")
    return engine.predict(text)
