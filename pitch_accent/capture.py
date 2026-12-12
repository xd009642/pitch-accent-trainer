"""Capture audio from a local ALSA input using arecord."""

import subprocess

from .acoustics import RATE


def capture_wav(device, seconds):
    try:
        recording = subprocess.run(
            [
                "arecord",
                "--quiet",
                f"--device={device}",
                "--file-type=wav",
                "--format=S16_LE",
                "--channels=1",
                f"--rate={RATE}",
                f"--duration={seconds}",
            ],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=seconds + 5,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Install arecord (alsa-utils) to capture from the terminal."
        ) from exc
    except subprocess.CalledProcessError as exc:
        detail = exc.stderr.decode(errors="replace").strip()
        raise RuntimeError(
            f"Could not record from ALSA device {device!r}. {detail}"
        ) from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"ALSA device {device!r} did not finish recording.") from exc
    return recording.stdout
