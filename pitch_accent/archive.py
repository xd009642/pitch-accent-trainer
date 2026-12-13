"""A private WAV per browser take with an append-only analysis history."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from .acoustics import RATE, pcm_wav

PRACTICE = Path("recordings/practice-v1")


def save_audio(root, take, audio):
    if not re.fullmatch("[0-9a-f]{32}", take):
        raise ValueError("Invalid practice recording ID.")
    folder = root / take
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / "audio.wav"
    wav = pcm_wav(audio, RATE)
    # A retry may arrive before the original request finishes. Publish the
    # complete WAV once and never attach a correction to different audio.
    with NamedTemporaryFile(dir=folder) as temp:
        temp.write(wav)
        temp.flush()
        try:
            path.hardlink_to(temp.name)
        except FileExistsError:
            if path.read_bytes() != wav:
                raise ValueError("This ID already belongs to another recording.")
    return folder


def save_analysis(folder, inputs, result, *, native_speaker=None):
    now = datetime.now(timezone.utc)
    row = dict(saved_at=now.isoformat(), inputs=inputs, native_speaker=native_speaker)
    if "error" in result:
        row["error"] = result["error"]
    else:
        row["analysis"] = result
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=folder) as temp:
        json.dump(row, temp, ensure_ascii=False, allow_nan=False)
        temp.flush()
        name = now.strftime("%Y%m%dT%H%M%S%fZ") + "-" + Path(temp.name).name + ".json"
        (folder / name).hardlink_to(temp.name)
