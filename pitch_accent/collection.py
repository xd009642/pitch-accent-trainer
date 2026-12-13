"""A fixed learner recording plan with one accepted WAV per prompt and round."""

from datetime import datetime, timezone
import json
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from threading import Lock
import wave

import numpy as np

from .acoustics import MAX_SECONDS

# Keep stable IDs independent of presentation order. Use the same long-vowel
# convention as the recognizer, while showing the learner ordinary spelling.
WORDS = [
    ("rain", "雨が", "あめが", "Rain"),
    ("order", "注文も", "ちゅーもんも", "An order too"),
    ("stamp", "切手が", "きってが", "Postage stamp"),
    ("cat", "猫が", "ねこが", "Cat"),
    ("flower", "花が", "はなが", "Flower"),
    ("candy", "飴が", "あめが", "Candy"),
    ("train", "電車が", "でんしゃが", "Train"),
    ("fish", "魚が", "さかなが", "Fish"),
    ("school", "学校が", "がっこーが", "School"),
    ("excuse", "すみません", "すみません", "Excuse me"),
]
SENTENCES = [
    (
        "request",
        "すみません、注文もいいですか？",
        "すみませんちゅーもんもいいですか",
        "Excuse me, can I order too?",
    ),
    ("weather", "今日は雨です。", "きょーわあめです", "It’s raining today."),
    ("walk", "駅まで歩きます。", "えきまであるきます", "I’ll walk to the station."),
]


def plan():
    for number, sentence in enumerate(SENTENCES, start=1):
        offset = (number - 1) * 3
        for key, prompt, reading, meaning in (
            WORDS[offset:] + WORDS[:offset] + [sentence]
        ):
            yield {
                "id": f"r{number}-{key}",
                "round": number,
                "split": "test" if number == 3 else "dev",
                "prompt": prompt,
                "reading": reading,
                "kana": reading.replace("ー", "う").replace("きょうわ", "きょうは"),
                "meaning": meaning,
                "particle": prompt.endswith(("が", "も")),
            }


class Collection:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, mode=0o700, exist_ok=True)
        self.lock = Lock()
        self.prompts = list(plan())
        profile = self.folder / "speaker.json"
        self.native_speaker = None
        if profile.is_file():
            self.native_speaker = json.loads(profile.read_text(encoding="utf-8"))[
                "native_speaker"
            ]
            if not isinstance(self.native_speaker, bool):
                raise ValueError(
                    f"Expected true or false for native_speaker in {profile}."
                )
        self.refresh()

    def refresh(self):
        # The WAVs are authoritative. Rebuild the index on restart in case
        # recording finished just before an interrupted manifest update.
        rows = []
        self.remaining = []
        for prompt in self.prompts:
            path = self.folder / (prompt["id"] + ".wav")
            if not path.is_file():
                self.remaining.append(prompt)
                continue
            saved = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
            row = dict(prompt, audio=path.name, saved_at=saved.isoformat())
            if self.native_speaker is not None:
                row["native_speaker"] = self.native_speaker
            rows.append(row)
        with TemporaryDirectory(dir=self.folder) as staging:
            for name in ("manifest", "dev", "test"):
                file = Path(staging) / f"{name}.jsonl"
                with file.open("w", encoding="utf-8") as out:
                    for row in rows:
                        if name == "manifest" or row["split"] == name:
                            print(json.dumps(row, ensure_ascii=False), file=out)
                file.replace(self.folder / file.name)

    def progress(self):
        with self.lock:
            return {"total": len(self.prompts), "remaining": self.remaining}

    def save(self, prompt_id, rate, pcm):
        if not 8000 <= rate <= 192000 or len(pcm) % 2:
            raise ValueError("Invalid mono PCM recording.")
        if not rate * 0.25 <= len(pcm) // 2 <= rate * MAX_SECONDS:
            raise ValueError(f"Record between 0.25 and {MAX_SECONDS} seconds.")
        if not np.any(np.frombuffer(pcm, dtype="<i2")):
            raise ValueError("No sound captured. Check the microphone and retry.")

        with self.lock:
            if not self.remaining or self.remaining[0]["id"] != prompt_id:
                raise FileExistsError("This prompt has changed. Reload to resume.")
            destination = self.folder / f"{prompt_id}.wav"
            # Publish only complete files and never clobber another tab's take.
            with NamedTemporaryFile(dir=self.folder) as temp:
                with wave.open(temp, "wb") as audio:
                    audio.setparams((1, 2, rate, 0, "NONE", "not compressed"))
                    audio.writeframes(pcm)
                temp.flush()
                destination.hardlink_to(temp.name)
            self.refresh()
