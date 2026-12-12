"""Build a local JSONL manifest from JSUT BASIC5000 and jsut-label."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import sys

from .reference import split_mora

MORA_POSITION = re.compile(r"/A:-?\d+\+(\d+)\+\d+(?=/)")
PHRASE = re.compile(r"/F:(\d+)_(\d+)#[^@]+@(\d+)_")
PHONE = re.compile(r"^[^-]+-([^+]+)\+")
HTS_TICKS_PER_SECOND = 10_000_000


def jsut_split(reading):
    """Keep repeated spoken transcripts together, even across label revisions of other rows."""
    digest = sha256("".join(split_mora(reading)).encode()).digest()
    bucket = int.from_bytes(digest[:4], "big") % 10
    return {0: "test", 1: "dev"}.get(bucket, "train")


def spoken_mora(unit, phones):
    """Match the recognizer's phonetic spelling only where the HTS phones confirm it."""
    if unit == "を" and phones == ["o"]:
        return "お"
    if unit == "づ" and phones == ["z", "u"]:
        return "ず"
    return unit


def parse_timings(lines, *, seconds=False):
    """Read A/F context fields to retain mora and accent-phrase boundaries."""
    mora = []
    phrases = []
    previous_end = 0
    previous_phrase = None
    position = 0
    for line in lines:
        if not line.strip():
            continue
        left, right, label = line.split()
        if seconds:
            # JVS writes decimal seconds where JSUT uses integer 100 ns ticks.
            start = round(float(left) * HTS_TICKS_PER_SECOND)
            end = round(float(right) * HTS_TICKS_PER_SECOND)
        else:
            start, end = int(left), int(right)
        if not previous_end <= start <= end:
            raise ValueError("phone timestamps overlap or run backward")
        previous_end = end
        phone = PHONE.match(label)
        if phone is None:
            raise ValueError("expected an HTS phone label")
        if phone[1] in {"sil", "pau"}:
            previous_phrase = None
            continue
        local = MORA_POSITION.search(label)
        context = PHRASE.search(label)
        if local is None or context is None:
            raise ValueError("phone has no numeric A/F context")
        new_position = int(local[1])
        length, accent, phrase_index = map(int, context.groups())
        if not 1 <= new_position <= length or not 0 <= accent <= length:
            raise ValueError("mora or accent is outside its phrase")
        phrase = (length, accent, phrase_index)
        if phrase != previous_phrase:
            if new_position != 1 or (phrases and position != phrases[-1]["mora_count"]):
                raise ValueError("incomplete accent phrase")
            phrases.append(
                {"mora_offset": len(mora), "mora_count": length, "hts_accent": accent}
            )
            previous_phrase = phrase
            position = 0
        if new_position == position + 1:
            mora.append({"start": start, "end": end, "phones": [phone[1]]})
        elif new_position == position:
            mora[-1]["end"] = end
            mora[-1]["phones"].append(phone[1])
        else:
            raise ValueError("mora positions are out of order")
        position = new_position
    if not phrases or position != phrases[-1]["mora_count"]:
        raise ValueError("missing or incomplete accent phrase")
    for item in mora:
        if item["start"] == item["end"]:
            raise ValueError("mora has no audio duration")
        item["start"] /= HTS_TICKS_PER_SECOND
        item["end"] /= HTS_TICKS_PER_SECOND
    return mora, phrases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "audio_root", type=Path, help="JSUT root containing basic5000/wav"
    )
    parser.add_argument("label_root", type=Path, help="local jsut-label checkout")
    parser.add_argument(
        "--split", choices=["all", "train", "dev", "test"], default="all"
    )
    args = parser.parse_args()

    try:
        import yaml
    except ImportError:
        parser.exit(1, "Install PyYAML with the [corpus] extra.\n")
    labels = args.label_root / "labels/basic5000"
    transcripts = args.label_root / "text_kana/basic5000.yaml"
    audio = args.audio_root / "basic5000/wav"
    paths = sorted(labels.glob("BASIC5000_*.lab"))
    if not paths or not audio.is_dir():
        parser.error("Expected BASIC5000 audio and a jsut-label checkout.")
    with transcripts.open(encoding="utf-8") as handle:
        readings = yaml.safe_load(handle)
    skipped = exported = 0
    for path in paths:
        wav = audio / f"{path.stem}.wav"
        try:
            if not wav.is_file():
                raise ValueError("matching audio file is missing")
            mora, phrases = parse_timings(path.read_text(encoding="utf-8").splitlines())
            kana = split_mora(readings[path.stem]["kana_level3"])
            if len(kana) != len(mora):
                raise ValueError(
                    f"reading has {len(kana)} mora; HTS labels have {len(mora)}"
                )
            for item, unit in zip(mora, kana, strict=True):
                item["kana"] = spoken_mora(unit, item["phones"])
        except (KeyError, ValueError) as error:
            print(f"{path.stem}: {error}", file=sys.stderr)
            skipped += 1
            continue
        reading = "".join(item["kana"] for item in mora)
        split = jsut_split(reading)
        if args.split != "all" and split != args.split:
            continue
        exported += 1
        print(
            json.dumps(
                {
                    "id": path.stem,
                    "audio": str(wav.resolve()),
                    "speaker": "JSUT",
                    "split": split,
                    "reading": reading,
                    "kana_level3": readings[path.stem]["kana_level3"],
                    "mora": mora,
                    "phrases": phrases,
                    "timing_source": "jsut-label/Julius",
                },
                ensure_ascii=False,
            )
        )
    print(
        f"Exported {exported} {args.split} utterances. Skipped {skipped} unsupported rows across all splits.",
        file=sys.stderr,
    )
    if not exported:
        sys.exit(1)


if __name__ == "__main__":
    main()
