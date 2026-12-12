"""Find dictionary suggestions for audible noun + が examples in Kokoro Speech."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
import wave

import numpy as np

from .acoustics import RATE, decode, mora_pitches, pitch_track
from .local_model import recognize_mora
from .ctc import spellings_match
from .prosody import estimate_accent
from .prepare_kokoro import records
from .reference import split_mora, to_hiragana
from .words import accent_pattern, unidic_sentences

SYMBOLS = {"記号", "補助記号", "空白"}


def suggestions(row, tokens):
    """Anchor a dictionary span only when the whole utterance reading agrees."""
    mora = split_mora(row["reading"])
    groups = []
    for _, pron, pos, _, _ in tokens:
        if pos in SYMBOLS:
            groups.append([])
        elif not pos:
            return []
        else:
            try:
                groups.append(split_mora(pron))
            except ValueError:
                return []
    if not spellings_match(mora, [unit for group in groups for unit in group]):
        return []

    matches = []
    offset = 0
    for i, (surface, _, pos, _, accent) in enumerate(tokens[:-1]):
        start = offset
        count = len(groups[i])
        offset += count
        if pos != "名詞" or tokens[i + 1][0] != "が" or tokens[i + 1][2] != "助詞":
            continue
        if i and tokens[i - 1][2] in {"名詞", "接頭辞"}:
            continue
        # A kana-only homophone has no trustworthy lexical disambiguation.
        if all("ぁ" <= c <= "ゖ" or c == "ー" for c in to_hiragana(surface)):
            continue
        if not 1 <= count <= 8 or groups[i + 1] != ["が"]:
            continue
        positions = [
            int(k) for k in accent.split(",") if k.isdecimal() and int(k) <= count
        ]
        if positions:
            matches.append(
                {
                    "id": f"{row['id']}-{start}",
                    "source_id": row["id"],
                    "source_audio": row["audio"],
                    "source_reading": row["reading"],
                    "text": row["text"],
                    "word": surface + "が",
                    "reading": "".join(mora[start : offset + 1]),
                    "mora_offset": start,
                    "dictionary_accents": positions,
                    "particle": True,
                    "split": "train",
                }
            )
    return matches


def index(root, dictionary):
    rows = records(root.resolve(), "train")
    counts = Counter()
    for i in range(0, len(rows), 512):
        batch = rows[i : i + 512]
        text = "".join("".join(row["text"].split()) + "\n" for row in batch)
        for row, tokens in zip(batch, unidic_sentences(text, dictionary), strict=True):
            for item in suggestions(row, tokens):
                options = item["dictionary_accents"]
                counts["multiple" if len(options) > 1 else str(options[0])] += 1
                print(json.dumps(item, ensure_ascii=False))
    print(
        f"{len(rows)} training clips, {counts.total()} candidates by dictionary accent {dict(counts)}",
        file=sys.stderr,
    )


def align_example(item, model):
    """Require a continuous, pitched noun and particle aligned in context."""
    audio = decode(Path(item["source_audio"]).read_bytes())
    mora, spans, heard, warning = recognize_mora(audio, item["source_reading"], model)
    start = item["mora_offset"]
    units = split_mora(item["reading"])
    stop = start + len(units)
    if mora[start:stop] != units or units[-1] != "が" or item["split"] != "train":
        raise ValueError(f"Inconsistent candidate {item['id']}")
    spans = spans[start:stop]
    if (
        warning
        or np.any(spans[1:, 0] - spans[:-1, 1] > 0.1)
        or np.any(spans[:, 1] - spans[:, 0] < 0.035)
    ):
        return None

    times, f0 = pitch_track(audio)
    pitches = mora_pitches(times, f0, spans, units)
    if pitches[-1] is None or sum(p is not None for p in pitches) < 2:
        return None
    return audio, spans, heard, times, f0, pitches


def cut_example(item, model):
    aligned = align_example(item, model)
    if aligned is None:
        return None
    audio, spans, heard, _, _, pitches = aligned
    units = split_mora(item["reading"])
    estimate = estimate_accent(pitches, particle=True)
    first, last = round(spans[0, 0] * RATE), round(spans[-1, 1] * RATE)
    clipped = audio[first:last]
    info = {
        **item,
        "audio": f"clips/{item['id']}.wav",
        "timing_source": "Kokoro mora CTC",
        "source_start": first / RATE,
        "source_end": last / RATE,
        "mora": [
            {
                "kana": k,
                "start": (round(a * RATE) - first) / RATE,
                "end": (round(b * RATE) - first) / RATE,
                "hz": round(hz, 1) if hz is not None else None,
            }
            for k, (a, b), hz in zip(units, spans, pitches, strict=True)
        ],
        "acoustic_estimate": estimate["candidates"] if estimate else [],
        "recognized_context": heard,
        "patterns": [accent_pattern(len(units), i) for i in range(len(units))],
    }
    return info, clipped


def build_pack(index_path, output, model, offset, limit):
    if offset < 0 or limit < 1:
        raise ValueError("Choose a nonnegative offset and a positive limit.")
    if output.exists():
        raise FileExistsError(f"Choose a new directory. {output} already exists.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        staging = Path(temp)
        size, next_offset = write_batch(index_path, staging, model, offset, limit)
        staging.rename(output)
    print(f"Prepared {size} clips in {output}. Next offset {next_offset}.")


def write_batch(index_path, output, model, offset, limit):
    items = []
    (output / "clips").mkdir()
    with index_path.open(encoding="utf-8") as source:
        for i, line in enumerate(source):
            if i < offset:
                continue
            candidate = json.loads(line)
            if not re.fullmatch(r"[a-zA-Z0-9_-]+", candidate["id"]):
                raise ValueError("Invalid candidate ID.")
            example = cut_example(candidate, model)
            if example is None:
                continue
            info, clip = example
            with wave.open(str(output / info["audio"]), "wb") as stream:
                stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                stream.writeframes(
                    np.rint(np.clip(clip, -1, 1) * 32767).astype("<i2").tobytes()
                )
            info["context_url"] = Path(info["source_audio"]).resolve().as_uri()
            items.append(info)
            if len(items) == limit:
                break
    if not items:
        raise ValueError("No reviewable clips at this offset.")
    page = (
        Path(__file__)
        .with_name("static")
        .joinpath("review.html")
        .read_text(encoding="utf-8")
    )
    payload = json.dumps(items, ensure_ascii=False).replace("<", r"\u003c")
    (output / "review.html").write_text(
        page.replace("REVIEW_DATA", payload), encoding="utf-8"
    )
    return len(items), i + 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    scan = commands.add_parser("index", help="write candidate JSONL to stdout")
    scan.add_argument("corpus", type=Path)
    scan.add_argument("--dictionary-dir", type=Path, required=True)
    pack = commands.add_parser(
        "pack", help="build a local listening and correction page"
    )
    pack.add_argument("index", type=Path)
    pack.add_argument("output", type=Path)
    pack.add_argument("--mora-model", type=Path, default=Path("models/mora.npz"))
    pack.add_argument("--limit", type=int, default=24)
    pack.add_argument("--offset", type=int, default=0)
    args = parser.parse_args()
    try:
        if args.action == "index":
            index(args.corpus, args.dictionary_dir)
        else:
            build_pack(
                args.index, args.output, args.mora_model, args.offset, args.limit
            )
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
