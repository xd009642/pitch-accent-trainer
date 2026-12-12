"""Run a local recognition checkpoint through known-reading and open analysis."""

import argparse
import json
from pathlib import Path
import sys

from .analysis import analyze, resolve_prompt
from .evaluate import edit_distance
from .reference import split_mora


def check_modes(data, reading, *, model_dir=None, zipa_dir=None, mora_model=None):
    """Report capture-to-result compatibility separately from recognition agreement."""
    expected = "".join(split_mora(reading))
    stages = {}
    for name, supplied in (("known_reading", expected), ("open_recognition", "")):
        try:
            result = analyze(
                data,
                reading=supplied,
                model_dir=model_dir,
                zipa_dir=zipa_dir,
                mora_model=mora_model,
            )
        except (OSError, RuntimeError, ValueError) as error:
            stages[name] = {"ok": False, "error": str(error)}
            continue

        notes = result["alignment_warning"]
        count = len(result["mora"])
        timed = sum(unit["end"] > unit["start"] for unit in result["mora"])
        voiced = sum(unit["hz"] is not None for unit in result["mora"])
        stages[name] = {
            "ok": notes is None and count > 0 and timed > 0 and voiced > 0,
            "warning": notes,
            "reading": result["reading"],
            "recognized": result["recognized"],
            "duration_s": result["duration"],
            "mora": count,
            "mora_with_timing": timed,
            "mora_with_pitch": voiced,
        }
        if name == "open_recognition":
            edits = edit_distance(expected, result["reading"])
            stages[name].update(
                kana_edits=edits, kana_reference_characters=len(expected)
            )

    return {
        "backend": "ZIPA"
        if zipa_dir is not None
        else ("Kokoro mora CTC" if mora_model else "Kana CTC"),
        "expected_reading": expected,
        "checks_passed": all(stage["ok"] for stage in stages.values()),
        **stages,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audio", type=Path)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--prompt")
    target.add_argument("--reading")
    backend = parser.add_mutually_exclusive_group(required=True)
    backend.add_argument("--model-dir", type=Path)
    backend.add_argument("--zipa-dir", type=Path)
    parser.add_argument("--dictionary-dir", type=Path)
    backend.add_argument("--mora-model", type=Path)
    args = parser.parse_args()

    try:
        reading, *_ = resolve_prompt(
            args.prompt or "", args.reading or "", "", args.dictionary_dir
        )
        if reading is None:
            raise ValueError("Enter the known Japanese prompt or kana reading.")
        report = check_modes(
            args.audio.read_bytes(),
            reading,
            model_dir=args.model_dir,
            zipa_dir=args.zipa_dir,
            mora_model=args.mora_model,
        )
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["checks_passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
