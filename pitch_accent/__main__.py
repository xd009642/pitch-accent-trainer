"""Run the local practice server or analyze a recording from the terminal."""

import argparse
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.util import find_spec
import json
from pathlib import Path
import re
import sys
from urllib.parse import parse_qs, urlsplit

from .acoustics import MAX_SECONDS, decode, load_praat
from .archive import PRACTICE, save_audio, save_analysis
from .analysis import DRILLS, analyze, analyze_audio
from .capture import capture_wav
from .collection import Collection
from .frontend import STATIC
from .guide import pitch_guide, pitch_plan
from .reazon import GRAPHS, REAZON_DIR, load_transducer
from .reference import EXAMPLE
from .zipa_mora import practice_model
from .words import has_frontend
from .mecari import engine as mecari

PRACTICE_SENTENCES = Path("models/asr/jlab/practice.json")
MAX_BYTES = 8 * 1024 * 1024
# EasyPrivacy matches /api/collect on fetch requests. Keep it for existing
# clients while the recording page uses /api/takes for both reads and saves.
TAKE_PATHS = ("/api/takes", "/api/collect")


class PracticeHandler(BaseHTTPRequestHandler):
    def __init__(
        self,
        *args,
        model_dir=None,
        zipa_dir=None,
        mora_model=None,
        reazon_dir=None,
        accent_model=None,
        dictionary_dir=None,
        praat=False,
        sample=None,
        collection=None,
        archive=None,
        **kwargs,
    ):
        self.model_dir = model_dir
        self.zipa_dir = zipa_dir
        self.mora_model = mora_model
        self.reazon_dir = reazon_dir
        self.accent_model = accent_model
        self.dictionary_dir = dictionary_dir
        self.praat = praat
        self.sample = sample
        self.collection = collection
        self.archive = archive
        super().__init__(*args, **kwargs)

    def reply(self, status, kind, data):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if self.collection or self.archive:
            self.send_header("X-Frame-Options", "DENY")
        self.end_headers()
        self.wfile.write(data)

    def json_reply(self, status, result):
        self.reply(
            status, "application/json", json.dumps(result, ensure_ascii=False).encode()
        )

    def is_loopback_host(self):
        return re.fullmatch(
            r"(127\.0\.0\.1|localhost)(:[0-9]+)?", self.headers.get("Host", "")
        )

    def send_guide(self, query, *, preview):
        try:
            fields = parse_qs(query, max_num_fields=3)
            options = {
                key: fields.get(key, [""])[0] for key in ("prompt", "reading", "target")
            }
            if preview:
                plan = pitch_plan(**options, dictionary_dir=self.dictionary_dir)
                return self.json_reply(200, plan)
            audio = pitch_guide(**options, dictionary_dir=self.dictionary_dir)
        except ValueError as exc:
            return self.json_reply(422, {"error": str(exc)})
        except RuntimeError as exc:
            return self.json_reply(503, {"error": str(exc)})
        return self.reply(200, "audio/wav", audio)

    def do_GET(self):
        if not self.is_loopback_host():
            return self.json_reply(
                403, {"error": "Open the page using its local address."}
            )
        paths = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/style.css": ("style.css", "text/css; charset=utf-8"),
            "/redline.css": ("redline.css", "text/css; charset=utf-8"),
            "/type.css": ("type.css", "text/css; charset=utf-8"),
            "/inter-display.woff2": ("inter-display.woff2", "font/woff2"),
            "/theme.js": ("theme.js", "text/javascript; charset=utf-8"),
            "/pcm.js": ("pcm.js", "text/javascript; charset=utf-8"),
            "/recording.js": ("recording.js", "text/javascript; charset=utf-8"),
            "/app.js": ("app.js", "text/javascript; charset=utf-8"),
        }
        request = urlsplit(self.path)
        path = request.path
        if self.collection:
            if path in TAKE_PATHS:
                return self.json_reply(200, self.collection.progress())
            paths.update(
                {
                    "/": ("collect.html", "text/html; charset=utf-8"),
                    "/collect.css": ("collect.css", "text/css; charset=utf-8"),
                    "/collect.js": ("collect.js", "text/javascript; charset=utf-8"),
                }
            )
        if path == "/api/practice":
            self.json_reply(
                200,
                {
                    "drills": DRILLS,
                    "sentence_pool": json.loads(
                        PRACTICE_SENTENCES.read_text(encoding="utf-8")
                    )
                    if PRACTICE_SENTENCES.is_file()
                    else [],
                    "archive": self.archive is not None,
                    "sample": self.sample is not None,
                    "samplePrompt": EXAMPLE,
                    "recognition": self.model_dir is not None
                    or self.zipa_dir is not None
                    or self.mora_model is not None,
                    "dictionary": self.dictionary_dir is not None,
                    "praat_available": find_spec("parselmouth") is not None,
                    "praat": self.praat,
                    "sentences": mecari.available or has_frontend(),
                },
            )
        elif path in ("/api/guide", "/api/preview"):
            self.send_guide(request.query, preview=path == "/api/preview")
        elif path == "/sample.wav" and self.sample is not None:
            self.reply(200, "audio/wav", self.sample)
        elif path in paths:
            filename, kind = paths[path]
            self.reply(200, kind, (STATIC / filename).read_bytes())
        else:
            self.json_reply(404, {"error": "Page not found."})

    def do_POST(self):
        request = urlsplit(self.path)
        collecting = request.path in TAKE_PATHS and self.collection is not None
        if request.path != "/api/analyze" and not collecting:
            return self.json_reply(404, {"error": "Page not found."})
        take = self.headers.get("X-Practice-Take")
        if take is not None and (self.archive is None or collecting):
            return self.json_reply(403, {"error": "Practice saving is disabled."})
        origin = self.headers.get("Origin")
        if not self.is_loopback_host() or (
            (origin or collecting or take is not None)
            and origin != f"http://{self.headers.get('Host')}"
        ):
            return self.json_reply(
                403, {"error": "Send the recording from the local practice page."}
            )
        if self.headers.get_content_type() != "application/octet-stream":
            return self.json_reply(
                415, {"error": "Send audio as application/octet-stream."}
            )
        try:
            native = self.headers.get("X-Practice-Native-Speaker")
            if native is not None and (take is None or native not in ("true", "false")):
                raise ValueError(
                    "Expected a true or false tag on a saved practice take."
                )
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= MAX_BYTES:
                return self.json_reply(
                    413, {"error": "Choose a recording smaller than 8 MiB."}
                )
            fields = parse_qs(request.query, max_num_fields=5)
            self.connection.settimeout(20)
            if collecting:
                data = self.rfile.read(size)
                if len(data) != size:
                    raise ValueError("Incomplete recording. Try saving again.")
                self.collection.save(
                    fields.get("id", [""])[0], int(fields.get("rate", ["0"])[0]), data
                )
                return self.json_reply(200, self.collection.progress())
            options = {
                key: fields.get(key, [""])[0] for key in ("prompt", "reading", "target")
            }
            options["particle"] = fields.get("particle") == ["true"]
            if "praat" in fields and fields["praat"] not in (["true"], ["false"]):
                raise ValueError("Expected true or false for Praat recovery.")
            praat = fields["praat"] == ["true"] if "praat" in fields else self.praat
            data = self.rfile.read(size)
            if len(data) != size:
                raise ValueError("Incomplete recording. Try again.")
            audio = decode(data)
            folder = save_audio(self.archive, take, audio) if take is not None else None
            status = 200
            try:
                result = analyze_audio(
                    audio,
                    **options,
                    model_dir=self.model_dir,
                    zipa_dir=self.zipa_dir,
                    mora_model=self.mora_model,
                    reazon_dir=self.reazon_dir,
                    accent_model=self.accent_model,
                    dictionary_dir=self.dictionary_dir,
                    praat=praat,
                )
            except (ValueError, RuntimeError) as exc:
                status = 422 if isinstance(exc, ValueError) else 503
                result = {"error": str(exc)}
            if folder:
                save_analysis(
                    folder,
                    options,
                    result,
                    native_speaker=None if native is None else native == "true",
                )
                result["saved_take"] = take
        except ValueError as exc:
            return self.json_reply(422, {"error": str(exc)})
        except RuntimeError as exc:
            return self.json_reply(503, {"error": str(exc)})
        except TimeoutError:
            return self.json_reply(408, {"error": "The audio upload timed out."})
        except FileExistsError:
            return self.json_reply(
                409,
                {"error": "Prompt already saved or out of order. Reload to resume."},
            )
        except OSError as exc:
            return self.json_reply(500, {"error": str(exc)})
        return self.json_reply(status, result)


def model_arguments(parser):
    parser.add_argument(
        "--praat",
        action="store_true",
        help="recover missing pitch near voiced frames using praat-parselmouth",
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model-dir", type=Path)
    models.add_argument(
        "--reazon-dir",
        type=Path,
        help="ReazonSpeech K2 v2 int8 directory to use with models/context",
    )
    models.add_argument("--zipa-dir", type=Path)
    models.add_argument(
        "--mora-model",
        type=Path,
        help="models/context for ZIPA, models/context/robust for one head, or a local .npz checkpoint",
    )
    parser.add_argument(
        "--accent-model",
        type=Path,
        help="experimental JSUT phrase CNN weights (.pt, requires PyTorch)",
    )
    parser.add_argument(
        "--dictionary-dir", type=Path, help="path to a UniDic 2.1.2 dicdir"
    )


def analysis_arguments(parser):
    parser.add_argument("--prompt", default="")
    parser.add_argument("--reading", default="")
    parser.add_argument("--target", default="", help="one H/L per mora")
    parser.add_argument(
        "--particle", action="store_true", help="display the final mora as a particle"
    )
    model_arguments(parser)


def print_take(result):
    if result["transcript"]:
        print(f"Transcript         {result['transcript']}")
    if result["recognized"]:
        print(f"Recognized kana    {result['recognized']}")
    if result["alignment_warning"]:
        print(result["alignment_warning"])
        return

    accent = result["accent"]
    levels = accent["levels"] if accent else "–" * len(result["mora"])
    if accent:
        print(f"Estimated pattern  {' '.join(levels)}")
        if "model" in accent:
            print(f"Accent model       {accent['model']}")
        if len(accent["candidates"]) > 1:
            print(
                "Flat or final accent. Try the word with が and mark the final particle."
            )
    if result["target"]:
        print(f"Target pattern     {' '.join(result['target'])}")
    if result["pace"]:
        speed = result["pace"]
        print(
            f"Pace               {speed['overall']} mora/s including pauses · {speed['articulation']} while speaking"
        )
    print("Mora\tPitch\tTime\tAcoustic support")
    for item in result["mora"]:
        hz = f"{item['hz']:.1f} Hz" if item["hz"] is not None else "–"
        detail = item["pronunciation"]
        mark = "–" if detail is None else (detail.get("reason") or str(detail["score"]))
        print(f"{item['kana']}\t{hz}\t{item['start']:.2f}–{item['end']:.2f} s\t{mark}")

    if result["coaching_note"]:
        print(result["coaching_note"])
    measured = [pair for pair in result["feedback"] if pair["match"] is not None]
    mismatch = next((pair for pair in measured if not pair["match"]), None)
    if mismatch:
        cue = {
            "rise": "Raise your pitch",
            "fall": "Lower your pitch",
            "level": "Keep your pitch steady",
        }[mismatch["expected"]]
        print(f"{cue} from {mismatch['from']} to {mismatch['to']}.")
    elif any(pair.get("reason") == "uncertain_drop" for pair in result["feedback"]):
        print(
            "Pitch drop detected. Its exact timing is unclear, so those transitions are ungraded."
        )
    elif measured:
        print("The measurable pitch movements match this target.")


def bundled_models(root=Path(".")):
    """Select the recognizers available in a checkout for the practice server."""
    context = root / "models/context"
    if not (context / "encoder.onnx").is_file() or not find_spec("onnxruntime"):
        return None, None
    k2 = root / REAZON_DIR
    if all((k2 / name).is_file() for name in (*GRAPHS, "tokens.txt")):
        return context, k2
    return context, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    cli = subs.add_parser("analyze", help="analyze an audio file and write JSON")
    cli.add_argument("audio", type=Path)
    analysis_arguments(cli)
    record = subs.add_parser("record", help="record and analyze a take using ALSA")
    record.add_argument(
        "--device", default="default", help="ALSA input name from arecord -L"
    )
    record.add_argument(
        "--seconds",
        type=int,
        default=4,
        metavar="N",
        help=f"recording length in seconds (1–{MAX_SECONDS})",
    )
    record.add_argument(
        "--save-wav", type=Path, help="save the capture to a new WAV file"
    )
    record.add_argument(
        "--json", action="store_true", help="output the same JSON as analyze"
    )
    analysis_arguments(record)
    serve = subs.add_parser("serve", help="run the practice page on 127.0.0.1")
    serve.add_argument("--port", type=int, default=8765)
    serve.add_argument(
        "--no-archive",
        action="store_true",
        help="disable saving practice microphone takes",
    )
    model_arguments(serve)
    serve.add_argument("--sample", type=Path, default=Path("japanese.wav"))
    collect = subs.add_parser("collect", help="open the guided local recording session")
    collect.add_argument("--port", type=int, default=8766)
    collect.add_argument(
        "--no-browser", action="store_true", help="only print the local URL"
    )
    args = parser.parse_args()

    try:
        if args.action != "collect":
            if args.praat:
                load_praat()
            if args.action == "serve" and not (
                args.mora_model or args.model_dir or args.zipa_dir or args.reazon_dir
            ):
                args.mora_model, args.reazon_dir = bundled_models()
            if args.reazon_dir:
                args.mora_model = Path("models/context")
                load_transducer(args.reazon_dir)
            if args.mora_model and args.mora_model.is_dir():
                practice_model(args.mora_model.resolve())
            if not args.dictionary_dir and find_spec("unidic_lite"):
                from unidic_lite import DICDIR

                args.dictionary_dir = Path(DICDIR)
        if args.action in {"analyze", "record"}:
            if args.action == "record":
                if not 1 <= args.seconds <= MAX_SECONDS:
                    raise ValueError(f"Record between 1 and {MAX_SECONDS} seconds.")
                if not (
                    args.prompt.strip()
                    or args.reading.strip()
                    or args.model_dir
                    or args.zipa_dir
                    or args.mora_model
                ):
                    raise ValueError(
                        "Enter a practice prompt or specify a kana recognition model."
                    )
                print(
                    f"Recording for {args.seconds} s. Speak now.",
                    file=sys.stderr,
                    flush=True,
                )
                data = capture_wav(args.device, args.seconds)
                if args.save_wav:
                    with args.save_wav.open("xb") as audio:
                        audio.write(data)
            else:
                if args.audio.stat().st_size > MAX_BYTES:
                    raise ValueError("Choose a recording smaller than 8 MiB.")
                data = args.audio.read_bytes()

            result = analyze(
                data,
                prompt=args.prompt,
                reading=args.reading,
                target=args.target,
                particle=args.particle,
                model_dir=args.model_dir,
                zipa_dir=args.zipa_dir,
                mora_model=args.mora_model,
                reazon_dir=args.reazon_dir,
                accent_model=args.accent_model,
                dictionary_dir=args.dictionary_dir,
                praat=args.praat,
            )
            if args.action == "analyze" or args.json:
                print(json.dumps(result, ensure_ascii=False, indent=2))
            else:
                print_take(result)
        elif args.action == "collect":
            import webbrowser

            session = Collection(Path("recordings/learner-v1"))
            handler = partial(PracticeHandler, collection=session)
            with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
                url = f"http://127.0.0.1:{server.server_port}"
                print(
                    f"Saving takes in {session.folder.resolve()}\nOpen {url}",
                    flush=True,
                )
                if not args.no_browser:
                    webbrowser.open(url)
                server.serve_forever()
        else:
            if mecari.available:
                # Load once before the first keystroke in the prompt box.
                mecari.predict("準備です。")
            demo = args.sample.read_bytes() if args.sample.is_file() else None
            handler = partial(
                PracticeHandler,
                model_dir=args.model_dir,
                zipa_dir=args.zipa_dir,
                mora_model=args.mora_model,
                reazon_dir=args.reazon_dir,
                accent_model=args.accent_model,
                dictionary_dir=args.dictionary_dir,
                praat=args.praat,
                sample=demo,
                archive=None if args.no_archive else PRACTICE,
            )
            with ThreadingHTTPServer(("127.0.0.1", args.port), handler) as server:
                print(f"Open http://127.0.0.1:{server.server_port}", flush=True)
                server.serve_forever()
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")
    except KeyboardInterrupt:
        if args.action == "record":
            parser.exit(130, "Recording interrupted.\n")


if __name__ == "__main__":
    main()
