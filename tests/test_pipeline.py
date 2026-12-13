from base64 import b64encode
from html.parser import HTMLParser
import http.client
import importlib.util
from io import BytesIO
import json
import mimetypes
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from urllib.parse import urlencode
import wave

import numpy as np

from pitch_accent.__main__ import PracticeHandler, bundled_models
from pitch_accent.acoustics import (
    RATE,
    final_voicing_end,
    mora_pitches,
    pcm_wav,
    pitch_track,
)
from pitch_accent.analysis import analyze, compare
from pitch_accent.analysis import aligned_pitches
from pitch_accent.collection import Collection
from pitch_accent.ctc import kana_spans, viterbi
from pitch_accent.evaluate import validate_labels
from pitch_accent.guide import MORA_SECONDS, pitch_plan
from pitch_accent.mecari import engine as mecari
from pitch_accent.reference import EXAMPLE, split_mora
from pitch_accent.words import accent_pattern, has_frontend

SAMPLE = Path(__file__).resolve().parents[1] / "japanese.wav"


class AnalysisTests(unittest.TestCase):
    def test_late_long_vowel_has_two_distinct_pitch_windows(self):
        """An affricate can delay the vowel until the predicted boundary in ちゅー."""
        times = np.arange(0, 0.6, 0.01)
        for reading in (["ちゅ", "ー"], ["こ", "う"]):
            spans = np.array([[0, 0.16], [0.16, 0.34]])
            track = np.where((times >= 0.16) & (times < 0.24), 145, 0)
            track[(times >= 0.24) & (times < 0.34)] = 125
            pitches = aligned_pitches(times, track, spans, reading, {})
            self.assertEqual(pitches, [145, 125])
            self.assertEqual(spans[0, 1], spans[1, 0])
            self.assertTrue(0.20 <= spans[0, 1] <= 0.26)

    def test_adjacent_vowels_in_different_phrases_stay_separate(self):
        """The い in して、今… can begin right at the cut. Within てい a shared vowel is possible."""
        times = np.arange(0, 0.40, 0.01)
        track = np.where(times >= 0.16, 130, 0)
        for cuts, first in (({1}, None), (set(), 130)):
            spans = np.array([[0, 0.16], [0.16, 0.36]])
            pitches = aligned_pitches(times, track, spans, ["て", "い"], {}, cuts)
            self.assertEqual(pitches, [first, 130])

    def test_missing_pitch_does_not_cross_silence_or_closure(self):
        """A sustained pitch after a break belongs to the next vowel, even for こう."""
        times = np.arange(0, 0.7, 0.01)
        for second in ("う", "が"):
            spans = np.array([[0, 0.16], [0.16, 0.35], [0.35, 0.50], [0.50, 0.65]])
            track = np.where(times >= 0.23, 125, 0)
            self.assertEqual(
                aligned_pitches(times, track, spans, ["こ", second, "っ", "て"], {}),
                [None, 125, None, 125],
            )

    def test_short_vowel_in_gap_before_closure(self):
        """In きって the vowel of き may extend into an unassigned CTC gap."""
        times = np.arange(0, 0.60, 0.01)
        spans = np.array([[0, 0.20], [0.28, 0.44], [0.44, 0.60]])
        track = np.where((times >= 0.19) & (times < 0.30), 116, 0)
        self.assertEqual(
            aligned_pitches(times, track, spans, list("きって"), {}), [116, None, None]
        )
        self.assertLessEqual(spans[0, 1], spans[1, 0])

    def test_ctc_tail_recovers_late_vowel_without_absorbing_another_sound(self):
        """A vowel can start just after the CTC end. Stop at the first break in voicing."""
        for hz in (100, 210):
            time = np.arange(0, 0.9, 0.01)
            f0 = np.zeros_like(time)
            f0[41:51] = hz
            f0[55:] = 160
            self.assertEqual(mora_pitches(time, f0, [(0.2, 0.4)], ["が"]), [None])
            end = final_voicing_end(time, f0, 0.4)
            self.assertGreater(end, 0.45)
            self.assertLess(end, 0.55)
            self.assertEqual(mora_pitches(time, f0, [(0.2, end)], ["が"]), [hz])
            self.assertEqual(final_voicing_end(time, f0, 0.3), 0.3)
            self.assertLessEqual(final_voicing_end(time, f0, 0.55), 0.73)

    def test_sample_excludes_handling_transient_and_interphrase_pause(self):
        """The supplied WAV has a leading impulse and a quiet break around 2.2–2.57 s."""
        result = analyze(SAMPLE.read_bytes(), prompt=EXAMPLE)
        mora = result["mora"]
        self.assertEqual(
            [item["kana"] for item in mora],
            split_mora("すみませんちゅーもんもいいですか"),
        )
        self.assertGreater(mora[0]["start"], 0.9)
        self.assertTrue(all(a["end"] <= b["start"] for a, b in zip(mora, mora[1:])))
        self.assertTrue(
            any(a["end"] < 2.25 and b["start"] > 2.5 for a, b in zip(mora, mora[1:]))
        )
        self.assertGreaterEqual(sum(item["hz"] is not None for item in mora), 8)
        self.assertIsNone(result["drop"])
        self.assertIsNone(result["accent"])
        self.assertIsNone(result["alignment_warning"])

    def test_full_sentence_under_short_drill_retains_f0_but_withholds_coaching(self):
        """Uploading the supplied sentence while 雨が is selected should prompt a retry."""
        result = analyze(
            SAMPLE.read_bytes(), reading="あめが", target="HLL", particle=True
        )
        self.assertIsNotNone(result["alignment_warning"])
        self.assertIn("very long", result["alignment_warning"])
        self.assertEqual(result["target"], "HLL")
        self.assertEqual(result["feedback"], [])
        self.assertIsNone(result["accent"])
        self.assertIsNone(result["drop"])
        self.assertTrue(any(pitch is not None for _, pitch in result["f0"]))

    def test_quick_single_word_remains_eligible_for_feedback(self):
        """Changing speaking rate is valid when the whole prompt is present."""
        audio = subprocess.run(
            ["espeak-ng", "-v", "ja", "-s", "250", "--stdout", "あめが"],
            capture_output=True,
            check=True,
        ).stdout
        result = analyze(audio, reading="あめが", target="HLL", particle=True)
        self.assertIsNone(result["alignment_warning"])
        self.assertEqual(len(result["feedback"]), 2)

    def test_f0_follows_two_different_registers_and_leaves_silence_unvoiced(self):
        """A known fundamental survives dominant upper harmonics and a silent gap."""
        time = np.arange(RATE // 3) / RATE

        def waveform(hz):
            phase = 2 * np.pi * hz * time
            return (
                0.07 * np.sin(phase)
                + 0.15 * np.sin(phase * 2)
                + 0.09 * np.sin(phase * 3)
            )

        audio = np.concatenate([waveform(127), np.zeros(RATE // 3), waveform(251)])
        t, f0 = pitch_track(audio)
        self.assertAlmostEqual(np.median(f0[(t > 0.06) & (t < 0.24)]), 127, delta=1)
        self.assertFalse(f0[(t > 0.41) & (t < 0.59)].any())
        self.assertAlmostEqual(np.median(f0[(t > 0.75) & (t < 0.91)]), 251, delta=1)

    def test_pitch_does_not_double_when_only_harmonic_strength_changes(self):
        """Formant changes can amplify the second harmonic without a new accent."""
        phase = 2 * np.pi * 105 * np.arange(RATE // 2) / RATE
        strength = np.where(np.arange(phase.size) < RATE // 4, 0.015, 0.20)
        note = (
            0.07 * np.sin(phase)
            + strength * np.sin(2 * phase)
            + 0.02 * np.sin(3 * phase)
        )
        t, f0 = pitch_track(note)
        for start, end in [(0.06, 0.20), (0.30, 0.44)]:
            self.assertAlmostEqual(np.median(f0[(t > start) & (t < end)]), 105, delta=1)

    def test_genuine_clean_octave_change_is_preserved(self):
        """A strong high fundamental is not relabeled as its subharmonic."""
        time = np.arange(RATE // 4) / RATE
        note = 0.18 * np.sin(2 * np.pi * 110 * time)
        higher = 0.18 * np.sin(2 * np.pi * 220 * time)
        t, f0 = pitch_track(np.concatenate([note, higher]))
        self.assertAlmostEqual(np.median(f0[(t > 0.06) & (t < 0.18)]), 110, delta=1)
        self.assertAlmostEqual(np.median(f0[(t > 0.31) & (t < 0.43)]), 220, delta=1)

    def test_minimal_pair_uses_pitch_direction_and_unvoiced_has_no_grade(self):
        """Tokyo 雨が falls first while 飴が rises first, in any register."""
        for hz in (95, 240):
            rain = compare("HLL", ["あ", "め", "が"], [hz * 1.25, hz, hz])
            candy = compare("LHH", ["あ", "め", "が"], [hz, hz * 1.25, None])
            self.assertEqual([item["match"] for item in rain], [True, True])
            self.assertEqual([item["match"] for item in candy], [True, None])
            self.assertFalse(
                compare("HLL", ["あ", "め", "が"], [hz, hz * 1.25, hz])[0]["match"]
            )

    def test_final_downstep_is_visible_when_a_particle_follows(self):
        """A two-mora final-accent noun and flat noun differ on following ga."""
        self.assertEqual(accent_pattern(2, 2), accent_pattern(2, 0))
        self.assertEqual(accent_pattern(3, 2), "LHL")
        self.assertEqual(accent_pattern(3, 0), "LHH")


class CTCTests(unittest.TestCase):
    def test_ctc_requires_blank_between_equal_tokens(self):
        """A held phone cannot fill both occurrences of a repeated target token."""
        logits = np.array([[-10, 0], [0, -10], [-10, 0]], dtype=float)
        start, stop = viterbi(logits, [1, 1], blank=0)
        np.testing.assert_array_equal(start, [0, 2])
        np.testing.assert_array_equal(stop, [1, 3])
        with self.assertRaises(ValueError):
            viterbi(logits[:2], [1, 1], blank=0)
        # Distinct neighboring labels can transition directly without a blank.
        start, _ = viterbi(np.array([[-10, 0, -10], [-10, -10, 0]]), [1, 2], blank=0)
        np.testing.assert_array_equal(start, [0, 1])

    def test_recognition_merges_yoon_but_keeps_repeated_vowels(self):
        """A kana spelling may use two labels for one mora and identical labels for two mora."""
        vocab = {"<pad>": 0, "チ": 1, "ュ": 2, "ウ": 3}
        logits = np.eye(len(vocab))[[0, 1, 1, 2, 0, 3, 0, 3, 0]] * 10
        mora, spans, heard, warning = kana_spans(
            logits, vocab, reading=None, duration=0.2, offset=0.4
        )
        self.assertEqual(heard, "ちゅうう")
        self.assertIsNone(warning)
        self.assertEqual(mora, ["ちゅ", "う", "う"])
        self.assertGreaterEqual(spans[0, 0], 0.4)
        self.assertTrue(np.all(spans[:, 1] > spans[:, 0]))
        self.assertTrue(np.all(spans[1:, 0] >= spans[:-1, 1] - 1e-9))

    def test_published_kana_vocabulary_uses_nonzero_blank(self):
        """[PAD] is blank at index 85, while zero is the audible お token."""
        vocab = {"[PAD]": 85, "お": 0}
        logits = np.eye(86)[[85, 0, 0, 85, 0, 85]] * 12
        mora, spans, heard, warning = kana_spans(
            logits, vocab, reading=None, duration=0.12
        )
        self.assertEqual(mora, ["お", "お"])
        self.assertEqual(heard, "おお")
        self.assertIsNone(warning)
        self.assertTrue(np.all(spans[:, 1] > spans[:, 0]))

    def test_known_reading_preserves_equivalent_long_vowel_spelling(self):
        """Recognition can spell the long vowel with う while the prompt uses ー."""
        vocab = {"[PAD]": 85, "き": 19, "ょ": 17, "う": 13, "ー": 4}
        logits = np.eye(86)[[85, 19, 19, 85, 17, 85, 13, 85]] * 12
        mora, spans, heard, warning = kana_spans(
            logits, vocab, reading="きょー", duration=0.16
        )
        self.assertEqual(mora, ["きょ", "ー"])
        self.assertEqual(heard, "きょう")
        self.assertIsNone(warning)
        self.assertTrue(np.all(spans[:, 1] > spans[:, 0]))

    def test_contradicted_forced_token_withholds_coaching_evidence(self):
        """A finite trellis path permits あめ even when the model emits あね."""
        vocab = {"[PAD]": 85, "あ": 61, "め": 52, "ね": 5}
        logits = np.eye(86)[[85, 61, 61, 85, 5, 5, 85]] * 12
        mora, _, heard, warning = kana_spans(
            logits, vocab, reading="あめ", duration=0.14
        )
        self.assertEqual(mora, ["あ", "め"])
        self.assertEqual(heard, "あね")
        self.assertIsNotNone(warning)

        # A competing emission can still be a plausible alignment when its
        # best frame supports it nearly as well as the greedy winner.
        logits[4:6, 52] = 11
        _, _, heard, warning = kana_spans(logits, vocab, reading="あめ", duration=0.14)
        self.assertEqual(heard, "あね")
        self.assertIsNone(warning)


class Page(HTMLParser):
    """Collect the page's bindings without constraining layout or the order of fields."""

    def __init__(self, html):
        super().__init__()
        self.ids = []
        self.references = set()
        self.assets = {}
        self.feed(html.decode())

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        if "id" in attributes:
            self.ids.append(attributes["id"])
        for name in ("for", "aria-labelledby", "aria-describedby"):
            self.references.update(attributes.get(name, "").split())
        if tag == "script" and "src" in attributes:
            self.assets[attributes["src"]] = "text/javascript"
        if attributes.get("rel") == "stylesheet":
            self.assets[attributes["href"]] = "text/css"


class HttpTests(unittest.TestCase):
    def request(
        self,
        method,
        path,
        data=b"",
        extra_headers="",
        collection=None,
        *,
        mora_model=None,
        reazon_dir=None,
        archive=None,
        praat=False,
    ):
        """Run the real HTTP handler on a connected stream with no listener."""

        class Handler(PracticeHandler):
            def log_message(self, *args):
                pass

        headers = (
            f"{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n"
            f"Content-Length: {len(data)}\r\nContent-Type: application/octet-stream\r\n"
            f"{extra_headers}\r\n"
        )

        class Streams:
            def __init__(self, data):
                self.input = BytesIO(data)
                self.output = BytesIO()

            def makefile(self, mode, *_):
                return self.input if mode == "rb" else self.output

            def sendall(self, data):
                self.output.write(data)

            def settimeout(self, _):
                pass

        streams = Streams(headers.encode() + data)
        Handler(
            streams,
            ("127.0.0.1", 0),
            SimpleNamespace(),
            sample=SAMPLE.read_bytes() if SAMPLE.is_file() else None,
            collection=collection,
            mora_model=mora_model,
            reazon_dir=reazon_dir,
            archive=archive,
            praat=praat,
        )
        response = http.client.HTTPResponse(
            Streams(streams.output.getvalue()), method=method
        )
        response.begin()
        return response.status, response.headers, response.read()

    def test_praat_is_optional_and_can_be_changed_for_a_retry(self):
        """The same recording can be reanalyzed with a different pitch setting."""
        available = importlib.util.find_spec("parselmouth") is not None
        _, _, body = self.request("GET", "/api/practice")
        config = json.loads(body)
        self.assertEqual(config["praat_available"], available)
        self.assertFalse(config["praat"])
        path = "/api/analyze?" + urlencode(
            dict(prompt=EXAMPLE, reading="", target="", particle="false")
        )
        data = SAMPLE.read_bytes()
        status, _, body = self.request(
            "POST", path + "&praat=false", data, praat=available
        )
        self.assertEqual(status, 200, body)
        original = json.loads(body)
        self.assertEqual(original["pitch_tracker"], "sequence")
        status, _, body = self.request("POST", path + "&praat=true", data)
        if not available:
            self.assertEqual(status, 503)
            self.assertIn("praat-parselmouth", json.loads(body)["error"])
            return
        self.assertEqual(status, 200, body)
        recovered = json.loads(body)
        self.assertEqual(recovered["pitch_tracker"], "sequence+praat")
        for before, after in zip(original["f0"], recovered["f0"], strict=True):
            if before[1] is not None:
                self.assertEqual(before, after)

    def test_browser_bindings_and_local_assets(self):
        """Both server modes must serve every linked resource and bind each control once."""
        with TemporaryDirectory() as folder:
            for collection in (None, Collection(folder)):
                with self.subTest(collection=bool(collection)):
                    self.check_page(collection)

    def check_page(self, collection):
        def get(path, content_type):
            status, headers, body = self.request("GET", path, collection=collection)
            self.assertEqual(status, 200, path)
            self.assertEqual(headers.get_content_type(), content_type, path)
            self.assertTrue(body, path)
            return body

        page = Page(get("/", "text/html"))
        self.assertCountEqual(page.ids, set(page.ids))
        for path, kind in page.assets.items():
            source = get(path, kind).decode()
            if kind == "text/javascript":
                # The pages bind by ID through ui.name, ui["name"] or getElementById.
                page.references.update(re.findall(r"\bui\.(\w+)", source))
                page.references.update(
                    re.findall(
                        r"""(?:\bui\[|getElementById\()["']([\w-]+)["']""", source
                    )
                )
                for worklet in re.findall(r"""addModule\(["']([^"']+)""", source):
                    get(worklet, "text/javascript")
            else:
                for asset in re.findall(r"""url\(["']?([^"')]+)""", source):
                    get(asset, mimetypes.guess_type(asset)[0])
        self.assertEqual(page.references.difference(page.ids), set())

    @unittest.skipUnless(shutil.which("node"), "requires Node")
    def test_microphone_warmup(self):
        """Exclude startup clipping, keep an early onset and allow the full speaking time."""
        for rate, block, seconds in ((44100, 2048, 3.5), (48000, 997, 18)):
            with self.subTest(rate=rate, block=block):
                audio = np.zeros(int(rate * seconds), dtype=np.float32)
                audio[: rate // 20] = 1
                audio[round(rate * 2.9) : 3 * rate] = -0.25
                audio[3 * rate :] = 0.5
                result = subprocess.run(
                    [
                        "node",
                        Path(__file__).with_name("recording.cjs"),
                        str(rate),
                        str(block),
                    ],
                    input=audio.tobytes(),
                    stdout=subprocess.PIPE,
                    check=True,
                )
                with wave.open(BytesIO(result.stdout)) as wav:
                    self.assertEqual(wav.getframerate(), rate)
                    self.assertEqual(wav.getnchannels(), 1)
                    self.assertEqual(wav.getsampwidth(), 2)
                    samples = np.frombuffer(wav.readframes(wav.getnframes()), "<i2")
                expected = audio[round(rate * 2.75) : round(rate * 17.5)]
                np.testing.assert_array_equal(samples, expected * 32768)

    def test_practice_interactions(self):
        """Exercise uploads and repeated microphone takes with handler responses."""
        if (
            not shutil.which("node")
            or subprocess.run(
                ["node", "-e", "require.resolve('jsdom')"], stderr=subprocess.DEVNULL
            ).returncode
        ):
            self.skipTest("requires Node and jsdom (see docs/validation.md)")

        def response(method, path, data=b""):
            status, _, body = self.request(method, path, data)
            return dict(status=status, body=json.loads(body))

        config = response("GET", "/api/practice")
        previews = {}
        for drill in config["body"]["drills"]:
            query = urlencode(
                dict(
                    prompt=drill["word"],
                    reading=drill["reading"],
                    target=drill["target"],
                )
            )
            previews[drill["word"]] = response("GET", "/api/preview?" + query)
        silence = pcm_wav(np.zeros(RATE), RATE)
        last = config["body"]["drills"][-1]
        failure = response(
            "POST", "/api/analyze?" + urlencode({"prompt": last["word"]}), silence
        )
        self.assertEqual(failure["status"], 422)
        success = response(
            "POST",
            "/api/analyze?" + urlencode({"prompt": EXAMPLE}),
            SAMPLE.read_bytes(),
        )
        self.assertEqual(success["status"], 200)
        analyses = []
        model, reazon = bundled_models(SAMPLE.parent)
        if model and SAMPLE.is_file():
            for fields in (
                {"prompt": "雨が", "reading": "あめが"},
                {},
                {"reading": "あめが"},
            ):
                status, _, body = self.request(
                    "POST",
                    "/api/analyze?" + urlencode(fields),
                    SAMPLE.read_bytes(),
                    mora_model=model,
                    reazon_dir=reazon,
                )
                self.assertEqual(status, 200, body)
                analyses.append(json.loads(body))
        subprocess.run(
            ["node", Path(__file__).with_name("frontend.cjs")],
            input=json.dumps(
                dict(
                    config=config,
                    previews=previews,
                    silence=b64encode(silence).decode(),
                    failure=failure,
                    success=success,
                    analyses=analyses,
                )
            ),
            text=True,
            check=True,
            timeout=15,
        )

    def test_archive_is_microphone_only_and_retains_corrections(self):
        """One microphone take can have several readings. An ordinary upload stays private."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = "/api/analyze?" + urlencode({"prompt": EXAMPLE})
            data = SAMPLE.read_bytes()
            origin = "Origin: http://127.0.0.1:8765\r\n"
            take = "a" * 32
            header = f"X-Practice-Take: {take}\r\n"
            self.assertEqual(
                self.request("POST", path, data, origin, archive=root)[0], 200
            )
            self.assertEqual(
                self.request("POST", path, data, header, archive=root)[0], 403
            )
            self.assertEqual(list(root.iterdir()), [])
            for query in (path + "&target=H", path):
                status, _, body = self.request(
                    "POST", query, data, origin + header, archive=root
                )
                self.assertEqual(status, 422 if "target=" in query else 200)
                self.assertEqual(json.loads(body)["saved_take"], take)
            folder = root / take
            self.assertEqual(len(list(folder.glob("*.wav"))), 1)
            with wave.open(str(folder / "audio.wav")) as audio:
                self.assertEqual(audio.getframerate(), RATE)
                self.assertEqual(audio.getnchannels(), 1)
            records = [json.loads(p.read_text()) for p in sorted(folder.glob("*.json"))]
            self.assertEqual(len(records), 2)
            self.assertTrue(records[0]["error"])
            self.assertEqual(records[-1]["analysis"]["prompt"], EXAMPLE)

    def test_native_speaker_tag_is_private_take_metadata(self):
        """Both failed and corrected analyses retain the flag outside model inputs."""
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for code, flag in enumerate((True, False, None)):
                take = f"{code:032x}"
                headers = (
                    f"Origin: http://127.0.0.1:8765\r\nX-Practice-Take: {take}\r\n"
                )
                if flag is not None:
                    headers += f"X-Practice-Native-Speaker: {str(flag).lower()}\r\n"
                for target in ("H", ""):
                    query = urlencode(dict(prompt=EXAMPLE, target=target))
                    status, _, _ = self.request(
                        "POST",
                        "/api/analyze?" + query,
                        SAMPLE.read_bytes(),
                        headers,
                        archive=root,
                    )
                    self.assertEqual(status, 422 if target else 200)
                rows = [json.loads(p.read_text()) for p in (root / take).glob("*.json")]
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertIs(row.get("native_speaker"), flag)
                    self.assertNotIn("native_speaker", row["inputs"])

    def test_collection_saves_pcm_and_resumes_without_overwriting(self):
        """Another tab must not overwrite an accepted take, even at a new sample rate."""
        for endpoint in ("/api/takes", "/api/collect"):
            with self.subTest(endpoint=endpoint), TemporaryDirectory() as directory:
                self.check_take_session(endpoint, directory)

    def check_take_session(self, endpoint, directory):
        session = Collection(directory)
        status, _, body = self.request("GET", endpoint, collection=session)
        self.assertEqual(status, 200, body)
        first, second, *_ = json.loads(body)["remaining"]
        path = endpoint + "?id=" + first["id"] + "&rate="
        origin = "Origin: http://127.0.0.1:8765\r\n"
        with wave.open(str(SAMPLE)) as source:
            pcm = source.readframes(source.getnframes())
            rate = source.getframerate()
        self.assertEqual(self.request("POST", path + str(rate), pcm, origin)[0], 404)
        for request_origin in ("", "Origin: https://example.org\r\n"):
            self.assertEqual(
                self.request("POST", path + str(rate), pcm, request_origin, session)[0],
                403,
            )
        for invalid in (pcm[:100], pcm[:-1], bytes(len(pcm))):
            self.assertEqual(
                self.request("POST", path + str(rate), invalid, origin, session)[0],
                422,
            )
        status, _, reply = self.request("POST", path + str(rate), pcm, origin, session)
        self.assertEqual(status, 200, reply)
        self.assertEqual(json.loads(reply)["remaining"][0], second)
        resumed = Collection(directory)
        self.assertEqual(resumed.progress(), session.progress())
        self.assertEqual(
            self.request("POST", path + "48000", pcm[::-1], origin, resumed)[0], 409
        )
        manifest = Path(directory) / "manifest.jsonl"
        row = json.loads(manifest.read_text())
        self.assertEqual(row["prompt"], first["prompt"])
        with wave.open(str(manifest.parent / row["audio"])) as recording:
            self.assertEqual(recording.getframerate(), rate)
            self.assertEqual(recording.readframes(recording.getnframes()), pcm)

    def test_collection_keeps_last_round_separate_and_ungraded(self):
        """Every word repeats across splits regardless of prompt order or microphone rate."""
        with TemporaryDirectory() as directory:
            (Path(directory) / "speaker.json").write_text('{"native_speaker": false}')
            session = Collection(directory)
            for index, prompt in enumerate(session.progress()["remaining"]):
                rate = (16000, 48000)[index % 2]
                pcm = np.round(
                    1000 * np.sin(2 * np.pi * 220 * np.arange(rate // 2) / rate)
                )
                session.save(prompt["id"], rate, pcm.astype("<i2").tobytes())
            self.assertEqual(Collection(directory).progress()["remaining"], [])

            def read(name):
                return [
                    json.loads(line)
                    for line in (Path(directory) / name).read_text().splitlines()
                ]

            dev = read("dev.jsonl")
            test = read("test.jsonl")
            for row in dev + test + read("manifest.jsonl"):
                self.assertIs(row.get("native_speaker"), False)
            self.assertEqual(len(dev), 22)
            self.assertEqual(len(test), 11)
            self.assertEqual({row["round"] for row in dev}, {1, 2})
            self.assertEqual({row["round"] for row in test}, {3})
            rows = dev + test
            self.assertEqual(len({row["audio"] for row in rows}), 33)
            for row in rows:
                self.assertTrue(validate_labels(row))
                self.assertNotIn("observed_accent", row)
            for number in (1, 2):
                prompts = {row["prompt"] for row in dev if row["round"] == number}
                self.assertEqual(len(prompts & {row["prompt"] for row in test}), 10)
            examples = [
                row for row in rows if row["prompt"].replace("、", "") == EXAMPLE
            ]
            self.assertEqual(
                [row["reading"] for row in examples],
                ["すみませんちゅーもんもいいですか"],
            )

    def test_preview_uses_one_level_per_mora_and_respects_edits(self):
        """An override can change the contour, but ちゃ still takes a single beat."""
        for pattern in ("LHH", "HLL"):
            query = urlencode({"reading": "まっちゃ", "target": pattern.lower()})
            status, _, body = self.request("GET", "/api/preview?" + query)
            self.assertEqual(status, 200, body)
            plan = json.loads(body)
            self.assertEqual(plan["mora"], ["ま", "っ", "ちゃ"])
            self.assertEqual(plan["target"], pattern)
        query = urlencode({"reading": "まっちゃ", "target": "HLLL"})
        status, _, body = self.request("GET", "/api/preview?" + query)
        self.assertEqual(status, 422)
        self.assertIn("3 mora", json.loads(body)["error"])

    @unittest.skipUnless(has_frontend(), "requires pyopenjtalk-plus")
    def test_preview_splits_homophones_at_phrase_boundaries(self):
        """Rain and candy have opposite Tokyo melodies even with identical kana."""
        for words, patterns in [
            (["雨が", "飴が"], ["HLL", "LHH"]),
            (["飴が", "雨が"], ["LHH", "HLL"]),
        ]:
            query = urlencode({"prompt": "、".join(words) + "。"})
            status, _, body = self.request("GET", "/api/preview?" + query)
            self.assertEqual(status, 200, body)
            plan = json.loads(body)
            self.assertEqual(plan["mora"], list("あめがあめが"))
            self.assertEqual(plan["target"], "".join(patterns))
            self.assertEqual([p["offset"] for p in plan["phrases"]], [0, 3])
            self.assertEqual([p["text"] for p in plan["phrases"]], words)

    @unittest.skipUnless(
        mecari.available and SAMPLE.is_file(),
        "requires local Mecari, Node and the sample",
    )
    def test_sentence_guide_consistency(self):
        """Preview, tones and scoring must share the selected sentence plan."""
        query = urlencode({"prompt": EXAMPLE})
        status, _, body = self.request("GET", "/api/preview?" + query)
        self.assertEqual(status, 200, body)
        plan = json.loads(body)
        self.assertEqual(plan["target_source"], "Mecari estimate")
        self.assertEqual(
            "".join(p["text"] for p in plan["phrases"]), EXAMPLE.rstrip("？")
        )
        status, _, wav = self.request("GET", "/api/guide?" + query)
        self.assertEqual(status, 200, wav[:100])
        with wave.open(BytesIO(wav)) as audio:
            frames = len(plan["mora"]) * round(audio.getframerate() * MORA_SECONDS)
            frames += (len(plan["phrases"]) - 1) * round(audio.getframerate() * 0.12)
            self.assertEqual(audio.getnframes(), frames)
        status, _, body = self.request(
            "POST", "/api/analyze?" + query, SAMPLE.read_bytes()
        )
        self.assertEqual(status, 200, body)
        result = json.loads(body)
        for field in ("target", "target_source", "phrases"):
            self.assertEqual(result[field], plan[field])
        self.assertEqual(result["reading"], "".join(plan["mora"]))
        breaks = {p["offset"] for p in plan["phrases"]}
        self.assertFalse(
            any(pair["index"] + 1 in breaks for pair in result["feedback"])
        )

    @unittest.skipUnless(
        mecari.available and has_frontend(), "requires both sentence predictors"
    )
    def test_deck_reading_takes_precedence_over_automatic_prediction(self):
        """The chair prompt uses おりて. A different reading cannot supply the target."""
        from pitch_accent.mecari import mecari_phrases

        prompt = "椅子から下りてください"
        reading = "いすからおりてください"
        result = pitch_plan(prompt=prompt, reading=reading)
        self.assertEqual("".join(result["mora"]), reading)
        primary = "".join(k for _, group, _ in mecari_phrases(prompt) for k in group)
        if primary == "いすからくだりてください":
            self.assertEqual(result["target_source"], "Open JTalk estimate")
        with self.assertRaisesRegex(ValueError, "No matching pitch target"):
            pitch_plan(prompt=prompt, reading="ねこが")
        manual = pitch_plan(prompt=prompt, reading="ねこが", target="HLL")
        self.assertEqual(manual["target_source"], "Practice target")
        self.assertEqual(manual["target"], "HLL")

    @unittest.skipUnless(
        mecari.available and importlib.util.find_spec("unidic_lite"),
        "requires Mecari and UniDic",
    )
    def test_unique_word_targets_keep_dictionary_priority(self):
        """Adding contextual prediction must preserve the noun + が contrasts."""
        from unidic_lite import DICDIR

        for text, expected in [("箸が", "HLL"), ("橋が", "LHL"), ("端が", "LHH")]:
            plan = pitch_plan(prompt=text, dictionary_dir=DICDIR)
            self.assertEqual(plan["target_source"], "UniDic target")
            self.assertEqual(plan["target"], expected)

    def test_guide_playback_uses_the_target_shape_before_a_recording(self):
        """Homophone drills produce rising and falling WAV cues on the same reading."""

        def guide(reading, target):
            path = "/api/guide?" + urlencode({"reading": reading, "target": target})
            status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200, body[:80])
            self.assertEqual(headers["Content-Type"], "audio/wav")
            with wave.open(BytesIO(body)) as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getframerate(), RATE)
                signal = np.frombuffer(
                    audio.readframes(audio.getnframes()), dtype="<i2"
                )
            return signal.reshape(-1, round(MORA_SECONDS * RATE))

        def tones(signal):
            middle = signal[:, RATE // 25 : RATE // 7]
            return np.argmax(abs(np.fft.rfft(middle, axis=1)), axis=1)

        rain = tones(guide("あめが", "HLL"))
        candy = tones(guide("あめが", "LHH"))
        self.assertGreater(rain[0] / rain[1], 1.20)
        self.assertGreater(candy[1] / candy[0], 1.20)
        np.testing.assert_array_equal(rain, candy[[1, 0, 0]])
        closure = guide("まっちゃ", "LHH")
        self.assertFalse(closure[1].any())
        self.assertTrue(closure[2].any())

        path = "/api/guide?" + urlencode({"reading": "あめが", "target": "HL"})
        status, _, body = self.request("GET", path)
        self.assertEqual(status, 422)
        self.assertIn("3 mora", json.loads(body)["error"])

    @unittest.skipUnless(
        importlib.util.find_spec("onnxruntime")
        and (SAMPLE.parent / "models/context/encoder.onnx").is_file(),
        "requires the local context model and ONNX Runtime",
    )
    def test_recognition_survives_a_browser_reading_correction(self):
        """The prompt changes the alignment but cannot supply the recognized kana."""
        model = SAMPLE.parent / "models/context"
        status, _, body = self.request("GET", "/api/practice", mora_model=model)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(body)["recognition"])
        results = []
        for fields in ({}, {"prompt": EXAMPLE}, {"reading": "あめが"}):
            status, _, body = self.request(
                "POST",
                "/api/analyze?" + urlencode(fields),
                SAMPLE.read_bytes(),
                mora_model=model,
            )
            self.assertEqual(status, 200, body)
            results.append(json.loads(body))
        guess, prompted, mismatch = results
        self.assertFalse(guess["prompted"])
        self.assertTrue(prompted["prompted"])
        self.assertTrue(mismatch["prompted"])
        self.assertTrue(guess["recognized"])
        self.assertEqual(guess["reading"], guess["recognized"])
        self.assertEqual(prompted["recognized"], guess["recognized"])
        self.assertEqual(mismatch["recognized"], guess["recognized"])
        self.assertEqual(mismatch["reading"], "あめが")
        self.assertTrue(mismatch["alignment_warning"])
        self.assertIsNone(prompted["alignment_warning"])
        mora = prompted["mora"]
        self.assertTrue(
            any(a["end"] < 2.25 and b["start"] > 2.5 for a, b in zip(mora, mora[1:]))
        )

    @unittest.skipUnless(
        importlib.util.find_spec("onnxruntime")
        and importlib.util.find_spec("pyopenjtalk")
        and (SAMPLE.parent / "models/context/encoder.onnx").is_file()
        and (
            SAMPLE.parent / "models/reazon-k2/encoder-epoch-99-avg-1.int8.onnx"
        ).is_file(),
        "requires the local practice models",
    )
    def test_sentence_correction_keeps_the_recognizer_independent(self):
        """The two sides of the sample's long pause cannot form a pitch comparison."""
        mora_model, reazon_dir = bundled_models(SAMPLE.parent)
        self.assertEqual(reazon_dir, SAMPLE.parent / "models/reazon-k2")
        options = dict(mora_model=mora_model, reazon_dir=reazon_dir)
        results = []
        for params in ({}, {"prompt": EXAMPLE}, {"prompt": "雨が"}):
            status, _, body = self.request(
                "POST",
                "/api/analyze?" + urlencode(params),
                SAMPLE.read_bytes(),
                **options,
            )
            self.assertEqual(status, 200, body)
            results.append(json.loads(body))
        guessed, prompted, wrong = results
        self.assertTrue(guessed["transcript"])
        self.assertEqual(guessed["recognized"], wrong["recognized"])
        self.assertEqual(guessed["transcript"], prompted["transcript"])
        self.assertEqual(guessed["acoustic_reading"], wrong["acoustic_reading"])
        self.assertTrue(wrong["alignment_warning"])
        self.assertIsNone(wrong["pace"])
        self.assertTrue(all(m["pronunciation"] is None for m in wrong["mora"]))
        self.assertGreater(len(prompted["phrases"]), 1)
        self.assertGreater(
            prompted["pace"]["articulation"], prompted["pace"]["overall"]
        )
        self.assertTrue(prompted["feedback"])
        indices = {f["index"] for f in prompted["feedback"]}
        self.assertNotIn(4, indices)
        self.assertFalse(indices & {p["offset"] - 1 for p in prompted["phrases"]})
        self.assertTrue(all(m["pronunciation"] for m in prompted["mora"]))

    def test_sample_and_browser_upload_reach_real_pipeline(self):
        status, _, html = self.request("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn(b'id="record"', html)
        status, headers, sample = self.request("GET", "/sample.wav")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "audio/wav")
        status, _, data = self.request(
            "POST", "/api/analyze?" + urlencode({"prompt": EXAMPLE}), sample
        )
        self.assertEqual(status, 200, data)
        self.assertEqual(len(json.loads(data)["mora"]), 15)
