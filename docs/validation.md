# Verification

## Supplied recording

`japanese.wav` is a 5.294 s mono recording. Using the provided text and IPADIC pronunciation, the CLI returns 15 estimated mora intervals and 11 mora with measurable F0. The mora medians range from 90.0 to 170.1 Hz. The estimated speech begins at 1.021 s, after the startup transient. The interval after the first ん ends at 2.150 s and the following ちゅ starts at 2.570 s. Those edges are acoustic estimates. Waveform and spectrogram inspection independently show a large initial artifact and a quiet region around 2.2–2.57 s.

![Measured pitch by mora and over time](sample-contour.svg)

The pitch-by-mora panel uses equal mora spacing. The bottom panel uses recording time with alternating aligned mora shaded. Missing points represent a lack of sufficient voiced frames. The sample contains no manually annotated timing or accent reference, so the results demonstrate the analysis path and plausible timing around the quiet region. They leave individual mora accuracy and the intended lexical accents unverified.

## Prompt mismatch check

Before the duration guard, attaching the full sample to 雨が produced a pitch score and a coaching cue. The same request now returns an alignment warning, withholds coaching, and keeps the F0 timeline. The supplied sentence with its own prompt and a fast synthesized take of あめが remain eligible. Raw template distances overlapped for some matching and mismatching readings in this small experiment, so the guard uses only a large duration discrepancy. This comparison does not establish recognition accuracy.

## Frontend checks

The local server uses an explicit asset list in `pitch_accent/__main__.py`. Include new file types in the package data in `pyproject.toml`. The practice and collection pages bind controls by ID. Keep an ID on the element that owns its value or action as the layout changes. The two offline pages embed `pitch_accent/static/redline.css`, so keep that stylesheet free of network dependencies.

The standard suite checks both served pages for broken ID references, duplicate IDs, missing assets and incorrect media types. With Node 20 or later and jsdom installed, it also runs the practice scripts against responses from the HTTP handler. This covers drill selection, theme switching and the target curve after a silent upload. To run these checks from the project root without installing Node dependencies into the application, use a temporary directory.

```sh
deps=$(mktemp -d .frontend-check.XXXXXX)
npm install --prefix "$deps" --no-save --ignore-scripts jsdom@24.1.3
NODE_PATH="$PWD/$deps/node_modules" python3 -m unittest discover -s tests -p test_pipeline.py -v
rm -r -- "$deps"
```

For a browser check, try both themes above and below 740 px. Tab through the upload and recording controls and check that long phrases scroll within their charts. The DOM tests do not measure layout or exercise microphone permissions.

## Microphone countdown

1. With a prompt selected, press **Record** and grant microphone access. Check that the dimmed page stays behind the countdown and the sentence remains legible below the number. During warm-up, **Cancel** and Escape should each discard the take without sending an analysis request.
2. Let the countdown finish. Check that 3, 2 and 1 appear in order, then the dialog clears at **Speak now** and focus moves to **Stop recording**. The pitch guide should still show the same prompt.
3. Clear the prompt and start again. The previous sentence should be absent. Interrupt the microphone during warm-up and check that the dialog clears and a retry is possible.

## Reference visibility check

1. Select 雨が and wait for **Target pitch** to show HLL. Upload `japanese.wav` with this short prompt. The reference should stay visible above the alignment warning.
2. Start and stop recording without speaking. Check that the same HLL curve stays visible through analysis and any error message.
3. Select 飴が. The guide should change to LHH. Record the prompt and check that the new result appears under **Your pitch**, with the LHH guide still visible above it.
4. Clear the prompt and any overrides. The reference should disappear.

## Native speech

The [local CPU model](kokoro.md) ran in known-reading and blank-prompt modes. The [native benchmark](native-benchmark.md) compares both with the template. The same 174 test clips produced identical per-take evaluation reports on a repeat run. The supplied learner take triggered the open-recognition warning and remained usable with its prompt.

The template was also checked with a synthesized そして followed by よるでもひるでも after 380 ms and 900 ms gaps. The joins stayed at the て / よ boundary. A separate あめ and が test verifies that detaching the particle suppresses the grade. Short-path enumeration checks the vectorized DTW computation. Direct sums of squared differences check the FFT implementation used for pitch tracking.

The packaged HTTP handler processed an uncertain blank-prompt take of `japanese.wav`, then accepted a kana correction on the same bytes and returned 15 timed mora. A separate request exercised a known exact-match native example, Gongitsune 00068, from FLAC bytes with no prompt. This checks integration on a selected clip. The complete test book supplies the error rates.

## What passed

- The terminal recorder captured the supplied sample through a real file-backed ALSA input. The resulting WAV matched the input PCM byte for byte and returned 15 estimated mora.
- The CLI processed the supplied WAV and an FFmpeg-generated WebM/Opus copy using the same prompt.
- The actual HTTP handler served the page and sample and analyzed an audio upload through in-memory HTTP streams. It also generated pitch-guide WAVs before recording. Spectral checks found opposite pitch movements for the two あめが targets and a silent closure beat for っ.
- Separately synthesized Japanese mora with controlled pitch settings passed through decode, alignment, F0, and H/L estimation. The same はし audio preserved the flat/final ambiguity in isolation and selected the final accent when a low が followed. This checks acoustics and ambiguity handling on synthesized speech. Native and learner accuracy still need independent labels.
- A generated two-register signal with known fundamentals at 127 Hz and 251 Hz verified the F0 estimate and rejection of the intervening silence. A steady 105 Hz signal remained steady when its second harmonic became dominant. A separate 110 to 220 Hz octave jump stayed visible.
- The published kana CTC vocabulary uses a nonzero blank. A controlled ONNX graph ran through the real CPU runtime and CLI with the supplied WAV, supporting the ちゅー/ちゅう spelling pair and suppressing coaching for a deliberately contradicted 雨が prompt. The graph emits fixed test logits. This checks integration and decoding. Recognition accuracy still requires the pretrained checkpoint.
- Repeat-label CTC and pause-release tests failed as expected when those rules were disabled in temporary source copies.
- The deployment files passed Python lint and JavaScript syntax checks. The packaged wheel included the HTML, JavaScript and CSS.
- Controlled ZIPA token traces exercised the phone-to-mora alignment, including long-vowel marks, nasal allophones, affricates, and missing closures. The blank-prompt ZIPA tests also verify that the phonetic decoder proposes timed kana and abstains on unsupported phones. These checks cover the timestamp conversion and alignment after model inference.
- Real UniDic 2.1.2 yielded the three はしが patterns, suppressed a default for the ambiguous kana prompt, and provided both lexical alternatives for カタカナ. The CLI used the 橋が target on a local synthesized take.

```sh
python3 -m unittest discover -s tests -v
node --check pitch_accent/static/app.js
```

## Remaining verification

The [local benchmark](benchmarking.md) separates timing coverage, recognition and accent estimates. The [Kokoro benchmark](native-benchmark.md) includes native recognition, approximate timing spot checks and pitch consistency. The supplied recording has only a transcript reference.

This session's sandbox denies creating TCP listeners and blocked both Chromium and Firefox before either could show the practice page. Verify microphone permissions and rendering by launching the server from a normal desktop session. Hugging Face model pages were available to the research tool. The shell could not resolve their host and the sandbox rejected a request for unsandboxed network access. The kana CTC checkpoint and ZIPA model therefore need a local inference run. The [checkpoint verifier](models.md#check-a-local-checkpoint) reports known-reading and open-recognition results separately. Benchmarks against independently annotated examples are required before treating the output as reliable pronunciation assessment.
