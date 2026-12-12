# Local benchmark

The evaluator runs the same audio analysis as the practice page. Use one JSON object per line. Audio paths can be absolute or relative to the manifest. A transcript-only row runs the pipeline without inventing timing or accent scores for that recording.

```json
{"id":"supplied-sample","audio":"japanese.wav","reading":"すみませんちゅーもんもいいですか"}
```

For labeled short takes, add `mora` with an ordered `kana`, `start`, and `end` for each mora. Use seconds from the start of the untrimmed WAV. Add `observed_accent` only when the realized accent has been reviewed. Use 0 for flat and a positive mora index for the drop location. Set `particle` to true when the final recorded mora is a particle. The accent index still refers to the word. Use `timing_source` to identify the annotation or aligner used for the reference boundaries.

```sh
python3 -m pitch_accent.evaluate manifest.jsonl
python3 -m pitch_accent.evaluate manifest.jsonl --zipa-dir models/zipa --recognize
python3 -m pitch_accent.evaluate manifest.jsonl --model-dir models/kana --recognize
```

Use the same manifest and recognition settings for comparisons. A model configured without `--recognize` receives the known reading for forced alignment. The kana CTC backend also exposes its unconstrained kana prediction. `--recognize` leaves the reading out of the analysis request and measures unconstrained recognition and timing on the same set.

- Timing reports median and 90th-percentile absolute boundary errors, alongside the number of scored and reference boundaries. Prediction timing contributes only when the predicted reading matches the reference and a mora has a nonempty interval. A missed mora reduces coverage.
- Kana and mora edit rates count substitutions, insertions, and deletions per reference unit. The report includes the number of returned predictions contributing to each rate. Malformed kana predictions may contribute to the kana rate without a parseable mora sequence.
- Accent scoring distinguishes a unique correct accent, ambiguity containing the reference, an incorrect accent, a reading mismatch, and abstention. With reference spans, the report also fits the accent from the same F0 track using those spans. This helps identify alignment as a contributor when the estimate improves with reference timing. Takes that fail analysis are included in error and abstention counts.
- The summary counts alignment warnings separately. Timing metrics still include the estimated intervals when they are present, so the benchmark can measure timing errors the practice page withheld.
- Separate timing summaries identify where the reference came from. Compare the manual and automatic timing groups directly to see how reference quality affects the numbers.

## Kokoro Speech

See [local training](kokoro.md) for the converter and [native speech results](native-benchmark.md) for reproducible measurements. Pass `--audio-root` to resolve relative paths under a corpus directory. Otherwise relative paths use the manifest directory. The coverage counts include all reference mora, with estimated nonempty and pitched intervals contributed only by matching readings. Clips with warnings still contribute to these diagnostic counts.

## Prepare JSUT BASIC5000

See [JSUT transfer](jsut.md) for download commands, reproducible partitions and the mixed-corpus training experiment.

Provide a local JSUT audio tree and a local `jsut-label` checkout. The exporter pairs recordings by utterance ID and uses `kana_level3`, the spoken transcription. It merges adjacent phonemes that share an HTS mora position, preserves pauses between utterance spans, converts 100 ns ticks to seconds, and records the HTS phrase annotations. Its checks reject incomplete phrases, overlapping time intervals, mismatched kana counts, and readings beyond the app's supported length. Skipped IDs and reasons appear on stderr. Compare the output with the upstream corpus and license before redistributing it. [JSUT label fields](https://github.com/sarulab-speech/jsut-label/tree/master/text_kana), [JSUT label provenance](https://github.com/sarulab-speech/jsut-label)

```sh
python3 -m pip install -e '.[corpus]'
python3 -m pitch_accent.prepare_jsut /path/to/jsut_ver1.1 /path/to/jsut-label > jsut.jsonl
python3 -m pitch_accent.evaluate jsut.jsonl --limit 25
```

The exporter stores the HTS accent field as `hts_accent` inside each phrase entry. JSUT's Julius-estimated times make this manifest useful for checking alignment against another aligner. A reference for realized lexical accent still requires independently reviewed audio; provide that separately for short takes.

## Smoke results

The supplied recording and three synthesized word-plus-particle takes all ran successfully. The synthetic takes used concatenated eSpeak mora with controlled H/L settings and recorded clip joins. The template baseline scored all three accent labels. The 18 timed boundaries had a 19.0 ms median and a 35.5 ms 90th-percentile error against those joins. Both synthesis and the template backend use eSpeak. These results exercise metric calculation and the audio-to-accent pipeline under controlled conditions. The supplied recording contributed zero reference boundaries and zero accent labels.

The [JSUT transfer experiment](jsut.md) covers the full local BASIC5000 import. Its [phrase benchmark](accent-experiment.md) compares internal drop positions with the HTS categories. These measurements cover a single native speaker.
