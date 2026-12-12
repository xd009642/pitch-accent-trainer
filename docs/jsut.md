# JSUT transfer experiment

[JSUT v1.1](https://sites.google.com/site/shinnosuketakamichi/publication/jsut/) contains ten hours of 48 kHz read speech from one woman. The separate [jsut-label](https://github.com/sarulab-speech/jsut-label) annotations cover BASIC5000. The phonetic and prosodic annotations are manual and the Julius timings are automatic. Check the original terms before sharing data or derived files.

## Download

Run in a network-enabled shell. The 2.7 GB archive can resume after interruption. The [publisher's Google Drive mirror](https://drive.google.com/file/d/1f7bIQfwWdFOxeaYzs5Cw-HTcA8uwQ8qp/view?usp=drive_open) is an alternative if the main host is unavailable. Save it as `~/data/audio/jsut_ver1.1.zip` and continue from the unzip step.

```sh
mkdir -p ~/data/audio
cd ~/data/audio &&
curl -fL --retry 3 -C - -O https://ss-takashi.sakura.ne.jp/corpus/jsut_ver1.1.zip &&
unzip -nq jsut_ver1.1.zip &&
git clone --depth 1 https://github.com/sarulab-speech/jsut-label.git
```

## Split before training

From the project directory, with PyYAML installed, prepare manifests using [the BASIC5000 importer](benchmarking.md#prepare-jsut-basic5000). Inspect any skipped IDs on stderr. The normalized spoken reading keeps repeated sentences in one partition, even if punctuation changes. The first four SHA-256 bytes of its UTF-8 encoding, read big-endian modulo ten, give bucket 0 for test, 1 for development and 2–9 for training. These are local experimental partitions. All three have the same speaker.

```sh
mkdir -p models/jsut
for split in train dev test; do
  python3 -m pitch_accent.prepare_jsut ~/data/audio/jsut_ver1.1 \
    ~/data/audio/jsut-label --split "$split" > "models/jsut/$split.jsonl" || break
done
```

Start by running the existing checkpoint on development audio without the transcript. Keep this result as a measure of transfer to the new speaker.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.evaluate models/jsut/dev.jsonl \
  --mora-model models/mora.npz --recognize > models/jsut/baseline-dev.json
```

## Compare acoustic models

Prepare the [Kokoro manifests](kokoro.md#prepare-and-train) first. The additional option loads JSUT training WAVs through the same FFmpeg 16 kHz decoder as microphone audio. Feeding 48 kHz directly into the feature extractor would truncate the 30 ms window at 1,024 samples. The loader rejects held-out readings and logs unsupported mora before omitting those rows. Check the omissions for systematic differences in transcription.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.train_kokoro \
  models/kokoro/train.jsonl models/kokoro/dev.jsonl models/jsut/mixed.npz \
  --limit 12000 --epochs 12 --threads 5 --jsut-train models/jsut/train.jsonl
```

The limit applies to Kokoro. The run adds all supported JSUT training examples, keeps the Kokoro language model and selects the checkpoint using Kokoro development error. This measures the effect of additional acoustic data with more optimizer steps. To control for implementation differences, train a second checkpoint using the same command without `--jsut-train` and a separate output filename.

Compare development results first. After fixing the recipe, compare both checkpoints on the same two held-out sets.

```sh
for corpus in jsut kokoro; do
  for model in models/mora.npz models/jsut/mixed.npz; do
    OMP_NUM_THREADS=1 python3 -m pitch_accent.evaluate "models/$corpus/test.jsonl" \
      --mora-model "$model" --recognize > "models/jsut/$corpus-$(basename "$model" .npz)-test.json"
  done
done
```

Compare mora error rates alongside successful takes and reference-unit counts. The mixed model has heard the JSUT speaker. A gain there may be speaker adaptation. Recheck `japanese.wav` and collect independent learner examples before drawing conclusions about learner speech. These runs train a mora recognizer. The HTS accent fields are retained for analysis and never supplied as CTC targets.

## Local data check

The run used JSUT v1.1 and jsut-label revision `1978271ca6212e1ea742da8f149160f5679e8971`. The importer retains the original `kana_level3` and maps を to お and づ to ず in the recognition reading only when the corresponding phone labels are /o/ and /zu/. This matters for 2,235 instances of を. Splitting uses the resulting phonetic reading.

The importer accepted 4,156 of 5,000 utterances. Of those excluded, 843 exceeded 48 mora and one had unsupported っ placement. The split yielded 3,294 training utterances, 438 development and 424 test. The mora trainer used 3,283 training WAVs after skipping 11 with tokens outside its fixed vocabulary. The accent classifier can use the separate annotations for those examples. There was no exact normalized reading overlap between the JSUT training and test partitions, or between one corpus's training readings and the other's test readings.

See [accent results](accent-experiment.md) for the separate pitch model.

## Local recognition results

Both new runs used 12 epochs, five CPU threads, matched Kokoro development selection and the same language model. The acoustic control is `models/jsut/kokoro-control.npz` and the mixed checkpoint is `models/jsut/mixed.npz`. The original `models/mora.npz` is unchanged. For recognition, no reading or prompt went to the decoder. The following numbers use the same 421 JSUT test utterances with predictions from all three checkpoints, all 174 Kokoro test utterances, and one learner take.

| Model | JSUT edits / 11,402 mora | Kokoro edits / 4,525 mora | Learner edits / 15 mora |
| --- | ---: | ---: | ---: |
| Original | 7,018 (61.6%) | 507 (11.2%) | 14 |
| Kokoro control | 7,086 (62.1%) | 489 (10.8%) | 10 |
| Mixed | 867 (7.6%) | 523 (11.6%) | 12 |

Three control guesses and one original guess exceeded the practice tool's 48-mora limit. The mixed recognizer returned a guess for all 424 JSUT recordings, with 874 edits over 11,545 mora. The per-run counts over all returned predictions are in `models/jsut/recognition-results.json`. To reproduce the matched subset, intersect the take IDs with a `mora` result from each evaluation run before summing edits and reference lengths.

The JSUT speaker appeared in mixed training. The improvement on that speaker did not carry over to the Kokoro book or the supplied learner take compared with the matched control. All three guesses on `japanese.wav` triggered uncertainty warnings. With the prompt, each model aligned all 15 mora without an alignment warning. The sentence includes several phrases, so no single-word accent was assigned. Use a known prompt for practice and assess additional speakers before switching the default model.
