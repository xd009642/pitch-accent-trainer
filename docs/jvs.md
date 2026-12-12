# JVS speaker transfer

Does more speaker diversity help the recognizer on a new voice and a new sentence? This experiment adds JVS to Kokoro, keeps the Kokoro language model, and checks recognition, forced timing and accent classification separately. All paths below are relative to the project root except the downloaded corpora.

## Data and partitions

Use the [JVS v1 corpus](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus) at `~/data/audio/jvs_ver1.zip`. The archive contains 100 speaker directories. The normal-voice recordings for jvs006 and jvs028 have no full-context labels. The importer uses the 98 labeled speakers, reserving 10 for development and 20 for testing. The split uses a separate seed-42 shuffle of the sorted speaker IDs in each of the two groups in `gender_f0range.txt`, with 10 test and 5 development speakers per group. The resulting IDs are fixed in `pitch_accent/prepare_jvs.py`. Whisper and falsetto recordings are outside this run. Keep extracted audio local and check the archive's README for usage terms.

| Split | Speakers | Different prompts (nonpara30) | Shared prompts (parallel100) |
| --- | ---: | ---: | ---: |
| Training | 68 | 1,659 | 4,758 |
| Development | 10 | 277 | 700 |
| Test | 20 | 555 | 1,399 |

The 70 retained shared sentences recur across speakers. The other test sentences have no exact phonetic reading overlap with the Kokoro or JVS training data. Because the earlier JSUT-trained checkpoint has seen some of the source prompts, a stricter comparison also removes any test example sharing an ID or reading with the JSUT training split. That leaves 281 examples across all 20 test voices.

The importer reads the full-context phone labels in seconds, merges adjacent phones at the same HTS mora position and maps them to the recognizer vocabulary. It retains voiceless I/U as i/u, converts cl to っ and represents a repeated vowel phone within a phrase as ー. This convention can conflate adjacent identical vowels with a long vowel. Label errors can contribute to the reported recognition errors.

Of 12,734 full-context files, the importer skipped 256 training items sharing a held-out JSUT prompt, 2,719 readings longer than 48 mora, 403 unsupported phone groups, two incomplete accent phrases, one invalid っ placement and five alignments extending beyond the WAV. The split and filtering counts reproduced on a second extraction.

## Reproduce

Install the [training dependencies](kokoro.md#prepare-and-train), including PyYAML for JSUT preparation, and prepare the Kokoro manifests. The JVS output needs a new directory and about 2.7 GiB of disk space. The importer extracts only selected WAVs. Use the complete JSUT manifest so its development and test prompt IDs and readings can be excluded from JVS training.

```sh
export OMP_NUM_THREADS=1
mkdir -p models/jvs
python3 -m pitch_accent.prepare_jsut ~/data/audio/jsut_ver1.1 ~/data/audio/jsut-label \
  > models/jvs/jsut-all.jsonl
python3 -m pitch_accent.prepare_jvs ~/data/audio/jvs_ver1.zip models/jvs/data \
  --jsut-manifest models/jvs/jsut-all.jsonl
python3 -m pitch_accent.train_kokoro models/kokoro/train.jsonl models/kokoro/dev.jsonl \
  models/jvs/retrained.npz --jvs-train models/jvs/data/train.jsonl \
  --limit 12000 --epochs 12 --threads 5
```

The training set has 12,000 Kokoro and 6,417 JVS clips. JVS training reads the original 24 kHz mono PCM. A 30 ms window fits the existing 1,024-point FFT at that rate. The same 48 physical frequency bands are used at the 16 kHz inference rate. The 12-epoch training schedule and Kokoro development selection match the [earlier controls](jsut.md). Adding recordings increases the number of optimizer steps. JVS development speakers remain available for future tuning.

```sh
python3 -m pitch_accent.benchmark_jvs models/jvs/data/test.jsonl \
  --mora-model models/jvs/mora.npz > models/jvs/jvs-test.json
python3 -m pitch_accent.evaluate models/kokoro/test.jsonl \
  --mora-model models/jvs/mora.npz --recognize
python3 -m pitch_accent analyze japanese.wav --mora-model models/jvs/mora.npz
```

The JVS scorer counts all decoder edits, including insertions that push a guess over the practice interface's 48-mora limit. The decoder runs before the reference reading is used. Known-reading alignment is a separate measurement using that same audio. The timing report includes every boundary, even when coaching would be suppressed by an alignment warning. The reference itself is an automatic alignment. A smaller difference indicates closer correspondence to that aligner.

For the stricter comparison, generate a second manifest in the same directory as the test file and rerun the JVS scorer on it with each checkpoint.

```sh
python3 - <<'PY'
import json
from pathlib import Path
root = Path("models/jvs")
with (root / "jsut-all.jsonl").open() as source:
    training = [r for r in map(json.loads, source) if r["split"] == "train"]
ids = {r["id"] for r in training}
readings = {r["reading"] for r in training}
with (root / "data/test.jsonl").open() as source, (root / "data/unseen.jsonl").open("w") as out:
    for row in map(json.loads, source):
        if row["subset"] == "nonpara30" and row["prompt_id"] not in ids and row["reading"] not in readings:
            print(json.dumps(row, ensure_ascii=False), file=out)
PY
```

## Accent experiment

The automatic accent categories are shared text templates. All 70 retained parallel prompts had the same phrase boundaries and accent positions across their speakers. A separate comparison found 2,301 matching internal drop labels among 2,862 matching 2–9 mora phrase spans for the 697 training sentences with identical JSUT and JVS readings. Differences may come from the speaker, the annotation or both. This comparison cannot validate an individual JVS performance.

The JVS phrase exporter uses `template_drop` to keep these categories separate from `internal_drop` in the JSUT manual annotations. The alternative classifier uses four epochs of JVS pretraining and then the original 18-epoch [JSUT training recipe](accent-experiment.md) with a fresh optimizer. Only JSUT development loss selects the checkpoint. To run it, first follow the JSUT instructions to generate the three JSUT phrase files.

```sh
export OMP_NUM_THREADS=1
for split in train test; do
  python3 -m pitch_accent.phrase_data jvs "models/jvs/data/$split.jsonl" \
    > "models/jvs/phrases-$split.jsonl" || break
done
python3 -m pitch_accent.train_accent benchmark models/jsut/phrases models/jvs/retrained.pt \
  --jvs-train models/jvs/phrases-train.jsonl > models/jvs/retrained-accent.json
python3 -m pitch_accent.train_accent templates models/jvs/phrases-test.jsonl models/jvs/retrained.pt
```

### Accent results

JVS supplied 42,941 training phrase templates and 13,138 test phrase templates. The independent manual check uses the same 2,385 held-out JSUT phrases as the original classifier. Both classifiers receive phrase and mora times.

| Model | Exact JSUT drop position | Correct / issued at score ≥ 0.90 | Coverage |
| --- | ---: | ---: | ---: |
| Saved JSUT model | 2,053 / 2,385 (86.1%) | 1,392 / 1,441 (96.6%) | 60.4% |
| Fresh JSUT-only run | 2,060 / 2,385 (86.4%) | 1,429 / 1,476 (96.8%) | 61.9% |
| JVS then JSUT | 2,074 / 2,385 (87.0%) | 1,485 / 1,535 (96.7%) | 64.4% |

The saved checkpoint reproduced its previous results exactly. Retraining from scratch gave slightly different scores even with a fixed seed. Relative to the saved model, JVS pretraining corrected 108 phrases and lost 87. Resampling the 424 test utterances in pairs across models for 10,000 bootstrap draws (NumPy seed 42) gave a 95% interval from −0.25 to +2.05 percentage points for the accuracy change. The interval includes zero, and this test still has one speaker.

On the 3,526 nonparallel test phrases, agreement with JVS templates went from 66.3% to 67.5%. On the 9,612 shared-prompt phrases, agreement went from 63.3% to 67.9%. These are comparisons to automatic templates, with considerable text repetition. Neither is evidence of a particular accuracy on learner speech.

The local experimental weights are `models/jvs/accent.pt`. The two JSUT-only results are in `models/jsut/accent-results.json` and `models/jvs/jsut-retrain-results.json`. The alternative run and the template comparisons are in `models/jvs/accent-results.json`, `models/jvs/jsut-template-results.json` and `models/jvs/jvs-template-results.json`.

## Recognition results

The stricter subset covers 7,596 reference mora in 281 sentences from 20 speakers. Each of these sentences is outside the training prompt IDs and exact readings used by all three recognizers. The controls are the matched Kokoro checkpoint `models/jsut/kokoro-control.npz` and the Kokoro + JSUT checkpoint `models/jsut/mixed.npz`.

| Training data | Strict subset edits | Strict mora error | All 555 nonparallel | 1,399 shared |
| --- | ---: | ---: | ---: | ---: |
| Kokoro | 4,536 | 59.7% | 60.2% | 66.9% |
| Kokoro + JSUT | 2,007 | 26.4% | 26.4% | 37.8% |
| Kokoro + JVS | 1,145 | 15.1% | 15.3% | 16.7% |

The JVS checkpoint improved on the JSUT checkpoint for all 20 test speakers in the strict subset. Individual mora error rates ranged from 9.9% to 20.7%. Both models had zero forced-alignment warnings on that subset. They both had a 20 ms median and 60 ms 90th percentile absolute boundary difference against the automatic labels. The recognition improvement did not translate into a corresponding improvement on these timing measures.

On the other test corpora, the JVS checkpoint made 534 edits over 4,525 Kokoro mora (11.8%) and 2,037 over 11,545 JSUT mora (17.6%). The JSUT speaker was absent from its training set. On the supplied `japanese.wav`, it made 13 edits over 15 mora. The guess triggered an uncertainty warning and forcing the intended reading also triggered an alignment warning. Generalization to studio speakers and to this learner recording are separate issues.

The stored checkpoint is `models/jvs/mora.npz`. The per-speaker reports use `*-test.json` and `*-unseen.json` under `models/jvs/`. The other corpora and the learner take are in `models/jvs/transfer.json`.

## Practice interpretation

With the JVS recognizer forcing the known JSUT test readings and the original phrase membership supplied, two unsupported readings left 2,376 phrases. On these timings the original accent classifier matched 1,977 labels (83.2%). The JVS-pretrained classifier matched 2,003 (84.3%). Its 0.90 cutoff retained 1,342 predictions with 1,288 correct (96.0% at 56.5% coverage). Both accent classifiers had seen the JSUT speaker. These results isolate the use of automatic mora times within known phrases. They do not measure free-form segmentation or performance on an unseen learner.

See `models/jvs/jsut-jvs-timing.json` and `models/jvs/jvs-jvs-timing.json`. To reproduce, follow [replacing the timings](accent-experiment.md#replacing-the-timings) using `models/jvs/mora.npz` and evaluate each accent checkpoint on that same manifest.

For a new voice, the [practice commands](usage.md#try-the-multi-speaker-checkpoints) let you select the new models explicitly. For the supplied learner take, use a known prompt and the earlier Kokoro + JSUT model. A useful next evaluation would collect prompted learner recordings across microphones and speakers before changing the default.
