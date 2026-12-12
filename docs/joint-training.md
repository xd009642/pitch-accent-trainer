# Training a general mora recognizer from scratch

The joint model in `models/joint/mora.npz` uses Kokoro, JSUT BASIC5000, JVS and Japanese FLEURS in one training run. The acoustic network starts with random weights. It has no personal recordings, pretrained acoustic weights or Common Voice training audio. The [earlier transfer experiment](fleurs-transfer.md) started from the Kokoro + JVS checkpoint and updated it on FLEURS with JVS replay. This comparison therefore changes the data mix, schedule and initialization together.

The acoustic model predicts mora. The [accent classifier](accent-experiment.md) stays separate. Neither an exact reading nor agreement with an automatic boundary establishes the correctness of a pitch accent judgment.

## Results

The joint model gave the lowest error on unseen JVS speakers and on held-out JSUT prompts. The natural-sampling FLEURS checkpoint still leads on Common Voice overall. For the learner's own short drills, keep using the [personal copy](fleurs-transfer.md). The app defaults and existing checkpoints are unchanged.

| Test set | Scored clips | Reference mora | Original JVS | Natural | Balanced | Joint |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Kokoro | 174 | 4,525 | 11.80% | 16.35% | 16.46% | 11.91% |
| JSUT | 424 | 11,545 | 17.64% | 17.96% | 17.33% | 7.97% |
| Strict JVS | 281 | 7,596 | 15.07% | 15.53% | 15.88% | 14.02% |
| FLEURS | 113 | 4,377 | 48.91% | 45.24% | 43.93% | 44.46% |
| Common Voice 25 | 7,569 | 139,920 | 55.89% | 50.10% | 50.29% | 50.75% |
| Common Voice unseen readings | 7,302 | 133,303 | 56.06% | 50.30% | 50.49% | 50.98% |
| Near 111 Hz | 310 | 5,905 | 55.22% | 50.18% | 50.03% | 49.53% |
| Near 111 Hz, unseen readings | 290 | 5,465 | 55.33% | 50.56% | 50.06% | 49.30% |

Percentages measure unprompted mora error. The Common Voice rows overlap. The app detected too little speech in 81 of 7,650 imported Common Voice clips and one of 114 FLEURS clips. Both datasets have automatically estimated readings. The other test sets had no exact training reading overlap under the checks below. JSUT has a single speaker present in training. In the strict JVS test, all 20 speakers and all 281 sentences are held out. Median and 90th percentile boundary errors stayed at 20 and 60 ms against the automatic JVS alignments.

We resampled contributors with replacement 5,000 times, seed 42, keeping all clips and paired predictions together. On JVS the joint model reduced error by 1.05 percentage points versus original JVS (95% interval 0.30 to 1.79). Across 2,140 Common Voice IDs it increased error by 0.65 points versus natural sampling (0.36 to 0.94). Among 310 IDs near the learner's pitch, joint minus balanced was −0.49 points (−1.62 to +0.64). That small apparent gain is inconclusive. The intervals reflect speaker sampling with fixed checkpoints, excluding variability across training seeds.

On the eleven third-round learner recordings the joint model made 45 edits over 48 mora, versus 42 for natural, 44 for balanced and five for the personal model. None of the four general models decoded a complete learner prompt correctly. With readings supplied, the joint model aligned all 48 mora, measured pitch on 32 and warned on four takes. On `japanese.wav` it made eight edits over 15 mora. The forced alignment raised no warning, so a clear warning field alone cannot verify a reading.

Use the joint model with the existing accent classifier from the project directory.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pitch_accent serve \
    --mora-model models/joint/mora.npz --accent-model models/jvs/accent.pt
```

The local directory `models/joint/` retains the model, preparation and training logs, per-clip guesses and prompted learner evaluation. See `results.json` there for model ordering, edit counts and checkpoint checksum, and `bootstrap.json` for paired intervals. The exported trigram scores matched all three comparison models exactly.

## Low-priority reproduction

Install the corpus and training extras, FFmpeg, libsndfile and MeCab with UTF-8 IPADIC. Use a fresh working directory on disk for corpus extraction. The CPU list below selects two logical CPUs on different physical cores of the training host. Check `lscpu -e=CPU,CORE` before using those indices on a different machine. The affinity and priorities apply to the child process tree, including audio decoding. They do not change the scheduler settings of other applications.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES="" MALLOC_ARENA_MAX=2
run_quiet_training() {
    nice -n 19 ionice -c 3 taskset -c 12,14 "$@"
}
work=models/joint-data
mkdir -p "$work/kokoro" "$work/jsut"
for split in train dev test; do
    run_quiet_training python3 -m pitch_accent.prepare_kokoro \
        ~/data/audio/kokoro-speech-v1_3-xlarge-flac --split "$split" > "$work/kokoro/$split.jsonl"
done
run_quiet_training python3 -m pitch_accent.prepare_jsut \
    ~/data/audio/jsut_ver1.1 ~/data/audio/jsut-label > "$work/jsut-all.jsonl"
run_quiet_training python3 -m pitch_accent.prepare_jvs ~/data/audio/jvs_ver1.zip \
    "$work/jvs" --jsut-manifest "$work/jsut-all.jsonl"
run_quiet_training python3 -m pitch_accent.prepare_asr fleurs \
    ~/data/audio/fleurs-ja "$work/fleurs" --long-train
run_quiet_training python3 - "$work" <<'PY'
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
rows = list(map(json.loads, (root / "jsut-all.jsonl").read_text().splitlines()))
for split in ("train", "dev", "test"):
    with (root / "jsut" / f"{split}.jsonl").open("w") as out:
        for row in rows:
            if row["split"] == split:
                print(json.dumps(row, ensure_ascii=False), file=out)
ids = {r["id"] for r in rows if r["split"] == "train"}
readings = {r["reading"] for r in rows if r["split"] == "train"}
with (root / "jvs/test.jsonl").open() as source, (root / "jvs/unseen.jsonl").open("w") as out:
    for row in map(json.loads, source):
        if row["subset"] == "nonpara30" and row["prompt_id"] not in ids and row["reading"] not in readings:
            print(json.dumps(row, ensure_ascii=False), file=out)
PY
run_quiet_training python3 -m pitch_accent.train_kokoro \
    "$work/kokoro/train.jsonl" "$work/kokoro/dev.jsonl" models/joint/retrained.npz \
    --jsut-train "$work/jsut/train.jsonl" --jvs-train "$work/jvs/train.jsonl" \
    --fleurs-train "$work/fleurs/train.jsonl" --limit 12000 --epochs 12 --threads 2
```

The [Kokoro recipe](kokoro.md) fixes the architecture, seed 42, AdamW schedule, augmentation and batch size of 32. The 12,000 clip limit applies only to Kokoro acoustics. Rebuilding the trigram prior from all 43,617 Kokoro training transcripts keeps the decoder comparable across models. The [FLEURS importer](japanese-asr.md) keeps the 827 extra training sentences longer than 48 mora intact. Each eligible FLEURS recording enters once per epoch. This preserves prompt diversity without oversampling a small number of lower-pitched voices. All corpora are sorted together by feature length and shuffled by batch. Minimum greedy error on the 129 Kokoro development clips selects the checkpoint, as in the earlier from-scratch runs.

## Evaluation protocol

Use the [ASR manifests](japanese-asr.md) for Common Voice. Keep both the unfiltered and unseen-reading results. Some Common Voice contributors read the same Japanese sentences as JSUT or JVS. A match means exact equality of the normalized kana reading against any supported training reading, including **all** Kokoro training transcripts used by the language model. Different readings for the same text can escape this check. No Common Voice audio entered training or checkpoint selection.

```sh
out=models/joint-check
mkdir -p "$out"
for corpus in kokoro jsut fleurs; do
    run_quiet_training python3 -m pitch_accent.benchmark_asr "$work/$corpus/test.jsonl" \
        models/jvs/mora.npz models/asr/transfer/natural.npz models/asr/transfer/balanced.npz \
        models/joint/mora.npz --workers 2 > "$out/$corpus.jsonl"
done
run_quiet_training python3 -m pitch_accent.benchmark_jvs "$work/jvs/unseen.jsonl" \
    --mora-model models/joint/mora.npz --workers 2 > "$out/jvs-unseen.json"
run_quiet_training python3 -m pitch_accent.benchmark_asr models/asr/cv25/test.jsonl \
    models/joint/mora.npz --workers 2 > "$out/cv25.jsonl"
run_quiet_training python3 -m pitch_accent.benchmark_asr recordings/learner-v1/test.jsonl \
    models/joint/mora.npz --workers 2 > "$out/learner.jsonl"
run_quiet_training python3 -m pitch_accent.evaluate recordings/learner-v1/test.jsonl \
    --mora-model models/joint/mora.npz > "$out/prompted.json"
```

The scorer counts insertions beyond the app's display limit. Sum edits over all scored utterances before dividing by the total number of reference mora. A failed speech detection removes a clip from every comparison. The Common Voice run reuses previous guesses from `models/asr/transfer/cv25.jsonl`, checking clip IDs, reference lengths and speech detection outcomes against the new file. Join the [nearby subset](japanese-asr.md#comparison-near-111-hz) on clip ID. For JVS, compare the nonparallel subset against `models/jvs/jvs-unseen.json` and the two `models/asr/transfer/jvs-*.json` files.

The joint training run loaded 12,000 Kokoro, 3,283 JSUT, 6,417 JVS and 1,286 FLEURS recordings. Eleven JSUT examples used unsupported tokens. Training took 29 minutes 37 seconds including feature computation. The 12 epochs accounted for 22 minutes 19 seconds. The final epoch gave the lowest greedy development error, 11.77%. The application uses a different decoder with the trigram prior.
