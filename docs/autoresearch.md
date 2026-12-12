# Searching for a CPU mora recognizer

The search in `pitch_accent/autoresearch.py` compares changes to the general recognizer against the [joint training recipe](joint-training.md). It starts each trial with random acoustic weights. The trigram prior, input bands, time stride, vocabulary, speed and frequency augmentation, optimizer family and data partitions stay fixed. No learner audio, Common Voice recordings or test manifests enter the search.

## Decision rule

Score each trial after its last epoch by the arithmetic mean of four greedy development mora error rates. Within a corpus, sum edits and reference mora before dividing. Weight the four corpora equally to expose losses in one domain even when another provides more development audio. JVS uses nonparallel prompts from development speakers. FLEURS uses the trimmed development clips. Kokoro and JSUT follow the joint training loader. Development decoding uses padded batches without a language prior. The held-out comparison uses individual recordings and the application's trigram decoder, so these two scores need not agree.

Each pilot sees the same 4,096 training clips for four epochs, 512 updates at batch size 32. The seed-42 sample includes 2,240 Kokoro, 576 JSUT, 1,024 JVS and 256 FLEURS recordings. Sample within each training pool before sorting into length batches. Taking the first few thousand rows after sorting would bias the pilot toward shorter utterances.

1. Compare 96 channels and five residual blocks against 128 channels and five blocks, then 96 channels and seven blocks. All use peak learning rate 0.003 and dropout 0.1.
2. On the leading shape, test peak rates 0.002 and 0.0045. AdamW follows cosine decay to a tenth of each initial rate.
3. On the best configuration so far, test dropout 0.05 and 0.2. Ties at any stage prefer fewer trainable parameters.
4. Retrain the best nonbaseline recipe from scratch on all 22,986 clips for 12 epochs. Even if the baseline wins the pilots, this checks the strongest challenger at full scale. Compare the final development mean to the existing joint checkpoint, which also came from epoch 12. The search never overwrites that checkpoint or changes application defaults.

A short run rewards early convergence. This sequence tests one direction at a time and may miss interactions between width, depth and optimization. A single seed cannot quantify training variance. Parameter counts cover the acoustic model during training, including normalization. Checkpoint sizes also include the unchanged trigram prior.

## Pilot results

These are development mora error percentages after four pilot epochs. The order follows the search. Eleven JSUT training recordings and one development recording contained unsupported mora, leaving 3,283 and 437 respectively. The other development groups had 129 Kokoro clips, 277 JVS clips and 61 FLEURS clips.

| Channels × blocks | Peak rate | Dropout | Kokoro | JSUT | JVS | FLEURS | Mean | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 96 × 5 | 0.003 | 0.10 | 24.48 | 22.49 | 27.66 | 60.06 | 33.67 | 82 |
| 128 × 5 | 0.003 | 0.10 | 23.54 | 21.17 | 26.24 | 57.12 | 32.02 | 120 |
| 96 × 7 | 0.003 | 0.10 | 23.25 | 21.23 | 26.48 | 57.73 | 32.17 | 104 |
| 128 × 5 | 0.002 | 0.10 | 23.36 | 20.09 | 24.85 | 57.57 | **31.47** | 117 |
| 128 × 5 | 0.0045 | 0.10 | 23.25 | 21.29 | 26.01 | 57.32 | 31.97 | 120 |
| 128 × 5 | 0.002 | 0.05 | 23.12 | 20.01 | 25.38 | 58.18 | 31.67 | 122 |
| 128 × 5 | 0.002 | 0.20 | 23.98 | 20.86 | 26.11 | 59.45 | 32.60 | 127 |

Increasing width reduced pilot error on all four corpora. The deeper alternative was close at 424,244 parameters versus 540,020 for the wider model and 312,884 for the baseline. The lower peak rate helped the wider model most on JSUT and JVS. Neither dropout change improved the average.

## Full-budget development results

| Model | Kokoro | JSUT | JVS | FLEURS | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Joint, 96 × 5 | 11.77 | 7.55 | 11.23 | 48.96 | **19.88** |
| Candidate, 128 × 5 | 11.38 | 6.29 | 10.23 | 52.31 | 20.05 |
| Joint after refinement | 11.98 | 7.71 | 11.13 | 49.61 | 20.11 |
| Candidate after refinement | 11.72 | 6.87 | 10.48 | 52.26 | 20.33 |

The 128-channel model with learning rate 0.002 and dropout 0.10 finished its twelve epochs in 33 minutes 16 seconds. The whole search through that point took 54 minutes 54 seconds on two low-priority logical CPUs, including feature extraction, pilots and development evaluation. The original model retained the lowest mean. The larger model improved three of four development scores, but its 3.35-point FLEURS regression outweighed those gains under equal weighting. This full-budget comparison changes width and learning rate together.

The FLEURS regression motivated a second stage before test evaluation. We gave both full models the same three extra passes on a mixture with a larger proportion of FLEURS. Each pass used all 1,286 eligible FLEURS recordings, a seed-42 sample of 1,024 nonparallel JVS recordings, the first 768 Kokoro training rows and the first 512 supported JSUT training rows. Both started from exported weights with normalization statistics fixed. We used the existing feature augmentation, batches of 16 and AdamW with cosine decay from 0.00006 to 0.000012. Each model's best extra pass was the third. Neither beat its starting point. The refinement stage took 4 minutes 15 seconds.

## Confirmation and held-out results

We repeated the width comparison on the same pilot data with training seed 43. At a rate of 0.003, widening reduced development error from 33.02% to 31.70%. At 0.002, it reduced error from 33.26% to 31.64%. Width helped early convergence under both seeds. The learning-rate effect was much smaller and depended on width. These four additional pilots ran on six cores alongside the two-core evaluation and did not change the selection.

The table shows held-out unprompted mora error in percent from the [joint evaluation protocol](joint-training.md#evaluation-protocol). The four models use identical trigram scores. Common Voice and FLEURS use automatic readings. Common Voice subsets overlap. A single JSUT speaker supplies both training and test speech.

| Sample | Scored clips | Joint | Wider | Joint refined | Wider refined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Kokoro | 174 | 11.91 | 11.27 | 12.64 | 11.38 |
| JSUT | 424 | 7.97 | 7.22 | 8.57 | 8.15 |
| Strict JVS | 281 | 14.02 | 13.48 | 14.72 | 13.65 |
| FLEURS | 113 | 44.46 | 46.04 | 44.62 | 46.84 |
| Common Voice 25 | 7,569 | 50.75 | 50.33 | 49.91 | 48.92 |
| Common Voice unseen readings | 7,302 | 50.98 | 50.56 | 50.17 | 49.14 |
| Near 111 Hz | 310 | 49.53 | 49.57 | 48.87 | 48.59 |

Against the original joint checkpoint, the refined wider model reduced Common Voice error by 1.83 percentage points. A paired bootstrap over 2,140 contributors gave a 95% interval of 1.58 to 2.09 points. Against the equally refined smaller network, the reduction was 0.99 points (0.75 to 1.24). On the 310 contributors near the learner's pitch the interval for the change versus the original spanned −2.09 to +0.15 points. Use 5,000 resamples and seed 42. These intervals describe speaker variability for fixed checkpoints. They exclude training variability.

All four models had median and 90th percentile JVS boundary errors of 20 and 60 ms against automatic timings. The four columns made 45, 51, 48 and 45 edits respectively over 48 learner mora. Insertions count. On `japanese.wav` they made eight, nine, eight and seven edits over 15 mora. For the learner's practice, the [personal model](fleurs-transfer.md) still has the strongest evidence. These tests do not measure pitch accent accuracy.

The exported file grew from 3.55 to 4.39 MB. With one BLAS thread, a forward pass on cached features of trimmed `japanese.wav` took a median 1.76 ms for joint and 2.57 ms for wide. We warmed each model once and rotated their order across 60 trials per model. This excludes decoding, feature extraction, alignment and pitch analysis.

The original checkpoint remains the development winner. The local directory `models/research/run01/` contains the wider `candidate.npz`, the two refined models, per-clip predictions, `search.json`, `confirmation.json`, `refinement.json` and `comparison.json`. The comparison stores interval rows in order for wide, refined joint and refined wide versus original, then refined wide versus refined joint. To try the strongest Common Voice result locally, run

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pitch_accent serve \
    --mora-model models/research/run01/finalist-refined.npz --accent-model models/jvs/accent.pt
```

## Run or resume

Follow [joint data preparation](joint-training.md#low-priority-reproduction) through generation of the four train/dev pairs. Prepare a working directory on disk and keep its manifests and audio in place during the search. The same section defines the low-priority shell function, CPU affinity and environment variables for this machine. Only the original joint checkpoint is needed as a comparator.

```sh
out=models/research/reproduction
run_quiet_training python3 -u -m pitch_accent.autoresearch \
    "$work" models/joint/mora.npz "$out" --threads 2
```

Choose a fresh output directory. To resume an interrupted search, repeat the same command with `--resume`. The process rebuilds the in-memory feature set, skips completed trials and restarts a partial trial from its fixed seed. It verifies the base checkpoint and the train/dev manifest bytes. Keep the same code, dependencies and underlying audio when resuming. No network service or scheduler is required.

The search writes `search.json` atomically after each trial and exports the full-size candidate as `candidate.npz`. Existing checkpoints without architecture metadata retain the original shape. New checkpoints with a different shape record the channel count and residual block count, so NumPy inference and PyTorch personalization can reconstruct the model. The acoustic score stride remains 20 ms.

The optional refinement stage uses the same arguments and requires a completed search. It records both starting points and every subsequent development score in `refinement.json`. Its checkpoint field includes the possibility that no further training helped. The two refined files retain the best extra pass for each shape even if the original did better.

```sh
run_quiet_training python3 -u -m pitch_accent.autoresearch \
    "$work" models/joint/mora.npz "$out" --threads 2 --refine
run_quiet_training python3 -m pitch_accent.benchmark_asr models/asr/cv25/test.jsonl \
    "$out/candidate.npz" "$out/baseline-refined.npz" "$out/finalist-refined.npz" \
    --workers 2 > "$out/cv25.jsonl"
```

To repeat the seed-43 confirmation with up to eight physical cores on the training machine, keep the thread environment from joint preparation and run the following command. The training seed changes independently of the pilot sample. The original confirmation decoded contiguous JSUT manifest chunks in parallel and merged them in order before the stable length sort. The loader below decodes serially. Changing the thread count can also change numerical results.

```sh
taskset -c 0,2,4,6,8,10,12,14 python3 - "$work" <<'PY'
from pathlib import Path
import sys
import torch
from pitch_accent.autoresearch import Recipe, corpus, trial

torch.set_num_threads(8)
pilot, _, dev = corpus(Path(sys.argv[1]))
for lr in (0.003, 0.002):
    for width in (96, 128):
        _, report = trial(Recipe(width=width, lr=lr), pilot, dev, 4, "check", seed=43)
        print(report)
PY
```
