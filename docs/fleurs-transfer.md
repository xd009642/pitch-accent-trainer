# FLEURS transfer and pitch balance

For this learner, the new personal copy made five mora edits on the third round, down from nine. Keep the original JVS model for JVS-like speech. The models are opt-in. To try the personal copy locally, run from the project directory and open [the practice page](http://127.0.0.1:8765).

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pitch_accent serve \
  --mora-model models/asr/transfer/personal.npz --accent-model models/jvs/accent.pt
```

Check the kana before interpreting an unprompted take. For pitch practice, select a drill or enter the intended reading. The model still made three unflagged incorrect guesses in eleven takes.

## Training and selection

We used [Japanese FLEURS](japanese-asr.md) for additional acoustic training. The app's 48-mora display limit would discard 827 otherwise usable training recordings. The training importer keeps those recordings whole. The 15-second audio limit remains in place. Of 2,292 training recordings, 345 exceeded that duration, 623 had unresolved readings, and 38 contained unsupported tokens. The remaining 1,286 span 747 sentence IDs and 3.67 hours. None of their estimated readings matched the imported FLEURS development or test readings, JVS development or test readings, or the Common Voice 25 app subset.

Both runs started from `models/jvs/mora.npz` and kept its trigram prior and folded normalization statistics fixed. The natural arm used every FLEURS training clip once per epoch. The balanced arm used 643 clips per epoch from each side of a 150 Hz threshold applied to the median voiced F0 in each clip. This separates the range around the learner's 111 Hz from much of the available training speech. There were 229 clips below the threshold and 1,057 at or above it. Within each band, draw without replacement until that band is exhausted, then reshuffle. FLEURS has no usable speaker IDs here, so balancing recordings may repeat the same voice.

Each arm also drew the same 1,286 examples per epoch from 1,659 JVS nonparallel training utterances to retain earlier skills. Both used seed 42, six epochs, length-sorted batches of 16, speed and frequency augmentation, CTC and AdamW with cosine decay from 0.00015 to 0.00003. The two runs took about 152 seconds combined on four CPU threads including loading and pitch estimation.

Choose the lowest sum of greedy development mora error rates over the 61 trimmed FLEURS clips and 277 JVS nonparallel recordings. Include the starting checkpoint as epoch zero. Development uses padded batches and greedy decoding. Test scores below use individual recordings with the app's trigram decoder. The development winner determined the base for personalization before evaluating the new checkpoints on test audio.

| Model | Epoch | FLEURS dev | JVS dev |
| --- | ---: | ---: | ---: |
| JVS | 0 | 54.26% | 12.19% |
| Natural | 5 | 48.55% | 11.94% |
| Balanced | 6 | 47.70% | 11.77% |

## Recognition on held-out recordings

All models decode before seeing the reading. Each rate is total edits divided by total reference mora, including insertions past the 48-mora display limit. The FLEURS and Common Voice references are automatic IPADIC readings. They can disagree with correct speech. A single training seed and the small differences between sampling strategies warrant caution.

| Sample | Scored clips | Reference mora | JVS | Natural | Balanced |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLEURS test | 113 | 4,377 | 48.91% | 45.24% | 43.93% |
| Strict JVS test | 281 | 7,596 | 15.07% | 15.53% | 15.88% |
| Common Voice 25 | 7,569 | 139,920 | 55.89% | 50.10% | 50.29% |
| Common Voice 25 excluding CV8 duplicates | 6,437 | 115,077 | 57.55% | 51.95% | 52.22% |
| One clip per contributor near 111 Hz | 310 | 5,905 | 55.22% | 50.18% | 50.03% |

Speech detection excluded one of 114 FLEURS test clips and 81 of 7,650 imported Common Voice clips for all three models. The [nearby subset](japanese-asr.md#comparison-near-111-hz) contains one 49-mora JVS prediction previously rejected by the app. It adds 18 edits over 45 reference mora. All other 309 JVS scores reproduced exactly. The last two rows overlap the full Common Voice row. All Common Voice recordings remained evaluation-only.

Across 2,140 scored Common Voice contributor IDs, the balanced model reduced error by 5.60 percentage points against JVS. A paired bootstrap resampling contributors with all their clips gave a 95% interval of 5.32 to 5.89 points of improvement. On the nearby subset the balanced model's advantage over natural sampling was 0.15 points, with an interval from −0.80 to +1.11 points. We used 5,000 resamples per comparison and seed 42. These intervals describe variation across contributors for the fixed checkpoints. They do not measure variation across training runs. Both arms include JVS replay and additional optimizer steps. The experiment isolates the sampling contrast, while the improvement against the base could come from several changes together.

On the [strict JVS test](jvs.md), all three models had median and 90th percentile boundary errors of 20 and 60 ms against automatic alignments. The small recognition regression on this set is a reason to keep the JVS checkpoint.

### Common Voice by pitch and metadata

| Clip group | Clips | JVS | Natural | Balanced |
| --- | ---: | ---: | ---: | ---: |
| Median F0 below 125 Hz | 2,888 | 55.42% | 49.56% | 49.29% |
| 125 to below 150 Hz | 1,240 | 53.64% | 48.57% | 48.67% |
| 150 to below 200 Hz | 1,184 | 55.94% | 50.23% | 50.40% |
| 200 Hz and up | 2,208 | 56.98% | 50.83% | 51.70% |
| Female/feminine tag | 1,182 | 59.26% | 52.62% | 53.41% |
| Male/masculine tag | 985 | 62.77% | 57.24% | 57.23% |
| Teens | 604 | 69.83% | 65.37% | 65.87% |
| Twenties | 2,725 | 61.77% | 56.09% | 56.27% |
| Thirties | 191 | 51.12% | 44.46% | 44.93% |

The pitch groups use per-clip medians. Another 49 scored recordings had no measurable F0. The remaining rows use reported tags with at least 100 clips. Many contributors supplied no demographics. Prompt mix differs, with median lengths of 13, 14 and 18 mora in the three age groups shown. Individual contributors can supply multiple clips. These are descriptive differences and cannot identify age or gender as the cause. The two training strategies give similar results near the learner's register.

## Personal adaptation

The [personal training procedure](learner-benchmark.md) used the same first 22 recordings, seed and 330 steps on the balanced base. Round three remained outside all updates. Ten prompts repeat from earlier rounds and only the last sentence is new. All takes are from one session.

| Model | Round three edits / 48 | Exact readings / 11 | Native check edits / 714 | japanese.wav edits / 15 |
| --- | ---: | ---: | ---: | ---: |
| JVS | 57 | 0 | 85 | 13 |
| Natural | 42 | 0 | 93 | 9 |
| Balanced | 44 | 0 | 94 | 8 |
| Earlier personal | 9 | 6 | 293 | 3 |
| New personal | 5 | 7 | 328 | 2 |

The new personal copy got すみません and 注文も right. It inserted い in 切手が, guessed さんなが for 魚が and ななが for 花が, and heard きまたあるきます for えきまであるきます. Only 花が triggered a warning. On `japanese.wav` it heard すませらちゅーもんもいいですか. A separate take of this sentence was in round one, so this is a familiar-prompt check. Recognition does not establish how the learner pronounced each mora.

The native check uses the first three nonparallel development recordings for each JVS speaker in manifest order. In a separate pilot, we trained on round one and evaluated on round two, then reversed the rounds. Adding one random JVS nonparallel training clip with equal CTC weight per step reduced native errors from 572 to 190 across the two runs, but increased short-word errors from 9 to 23 over 78 reference mora. The personal checkpoint uses the learner-only adaptation procedure.

With the correct kana supplied, the new personal copy measured pitch on 32/48 mora versus 33/48 previously. The same JVS accent classifier produced identical candidate sets on all eleven prompts, including six abstentions. There are no independently verified learner accent labels. An improvement in pitch judgments remains unproven.

## Reproduce

Install the corpus and training extras and follow [Japanese ASR downloads](japanese-asr.md) and [JVS preparation](jvs.md#reproduce), including the strict `unseen.jsonl` manifest. The extended FLEURS import and trainer each require a new output directory. Both use local data. The existing app manifests remain usable for evaluation.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
run=models/asr/reproduction
python3 -m pitch_accent.prepare_asr fleurs ~/data/audio/fleurs-ja \
  models/asr/fleurs-long --long-train
python3 -m pitch_accent.train_fleurs models/jvs/mora.npz \
  models/asr/fleurs-long models/jvs/data "$run"
python3 -m pitch_accent.adapt_mora "$run/balanced.npz" \
  recordings/learner-v1/dev.jsonl "$run/personal.npz"

for corpus in fleurs cv25; do
  python3 -m pitch_accent.benchmark_asr "models/asr/$corpus/test.jsonl" \
    models/jvs/mora.npz "$run/balanced.npz" "$run/natural.npz" > "$run/$corpus.jsonl"
done
for model in balanced natural; do
  python3 -m pitch_accent.benchmark_jvs models/jvs/data/unseen.jsonl \
    --mora-model "$run/$model.npz" > "$run/jvs-$model.json"
done
python3 -m pitch_accent.benchmark_asr recordings/learner-v1/test.jsonl \
  models/jvs/mora.npz "$run/balanced.npz" "$run/natural.npz" \
  models/learner/mora.npz "$run/personal.npz" > "$run/learner.jsonl"
```

The measured checkpoints, per-recording guesses, alignment reports, pitch comparison and contributor summary are under `models/asr/transfer/`. Epoch scores are in `models/asr/transfer.log`. In each benchmark JSONL, exclude rows with an `error` field, sum each model's `edits` under `predictions` and divide by the sum of `mora` over the same rows. Join on `id` to the input manifest and the Common Voice audit for subgroup analysis. Keep the personal weights and reports local.
