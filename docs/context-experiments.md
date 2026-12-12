# Longer context and frozen speech features

These experiments measure unprompted Japanese mora recognition. They do not evaluate pitch accent. The pitch-matched target is approximately 20% edit error on the fixed [310 Common Voice recordings](japanese-asr.md#comparison-near-111-hz). At 5,905 reference mora, 20% corresponds to 1,181 edits. Each contributor supplies one recording. The sample matches the learner's pitch range but differs in rate, speaking style and recording conditions.

## Extending the local network

We repeated the [4,096-clip pilot](autoresearch.md) on six CPU cores with seed 42, 128 channels, five residual blocks, learning rate 0.002 and dropout 0.1. Dilation changes both three-tap convolutions within each block, with factors 1, 1, 2, 4, 2. The nominal input span grows from 45 to 85 ten-millisecond feature frames. The recurrent experiment inserts one bidirectional LSTM with 64 units per direction and layer normalization before the output projection. Each model sees the same four passes and 512 optimizer steps. All scores below are greedy development error percentages.

| Model | Parameters | Kokoro | JSUT | JVS | FLEURS | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Matched control | 540,020 | 23.12 | 19.94 | 25.22 | 58.14 | 31.60 |
| Dilated | 540,020 | 21.48 | 18.99 | 23.27 | 54.83 | 29.64 |
| Bidirectional LSTM | 639,604 | 25.91 | 23.44 | 29.05 | 56.87 | 33.82 |

The dilated network led on all four corpora. The recurrent network predicted blanks throughout its first development pass. These short experiments measure learning within a fixed budget. The earlier full run showed that pilot gains can disappear with more training. The experimental networks are only used for training comparisons. The ordinary NumPy exporter assumes undilated kernels.

## Transfer from a phone recognizer

The local [AnySpeech ZIPA small CR-CTC model](https://huggingface.co/anyspeech/zipa-small-crctc-300k) is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We exposed the tensor before the final phone projection in the ONNX graph and left the pretrained weights frozen. The original file at revision `2f458a4dd4102d49d2c7e54d9ccf69c660866256` has SHA-256 `b7955abbf80065fdeeb90e80fe4e76c6e61f59a305b6015c48e34d7375f91e69`. Other exports may use different graph names or shapes.

The [ZIPA paper](https://aclanthology.org/2025.acl-long.961.pdf) lists Japanese FLEURS and Common Voice training speech in its appendix. We cannot rule out overlap between upstream training and individual evaluation clips or contributors. No Common Voice or learner audio enters local fitting, principal component estimation or development selection. The Common Voice results describe this checkpoint on this benchmark. For a separate check we use the existing strict JVS holdout with 20 speakers and 281 utterances.

The encoder consumes 80 log mel bands every 10 ms with a 25 ms Povey window, 20–7,600 Hz range, symmetric edge padding and no dither. The features matched independent Lhotse 1.33.0 output for a Japanese recording within 0.00016 absolute error. The largest difference from the corresponding reference ZIPA phone log probabilities was 0.000016. All 57 frame winners agreed.

A first probe trained a three-block, 128-channel head on 512 FLEURS utterances with all 512 encoder dimensions. The best greedy development mean was 93.83%. A second probe used all 3,283 eligible JSUT training clips plus the same FLEURS sample. It projected the encoder to 96 partially whitened components, used 96 channels and three residual blocks, and reached 12.77% after seven epochs. The change involved training data, projection and optimization together. This comparison cannot isolate their individual effects.

The mixed run uses 2,048 Kokoro clips from the end of the joint model's 12,000-clip training pool, all 3,283 eligible JSUT clips, 6,417 JVS clips and 1,286 FLEURS clips. Taking a smaller slice keeps Kokoro from dominating training. The projection uses every other frame from a fixed random training sample of 150 JSUT and 150 FLEURS recordings. We divide each retained component by its eigenvalue raised to 0.3. ZIPA already emits a frame every 20 ms, so the head uses stride one. Training uses length-sorted batches of 32, AdamW, a peak rate of 0.003 with cosine decay to 0.0003, dropout 0.1 and seed 42. The lowest mean of the four greedy development errors selects the epoch. The original Kokoro trigram prior is shared across models.

## Reproduction

Start with the four corpus directories from [joint preparation](joint-training.md#low-priority-reproduction). Use the training and CTC dependencies plus ONNX for the one-time graph export. Install FFmpeg and set `work` to the prepared directory. Keep the embedding cache on disk. Use a new output and cache directory on the first run.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export OMP_WAIT_POLICY=PASSIVE CUDA_VISIBLE_DEVICES=""
export work
python3 - <<'PY'
from pathlib import Path
import os
import torch
from pitch_accent.autoresearch import context_pilots, corpus
torch.set_num_threads(6)
pilot, _, dev = corpus(Path(os.environ["work"]))
context_pilots(pilot, dev, Path("models/repeat-pilots"))
PY

hf download anyspeech/zipa-small-crctc-300k model.onnx \
    --revision 2f458a4dd4102d49d2c7e54d9ccf69c660866256 --local-dir models/zipa-original
python3 -m pitch_accent.train_zipa "$work" "$work/embeddings" models/repeat/mixed \
    --source models/zipa-original/model.onnx --threads 3
```

For another head on the same recordings, omit `--source`, reuse the cache and choose another directory alongside `mixed`. Keep the same encoder, manifests and audio when reusing features. The training environment may use a different Python installation from inference. Using an existing cache requires only the training dependencies. The feature cache stores float16 frames. Evaluation uses full-precision encoder output, applies the usual speech detector and counts all insertion errors even when a prediction exceeds the interface length limit.

## Improving decoding

The mixed model selected epoch seven, with greedy development errors of 11.69%, 4.30%, 5.05% and 19.30% in Kokoro, JSUT, JVS and FLEURS order. Its mean was 10.08%. The earlier joint model scored 19.88% on the same four development splits.

For subsequent decoder comparisons we used all 61 FLEURS development recordings and the first 70 eligible development rows each from Kokoro, JSUT and nonparallel JVS. The encoder needs some signal on both sides of an emission. Adding 120 ms of silence at each edge reduced errors in every group early in training. After seven passes we tested windowing and gain on that same development sample.

| Input | Kokoro | JSUT | JVS | FLEURS |
| --- | ---: | ---: | ---: | ---: |
| Speech interval with silence at the edges | 8.72 | 4.40 | 5.97 | 16.12 |
| Entire take with edge silence | 8.20 | 3.08 | 4.47 | 15.38 |
| Entire take with edge silence and gain adjustment | 8.06 | 3.02 | 4.31 | 15.50 |
| Same with recurrent language scores | 6.83 | 3.08 | 3.69 | 14.08 |

We estimate a single gain from the detected speech interval, targeting RMS 0.08 in normalized waveform units. We retain the full recording. The voice detector still determines eligibility. Combining acoustic scores after 0.91× and 1.09× resampling increased error on all four groups versus using the original speed. Small changes to timing can shift CTC emissions away from each other.

The language model has two 160-unit LSTM layers and a 96-dimensional embedding. Each corpus contributes unique supported training readings, with 43,553 Kokoro, 3,279 JSUT, 1,728 JVS and 747 FLEURS sequences. Within each pass, repeat JSUT twice and FLEURS three times. Choose the best average next-token cross entropy across the four development corpora, reached at pass 12. The decoder combines 0.5 times the recurrent log score, 0.25 times the trigram log score and an insertion bonus of 3.0. We tested six settings on development data. The recurrent model advances on new mora, and scores the end of the sentence. Blanks and held frames do not advance it. The search keeps ten paths and prunes frame scores more than eight below the maximum.

The optional spelling predictor learns from estimated IPADIC readings of training text only. It examines up to four preceding and three following mora to choose between ー and a compatible written vowel. We use it only when one spelling exceeds 98% of the smoothed probability. It never sees the evaluation prompt and leaves the number of mora unchanged. Different corpora represent long vowels differently, even for acoustically similar sequences. The spelling result is a separate prediction under the original edit metric.

## Replicate the additional experiments

The second acoustic head uses the first 2,048 Kokoro rows, all eligible JSUT, and nonparallel JVS plus FLEURS, each of the latter two with one extra perturbed copy per utterance. This produces 11,221 training clips. It uses 128 partially whitened components from 120 training recordings per corpus, a 96-channel convolutional network with four residual blocks at dilation factors 1, 1, 2 and 4, and seed 43. The added recordings include speed changes between 0.88× and 1.12×, synthetic reverberation, colored noise and restricted bandwidth. This run changes several variables at once. It tests the recipe as a whole.

Run these commands after the earlier preparation. For the augmentation step the Python environment needs both Torch and ONNX Runtime. The decoder only needs NumPy, FFmpeg and ONNX Runtime once the weights have been exported. MeCab with UTF-8 IPADIC is required to rebuild the optional spelling table.

```sh
python3 -m pitch_accent.train_mora_lm "$work" models/repeat/language.npz
python3 -m pitch_accent.long_vowels "$work" \
    ~/data/audio/jsut_ver1.1/basic5000/transcript_utf8.txt models/repeat/spelling.json.gz
python3 -m pitch_accent.train_zipa "$work" "$work/embeddings" models/repeat/robust \
    --augmented-cache "$work/augmented" --dropout 0.15 --lr 0.0025 --threads 7
```

## Final comparison

The second acoustic head selected pass seven with mean greedy development error of 9.05%. It also led the first head when both used the recurrent decoder on the smaller development sample, 6.60% versus 6.92%. Averaging their frame scores equally made that worse at 9.41%. Even when they agree on the reading, CTC heads can place a mora at different times.

For the final model we generated up to ten paths per head and pooled the distinct candidate readings. Each head independently scores each candidate by summing over all its CTC alignments. The log scores receive weights of 0.625 for the second head and 0.375 for the first head. Add 0.7 times the combined language and insertion score, including sentence end. Two small development sweeps selected these weights at 6.19% mean error. Both heads use the same frozen encoder output. No reference reading, speaker identity or pitch estimate is needed to decode.

The table reports unprompted mora error percentages. The first column is the [earlier wider refined model](autoresearch.md), the previous best on the pitch-matched group. All three new columns use full recordings with gain adjustment and edge padding. The last two columns use identical acoustic candidates and scores. Only the last column applies the optional training-text spelling predictor.

| Set | Clips | Earlier | Second head | Both heads | Both with IPADIC spelling |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common Voice near 111 Hz | 310 | 48.59 | 22.10 | 21.54 | 20.64 |
| Near 111 Hz, unseen readings | 290 | 48.76 | 22.56 | 22.09 | 21.12 |
| Common Voice overall | 7,569 | 48.92 | 23.03 | 22.29 | 21.50 |
| Common Voice unseen readings | 7,302 | 49.14 | 23.30 | 22.56 | 21.72 |
| FLEURS | 113 | 46.84 | 13.32 | 12.84 | 11.93 |
| Strict JVS | 281 | 13.65 | 4.04 | 3.45 | 4.33 |
| JSUT | 424 | 8.15 | 3.12 | 2.58 | 3.69 |
| Kokoro | 174 | 11.38 | 8.38 | 7.65 | 7.98 |

The Common Voice rows overlap. The unseen-reading filter uses the same training reading list as the joint experiment. All 81 previous Common Voice speech detection exclusions and one FLEURS exclusion were retained. No long predictions or empty guesses were dropped. We repeatedly measured the pitch-matched benchmark during research, so a fresh speaker sample would provide a stronger independent estimate.

The paired result on the fixed pitch group is 1,272 edits in the general mode or 1,219 with IPADIC spelling, compared with 2,869 previously. The latter matched 56 complete clips. The 95% bootstrap interval is 18.19% to 23.17% for the spelling-enabled result, with a reduction of 26.10 to 29.86 percentage points versus the previous model. We resampled contributors 5,000 times with seed 42. This quantifies sampling variability for fixed checkpoints. The automatic readings themselves can contain errors.

On the 11 learner drills the earlier wider refined model made 45 edits over 48 mora. The second head made eight, the pair made 13 and the personal model made five. On `japanese.wav` the earlier model made seven edits over 15 mora, the second head made three and the pair made four. Learner data was excluded from training and development selection. Keep the personal model for these familiar drills.

## Practice timing

The [practice app](usage.md#try-the-local-recognizer) aligns the selected reading against the second head's emissions on the full recording. The input has 120 ms of padding per side. After subtracting this padding, the median signed boundary error was −50 ms on 277 JVS development recordings. We add 50 ms before clipping spans to the original recording. On 281 strict JVS test clips with 7,596 mora, median absolute boundary error was 20 ms and the 90th percentile was 40 ms. These are forced alignments against automatic timings, measured before the app's optional final-vowel extension. They do not measure accent accuracy.

## A second pass shifted by 10 ms

The encoder emits every 20 ms. Adding 10 ms of silence to the left changes which samples land in each frame. Pool the candidate readings from both passes, average their acoustic log scores and apply the language score once. The original 0.7 language weight gave the best mean across FLEURS development with IPADIC spelling and JVS development with phonetic spelling. We fixed this weight before testing. Run the paired benchmark below with `--shift` to reproduce the second pass.

| Held-out recordings | Spelling | One pass | Two passes |
| --- | --- | ---: | ---: |
| Common Voice near 111 Hz | IPADIC | 20.64% | 20.07% |
| Common Voice near 111 Hz | Phonetic | 21.54% | 20.97% |
| FLEURS | IPADIC | 11.93% | 11.77% |
| Strict JVS | Phonetic | 3.45% | 3.41% |
| Learner drills | Phonetic | 13/48 | 16/48 |

On the 310 contributors near 111 Hz, the second pass reduced IPADIC edits from 1,219 to 1,185. It helped 46 clips and hurt 28. The paired 95% bootstrap interval for the reduction was 0.14–1.01 percentage points with 5,000 contributor resamples and seed 42. Both passes matched 56 full clips each. The app uses one pass to keep latency down and avoid the regression on the 11 learner drills. The per-clip comparison and independent MP3 rerun are in `models/integration/near-views.jsonl` and `models/integration/near-verified.jsonl`.

## Use the local models

From the project root, the following runs the second head alone on the learner sample. The local Python 3.13 environment in `models/context/runtime` includes NumPy and ONNX Runtime. FFmpeg must be on the path.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
models/context/runtime/bin/python -m pitch_accent.zipa_mora \
    models/context/robust japanese.wav --language models/context/fusion/language.npz
```

To run both heads and reproduce the pitch-matched benchmark with IPADIC spelling, use

```sh
models/context/runtime/bin/python -m pitch_accent.zipa_mora \
    models/context/robust models/asr/cv25/nearby-test.jsonl \
    --language models/context/fusion/language.npz --rescore models/context/fusion \
    --spelling models/context/spelling.json.gz --workers 5
```

Use an audio file in place of the manifest for a single kana prediction. Omit `--spelling` for general recognition, especially against JSUT, JVS and Kokoro labels. For a fresh training run substitute `models/repeat/robust` and `models/repeat/mixed` for the two head directories and use the language and spelling files from `models/repeat`.

Per-recording predictions are in `models/context/pair/`, including `near-verified.jsonl` from a direct rerun on the original MP3s. The other prediction files include both heard and dictionary-style readings. The original neural and personal checkpoints were left in place. The encoder graph in `models/context/encoder.onnx` was generated locally by adding an output to the pinned graph. The reproduction code uses the optional ONNX Python package for this step. The local run used an equivalent edit of the serialized graph because that package was unavailable.

## ReazonSpeech comparison

The research runner uses the three int8 graphs and vocabulary from [ReazonSpeech K2 v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2/tree/main). The checkout uses revision `291488c8151be24d7da4bf7af26e533fad96e407`. After `git lfs pull`, run `sha256sum -c models/reazon-k2/checksums.sha256` from the repository root to check the three graphs and vocabulary. To reproduce the original download independently, use the pinned revision.

```sh
hf download reazon-research/reazonspeech-k2-v2 --revision 291488c8151be24d7da4bf7af26e533fad96e407 \
    encoder-epoch-99-avg-1.int8.onnx decoder-epoch-99-avg-1.int8.onnx \
    joiner-epoch-99-avg-1.int8.onnx tokens.txt --local-dir models/reazon-k2
```

For the local suite, run the following from the project root. The runner waits up to 90 minutes for the three graphs. It writes predictions to a timestamped directory under `models/reazon/`. Only start another copy if the previous one has finished or stopped.

```sh
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    taskset -c 0,2,4,6,8,10,12,14 nice -n 10 \
    models/context/runtime/bin/python -u models/reazon/run.py >>models/reazon/run.log 2>&1
```

The suite compares greedy decoding and beam width four on the 61 FLEURS development clips. It selects the lower total edit count with ZIPA fallback, breaking ties in favor of greedy. It then runs that setting on the 310 pitch-matched clips, the learner sample and drills, FLEURS test and overall Common Voice test. The output includes standalone and fallback scores. For a single comparison with both search widths, supply a fresh output path.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 models/context/runtime/bin/python \
    -m pitch_accent.reazon models/reazon-k2 models/asr/cv25/nearby-test.jsonl \
    models/context/pair/near.jsonl models/reazon/near-both.jsonl
```

Only audio enters the transducer. The decoder emits at most one symbol per frame, following the [icefall offline transducer interface](https://github.com/k2-fsa/icefall/blob/master/egs/librispeech/ASR/zipformer/onnx_pretrained.py). MeCab converts the predicted text to kana. We use the same scored clip IDs as the single-pass ZIPA comparison. If pronunciation conversion fails, the standalone score counts every reference mora as deleted and the fallback score uses ZIPA with IPADIC spelling. Overlong readings count in full. Since reference and predicted readings use the same dictionary on Common Voice and FLEURS, correctly recognizing a word can conceal a pronunciation difference. These scores alone cannot establish the quality of learner feedback.

### Combining kana readings

For a single recording, run both models on audio alone. This uses the local `models/context` checkpoint and spelling table.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 models/context/runtime/bin/python \
    -m pitch_accent.reazon models/reazon-k2 japanese.wav
```

The JSON field `top_transcript` is the highest-scoring text from ReazonSpeech. The field `reading` is the final kana prediction. They can disagree. For example, the learner recorded 飴が. The leading text was 雨か and the final reading was あめが. A correct reading here says nothing about whether the accent distinguished candy from rain.

The three int8 graph hashes matched the local Hugging Face metadata for revision `291488c8151be24d7da4bf7af26e533fad96e407`. All weights stayed frozen. On 2,451 development mora, greedy decoding made 38 edits. Search widths 4, 8 and 16 made 22, 25 and 25 edits. Adding 120 ms of silence to both edges at width four made 22 edits.

We kept width four. Convert each surviving text to kana with IPADIC, retrying unresolved Latin letters in full-width form. Add the probabilities of different texts that produce identical kana. From each resulting log probability subtract the mora edit distance to the independent single-pass ZIPA dictionary prediction. Use ZIPA alone if no surviving text converts. We tried penalties of 0, 0.25, 0.5, 1 and 2 per edit and observed 22, 23, 23, 19 and 20 edits respectively on FLEURS development. We fixed the penalty at 1 before scoring the new combination on the test sets. We had already inspected the first comparison on the pitch-matched group, including conversion failures, so the new result is exploratory.

For a benchmark with cached ZIPA predictions, add `--widths 4 --rerank` and use a fresh output path. Each line records the original, fallback and combined edit counts. The reference is only used to score the predictions.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 models/context/runtime/bin/python \
    -m pitch_accent.reazon models/reazon-k2 models/asr/cv25/nearby-test.jsonl \
    models/context/pair/near.jsonl models/reazon/near-repeat.jsonl --widths 4 --rerank
```

### Results on the fixed pitch group

The final decoder made 541 edits across 5,905 reference mora on 310 contributors near 111 Hz. The 9.16% estimate has a 95% bootstrap interval of 6.88–11.72% from 5,000 paired contributor resamples with seed 42. There were 196 exact clips. Compared with the single-pass ZIPA dictionary output, 214 clips improved and 20 worsened. Only one needed a full ZIPA fallback. Running both networks directly on each MP3 reproduced the predictions made with cached ZIPA readings.

| Procedure | Edits | Mora error |
| --- | ---: | ---: |
| ZIPA with dictionary spelling | 1,219 | 20.64% |
| ZIPA with dictionary spelling and a second pass | 1,185 | 20.07% |
| ReazonSpeech, first text only | 676 | 11.45% |
| First text with ZIPA fallback | 584 | 9.89% |
| Pool kana and retry full-width letters, zero agreement weight | 574 | 9.72% |
| Pool kana and apply the ZIPA agreement score | 541 | 9.16% |

The 22 clips with at least 50% error account for 265 of the 541 edits. These include a sequence of counters decoded as a single large number and several recordings where both models disagree substantially with the supplied prompt. These clips remain in the score. We have no independent human adjudication of what was spoken.

On the learner's `japanese.wav`, the combined reading matched all 15 reference mora. Eight of 11 short drills matched exactly with five edits over 48 mora. The three remaining errors were ちゅーもんも → きゅーぶんの, ねこが → ねこか and えきまであるきます → えきまだあるきます. These examples illustrate why the app still offers editing and keeps the recognized reading separate from the prompt.

### Long-vowel diagnostic

In 75 JVS clips and 109 JSUT clips the combined reading differed from the speech labels only in the use of a long mark versus a compatible vowel. A separate diagnostic replaced the combined reading with phonetic ZIPA only when both had the same number of mora and every disagreement was a long mark versus a compatible vowel after an identical mora. This reduced errors from 239 to 198 on JVS and from 379 to 313 on JSUT. It increased errors from 541 to 556 on pitch-matched Common Voice and from 124 to 129 on FLEURS. We kept the original combined readings for all headline scores.

### Generalization checks

| Set | Clips | ZIPA | ReazonSpeech | With ZIPA fallback | Combined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Common Voice near 111 Hz | 310 | 20.64% | 11.45% | 9.89% | 9.16% |
| Common Voice overall | 7,569 | 21.50% | 11.35% | 10.61% | 10.20% |
| Common Voice excluding the pitch group's contributors and readings | 6,153 | 21.80% | 11.78% | 11.04% | 10.61% |
| FLEURS | 113 | 11.93% | 3.45% | 3.45% | 2.83% |
| Strict JVS | 281 | 3.45% | 5.46% | 3.42% | 3.15% |
| JSUT | 424 | 2.58% | 5.80% | 3.60% | 3.28% |
| Learner drills | 11 | 27.08% | 10.42% | 10.42% | 10.42% |

The ZIPA column uses the original single pass with dictionary spelling on Common Voice and FLEURS, and phonetic spelling on JVS, JSUT and learner drills. Both combination methods use the dictionary version of ZIPA throughout. Common Voice overall includes the other two Common Voice rows. The separate subset excludes any contributor ID or exact reading represented among the 310. This checks generalization beyond that group within the existing benchmark. It does not establish independence from pretraining.

We retained the earlier 81 Common Voice and one FLEURS speech detection exclusions. On 139,920 scored Common Voice mora, the combined decoder made 14,265 errors. It matched 5,111 entire clips and needed a full ZIPA fallback on 20. The 95% interval was 9.24–11.18%, resampling all recordings of a contributor together. On the 1,830 contributors outside the pitch group after filtering readings it was 9.55–11.74%. The first-choice text matched across both runs for every scored clip. We independently recounted the edits using a bit-vector implementation of Levenshtein distance.

As a separate diagnostic, grouping individual clips by measured F0 gave 7.29% on 1,796 clips at 101–121 Hz and 11.67% on 2,800 clips at 180 Hz or higher. Here a contributor may supply multiple clips in multiple bands. The 49 clips without F0 remain in the overall score. The fixed 310-speaker sample additionally requires a matching speaker median, removes Common Voice 8 matches and takes one clip per person. Among contributors with a consistent reported gender, male/masculine and female/feminine groups scored 18.21% and 11.21% respectively. Differences in prompts, audio, sample composition and missing tags prevent a causal interpretation.

The local records are in `models/reazon/20261212T191628Z/` and `models/reazon/refined/`. The latter includes the audio-only predictions, development sweeps, `verified.json` and `groups.json`. Reproduce the paired checks from the project root with `PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 models/context/runtime/bin/python models/reazon/verify.py`. The [practice server](usage.md) uses the combined recognizer when both models are installed. The robust ZIPA head supplies independent acoustic evidence and mora alignment.
