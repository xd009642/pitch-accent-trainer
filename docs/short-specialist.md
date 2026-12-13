# Short utterance recognition experiment

This is an offline comparison of Japanese mora recognizers. The app continues to use the original recognizer. The [practice scoring changes](acoustics.md#pronunciation-evidence-and-rate) use the original weights. The comparison uses the [short word crops](short-words.md) and additional speech separated by naturally occurring pauses.

## Training data

Use the complete JSUT BASIC5000 manifest and the original JVS v1 ZIP. The pause extractor takes whole runs of two to six mora separated by at least 100 ms, cuts halfway through the surrounding pauses and preserves recording edges. It admits short phrases, including particles. A run starting with っ or ー or ending with っ is excluded. Check pause length on the sample clock because timestamp subtraction can move a gap just below the cutoff.

The split holds out JVS speakers. Only JSUT training sentences and JVS training speakers supply extra training audio. Parallel JVS scripts are excluded from development and test. Exclude held-out source scripts and full readings before sampling and cap pause training data at five examples per reading. The extracted word itself can recur. The base models already have their own training histories.

| Split | Fixed crops after speech detection | Simulated microphone clips | Runs between pauses or recording edges |
| --- | ---: | ---: | ---: |
| Train | 3,442 | 3,443 per seed | 1,041 |
| Development | 584 | 584 | 79 |
| Test | 1,193 | 1,193 | 168 |

The 1,041 training runs cover 724 readings. There are 529 JVS nonparallel, 180 JVS parallel and 332 JSUT clips. Forty-nine share the same source, starting mora and reading as a retained fixed training crop. No training source prompt ID appeared in either evaluation split. The conditions overlap and their results should be reported separately.

The margins condition replaces just the known 200 ms of synthetic padding on either side of a crop with independently sampled 40–1,150 ms margins. The channel condition also varies playback rate from 0.82 to 1.14, adds room reflections with probability 0.65, mixes pink noise at 14–38 dB relative to speech RMS and varies the high-pass and low-pass cutoffs. Resampling changes pitch and tempo together. The seed and crop ID determine the transformations independently of processing order.

## Protocol

Freeze the ZIPA encoder and its linear feature projection. Initialize the trainable network from the robust head, including the folded batch normalization and dilation schedule. Zero the padded tail after each hidden convolution. Without masking, bias from padded frames can leak into valid frames through later convolutions, changing the result for the same clip depending on its batch neighbours.

Use CTC, AdamW, gradient norm limit 5, seed 42 and length-sorted batches of 32 shuffled as batches. Evaluate every epoch, including the starting checkpoint. The selection metric averages mora error rate and the fraction of clips with any error, then averages the three development conditions equally. Greedy decoding counts individual token insertions even when the string would be invalid kana. All personal recordings and both Common Voice releases are evaluation-only for these runs.

The following table shows exact development matches. F uses the fixed crops, M changes their margins, C simulates a microphone and P uses the pause-separated runs. C2 uses the same crops with an independent simulation seed. The repeated P condition gives the same recordings three times the training weight. All runs used four epochs except the five-epoch F + M + C + C2 + P run.

| Training data | Trainable layers | Learning rate | Selected epoch | Fixed /584 | Channel /584 | Pause /79 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Starting head | None | | 0 | 107 | 219 | 62 |
| F | Output | 0.0004 | 4 | 374 | 294 | 54 |
| F | Full head | 0.00008 | 3 | 453 | 348 | 65 |
| M | Full head | 0.00008 | 4 | 445 | 346 | 62 |
| C | Full head | 0.00008 | 2 | 342 | 381 | 61 |
| P | Full head | 0.00005 | 4 | 196 | 289 | 64 |
| M + C + P | Output | 0.0004 | 4 | 398 | 321 | 58 |
| M + C + P | Last residual block and output | 0.00015 | 4 | 437 | 374 | 60 |
| M + C + P | Full head | 0.00008 | 3 | 453 | 388 | 61 |
| F + C + 3P | Full head | 0.00005 | 4 | 454 | 392 | 63 |
| F + M + C + C2 + P | Full head | 0.00005 | 5 | 470 | 401 | 64 |

The selected run had 14,811 examples per epoch, including repeated views of the same underlying audio. It also had more optimizer steps than the smaller runs. This comparison selects a recipe and cannot isolate the benefit of each augmentation.

## Held-out recognition

The first comparison uses greedy decoding with the same vocabulary and identical frozen features for both heads. Each entry gives mora edits and whole clips matched exactly.

| Audio | Clips | Mora | Original | Specialist |
| --- | ---: | ---: | ---: | ---: |
| JVS fixed crops | 1,193 | 3,296 | 1,610 / 178 | 344 / 906 |
| JVS simulated microphone | 1,193 | 3,296 | 1,261 / 402 | 607 / 734 |
| JVS pause-separated | 168 | 755 | 61 / 123 | 66 / 121 |

The second comparison starts from the app's unprompted, width-four ReazonSpeech search with paired ZIPA agreement. Only recordings with at most 1.1 seconds of detected speech and at most six predicted mora from both systems can change. The reference reading is used only for grouping and scoring. Wider search uses 12 hypotheses. The control and specialist columns pool homophones, then add half the CTC log likelihood of each candidate reading from the respective head to the transducer log weight. A separate override diagnostic lets a specialist word of up to six mora replace the current reading when its raw CTC log likelihood leads by more than eight. This can produce kana without a matching lexical transcript. These policies were explored on development clips before evaluating the chosen head.

| Audio | Clips | Mora | Current | Wider search | Control | Specialist rerank | Override |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice 25, 2–4 mora | 392 | 1,339 | 217 / 291 | 213 / 291 | 213 / 291 | 214 / 291 | 253 / 275 |
| Single MeCab token within that set | 284 | 948 | 140 / 225 | 136 / 225 | 143 / 222 | 142 / 222 | 169 / 210 |
| Exactly two mora within that set | 47 | 94 | 18 / 37 | 18 / 37 | 26 / 33 | 26 / 33 | 25 / 34 |
| Clip F0 of 101–121 Hz within that set | 86 | 300 | 44 / 63 | 43 / 63 | 45 / 64 | 46 / 64 | 50 / 63 |
| Common Voice 25, 5–8 mora | 963 | 6,468 | 685 / 741 | 676 / 744 | 665 / 743 | 687 / 738 | 748 / 719 |
| Fixed near-111 Hz comparison | 310 | 5,905 | 541 / 196 | 541 / 196 | 536 / 197 | 537 / 197 | 545 / 194 |
| Full Common Voice 25 comparison | 7,569 | 139,920 | 14,265 / 5,111 | 14,252 / 5,114 | 14,239 / 5,113 | 14,270 / 5,108 | 14,368 / 5,073 |
| JVS pause-separated | 168 | 755 | 43 / 135 | 43 / 135 | 33 / 145 | 35 / 143 | 40 / 139 |
| JSUT counting list items | 230 | 851 | 121 / 155 | 119 / 156 | 104 / 162 | 101 / 162 | 68 / 186 |
| Learner drills, third round | 11 | 48 | 5 / 8 | 5 / 8 | 5 / 6 | 6 / 5 | 4 / 8 |
| Learner 今日 | 7 | 14 | 4 / 5 | 4 / 5 | 4 / 5 | 4 / 5 | 4 / 5 |

Common Voice references are estimated IPADIC readings. Three of 395 short clips and 15 of 978 adjacent-length clips failed the ordinary speech detector before scoring. Of 392 scored short clips, 306 met the change criteria. The specialist fixed seven whole readings and broke seven. The reduction from 16.21% to 15.98% mora error has a paired 95% bootstrap interval of −1.09 to +1.51 percentage points for the improvement, resampling the 323 contributors 4,096 times with seed 42. The standalone trigram recognizer with spelling went from 666 to 527 edits but from 143 to 141 exact matches. The earlier [pilot](short-words.md#adaptation-pilot) also reports direct beam results without spelling.

The full comparison reuses the existing width-four predictions wherever the short policy cannot apply. All 1,422 recomputed baseline readings matched their saved values. The near-111 Hz set uses the [fixed contributor selection](japanese-asr.md#comparison-near-111-hz). Its 32 eligible clips include longer prompts. On a separate check of 18 nonduplicate short Common Voice 8 clips, current and reranked recognition both made four edits and matched 14 exactly.

The JSUT check used 21 lists with estimated counter readings from COUNTERSUFFIX26 (01–14, 16, 17 and 22–26). Cut at the midpoint of pauses between 11 runs per recording, using 10 ms RMS frames above 5% of peak frame RMS, joining active frames within 200 ms and keeping runs with at least seven active frames. One of 231 items failed speech detection. These are separated items read in sequence by the single JSUT speaker who also supplied training sentences. Counter readings can vary. Treat these as diagnostics. In particular, the substantial override gain here reverses on Common Voice, where 38 short clips get a changed reading outside even the wider beam.

## 今日 and the distinction between きょ and きよ

Five takes matched きょー, two matched きよー. The latter pair included one alignment warning. On the three original takes the combined model matched two, and on the four subsequent takes it matched three. Both heads independently preferred the same side of the two-reading comparison on all seven. None of this establishes what a human listener would hear.

The unaugmented training crops contained 29 readings with きょ and the final pause set contained 22. Neither contained きよ. To check for a systematic preference, compare CTC log likelihoods of two competing readings without a lexical prior. On 20 held-out JVS speakers, both heads chose each of きょー over きよー, てきより over てきょり, and せんきょ over せんきよ in all 20 cases per contrast. These are fragments from the same three parallel scripts (020, 021 and 049), so the test has very little lexical diversity. Both heads chose きよー on the only two continuous test fragments with that reading from nonparallel JVS and JSUT. The original retained all five Common Voice full readings containing きよー against the contracted alternative. The specialist retained four. On short Common Voice clips both selected the reference in 48 of 49 comparisons against expanding the first contracted glide into two beats.

## Pitch and recording margins

On the seven unmodified takes, using the same timing correction and pitch measurement with either acoustic head yielded four complete pairs, two partial pairs and one warning. One partial pair had enough contiguous voicing for the existing six-frame recovery rule to give 116.9 and 108.4 Hz if applied when just one beat is missing. The other had two disjoint runs, so the same rule correctly withheld a pair. The [practice analyzer](short-words.md#isolated-long-vowels) now attempts this recovery for partial pairs.

Append silence to one side at a time and leave every recorded sample untouched. For each take, add 5, 10, 15, 20, 25, 30, 35, 40, 80, 200 or 400 ms at the front, or 10, 20, 40, 200 or 400 ms at the back. Only one of the 112 replays changed the app’s recognized reading. Six changed the alignment warning. Across all 119 versions including originals, the existing head delivered two pitch values without warning 56 times, compared with 59 for the specialist. Applying the six-frame rule to partial pairs could recover 26 additional pairs with either head. These are repeated measurements of seven recordings, with no independent pitch labels.

## Repeatability of pronunciation evidence

One きょ score on the original head ranged from 1 to 82 out of 100 when the only change was extra digital silence. This is a measurement problem. It cannot be used to infer that the learner changed their pronunciation.

For each of the 306 eligible Common Voice short recordings, measure each reference mora’s acoustic support on the original waveform, after prepending 5, 10, 15 or 200 ms of zeros and after appending 200 ms. The learner comparison uses the 17 versions per take described above. Score the same reading with `coaching.support` on every view before warning, reduction or devoicing logic. This diagnostic includes scores that the app would withhold. Take the maximum minus minimum for each mora, then average those ranges. All variants use the usual speech detector and ZIPA gain calculation.

* **Single** uses the ordinary waveform.
* **Average** takes the arithmetic mean of support probabilities for four inputs with an extra 0, 5, 10 and 15 ms of leading zeros. This spans one 20 ms emission step. Each input runs through the encoder independently. The comparison uses probabilities for the same target mora because the frame-alignment paths can move.
* **Centered** uses one 1.8 second window around the detected midpoint. Round the midpoint to the nearest 320-sample step relative to the peak absolute sample within detected speech. Pad missing context with zeros. The window is large enough to retain speech and at least 340 ms of context on each side under the 1.1 second eligibility limit.

| Head and method | Mean range on 1,052 native mora | Native ranges over 20 points | Native scores crossing 50 | Mean range on 14 learner mora |
| --- | ---: | ---: | ---: | ---: |
| Original, single | 12.58 | 250 | 134 | 31.40 |
| Original, average | 6.32 | 93 | 71 | 17.84 |
| Original, centered | 1.50 | 23 | 14 | 7.06 |
| Specialist, single | 14.32 | 286 | 143 | 36.08 |
| Specialist, average | 6.58 | 87 | 63 | 20.47 |
| Specialist, centered | 1.63 | 26 | 16 | 7.33 |

For the original head, the four-offset average reduced mean range by 6.26 points (paired 95% bootstrap interval 5.50–7.06, 4,096 resamples of 252 contributors). One additional check used pink noise at 30 and 20 dB SNR relative to detected speech RMS. The same noise realization was scaled for both levels, seeding NumPy with the first eight SHA-256 bytes of the clip ID interpreted little-endian. Each entry below is the mean absolute change relative to that method on the clean recording. No extra margins were added to the noisy inputs beyond those intrinsic to each method.

| Original head | 30 dB | 20 dB |
| --- | ---: | ---: |
| Single | 7.23 | 11.45 |
| Average | 6.36 | 10.52 |
| Centered | 8.58 | 13.44 |

The mean noise improvement for averaging was 0.87 points (0.42–1.33) and 0.94 points (0.33–1.52). Large deviations still occur. At 20 dB, changes above 20 points increased from 190 to 198 mora even though the mean improved. The centered method is particularly stable with digital padding but more sensitive to noise. On seven learner takes measured three times each after warm-up on one CPU core, median CPU time was 59.5 ms for the existing acoustic support pass and an additional 178.2 ms for three more passes. This excludes the transducer, F0 and UI.

## Recommendation

Keep the deployed recognizer. The specialist's large crop gains did not produce a reliable whole-word improvement on real short recordings, and performance fell on the two-mora subset. The practice app now uses four-offset averaging for pronunciation evidence on short takes, keeping the original timing, reduction and disagreement checks. A follow-up should compare the scores with blinded listener judgments, including known pronunciation contrasts. Consistency alone cannot tell whether a score is correct.

The diagnostic calculation uses the same target sequence on every pass. For example, with a session, robust head directory and a supported uncontracted reading, the raw score vector in points can be computed as follows.

```python
from pitch_accent.acoustics import trim
from pitch_accent.coaching import support
from pitch_accent.zipa_mora import acoustics, speech_frames
import numpy as np

def offset_scores(audio, mora, session, primary):
    views = []
    for samples in (0, 80, 160, 240):
        x = np.pad(audio, (samples, 0))
        speech, _ = trim(x)
        frames = speech_frames(session, x, speech)
        logits, tokens, _ = acoustics(frames, primary)
        views.append([p for p, _ in support(mora, tokens, logits)])
    return 100 * np.mean(views, axis=0)
```

## Reproduce the experiment

Start from the [JVS word crops](short-words.md#word-extraction), [JSUT audio and labels](jsut.md) and [Common Voice 25 evaluation manifest](japanese-asr.md). The example uses a Python environment with the corpus, training and practice dependencies. The caching and evaluation steps can also use a separate practice environment. Choose a fresh directory on disk. Keep all caches, derived clips and local evaluation data private.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
work="$(mktemp -d "$PWD/.short.XXXXXXXX")"
python3 -m pitch_accent.prepare_jsut ~/data/audio/jsut_ver1.1 ~/data/audio/jsut-label > "$work/jsut.jsonl"
for split in train dev test; do
    python3 -m pitch_accent.short_features ~/data/audio/jvs_ver1.zip "$work/$split-pause.npz" \
        --mode pause --split "$split" --jsut-manifest "$work/jsut.jsonl"
    python3 -m pitch_accent.short_features models/asr/jvs-short "$work/$split-fixed-42.npz" \
        --mode fixed --split "$split"
done
for option in train-margins-42 train-channel-42 train-channel-43 dev-channel-101 test-channel-202; do
    IFS=- read -r split mode seed <<< "$option"
    python3 -m pitch_accent.short_features models/asr/jvs-short "$work/$option.npz" \
        --mode "$mode" --split "$split" --seed "$seed"
done
python3 -m pitch_accent.train_short "$work/varied" --depth full --lr 0.00005 --epochs 5 \
    --train "$work"/train-{fixed-42,margins-42,channel-42,channel-43,pause}.npz \
    --dev "$work"/dev-{fixed-42,channel-101,pause}.npz
python3 -m pitch_accent.evaluate_short models/asr/cv25/test.jsonl "$work/varied/weights.npz"
```

The evaluator defaults to two through four reference mora. Use `--minimum 5 --maximum 8` for the adjacent length band. The two standalone columns use the same trigram decoder and spelling table. Only the combined variants apply the duration and length checks. The specialist weight file contains only convolution parameters and needs the matching robust projection, tokens, dilations and language tables.

Local artifacts in `models/asr/short-specialist/` include the selected `weights.npz`, its `history.jsonl`, the best epochs and contrasts in `experiments.json`, and aggregate `evaluation.json` and `repeatability.json`. The JSON and JSONL files are ignored by Git. The app never selects this directory.
