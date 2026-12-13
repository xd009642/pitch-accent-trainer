# Emilia transfer to the practice recognizer

The selected fine-tune improved the paired ZIPA result on speakers near 111 Hz. The combined recognizer made 541 / 5,905 (9.16%) errors before fine-tuning and 540 / 5,905 (9.14%) afterward. Keep the shipped model for now.

## Data and selection

Start with the [Emilia-YODAS Japanese training index](prosodic-abx.md#emilia-yodas-training-candidates). The index already excludes validation videos and reserved readings. Use shards 00000–00009 in index order, omit the 320 acoustic pilot IDs, shuffle with Python seed 42 and keep up to three clips per source video. Assign a whole video to development if the first byte of the SHA-256 of its UTF-8 video ID is below 32. This yielded 1,164 training clips from 556 videos (103.6 min) and 193 development clips from 89 other videos (17.1 min). A voice can recur across videos.

The screen retained 723 clips from 412 videos (63.5 min) whose original robust head had at most 25% greedy mora error against the candidate reading. This selects for agreement with an existing recognizer. Transcript errors, dictionary misreadings and genuine recognition errors can all cause rejection. Development clips were never screened on agreement.

Each trial started with the same robust ZIPA head and frozen encoder, projection, second head and language model. Reuse the practice audio normalization and padding. Restore the convolution weights with `train_short.ShortHead`. Fit with CTC, AdamW, gradient norm limit 5, shuffled length-sorted batches of 16 and seed 42. Each epoch includes a fixed sample of 192 FLEURS training recordings drawn with Python seed 42. Triple replay presents those same clips three times. All training readings were disjoint from both development sets, the fixed Common Voice sets below, the learner drills and the Prosodic ABX sentences under `prepare_jlab.reading_key`.

Select the lowest unweighted mean of the two greedy development error rates over three epochs per trial, including the starting weights as an option. Use a learning rate of 0.0001 and train the full head unless specified. Different corpus sizes give different update counts. Each cell gives edits / reference mora (error rate).

| Training | Selected epoch | Emilia dev | FLEURS dev | Mean |
| --- | ---: | ---: | ---: | ---: |
| Original | 0 | 1,344 / 6,488 (20.72%) | 369 / 2,451 (15.06%) | 17.89% |
| FLEURS replay only | 3 | 1,331 / 6,488 (20.51%) | 325 / 2,451 (13.26%) | 16.89% |
| All Emilia | 2 | 1,220 / 6,488 (18.80%) | 361 / 2,451 (14.73%) | 16.77% |
| Screened Emilia | 3 | 1,224 / 6,488 (18.87%) | 346 / 2,451 (14.12%) | 16.49% |
| All, last block and output only, 0.0003 | 2 | 1,236 / 6,488 (19.05%) | 372 / 2,451 (15.18%) | 17.11% |
| All, 0.00003 | 3 | 1,222 / 6,488 (18.83%) | 369 / 2,451 (15.06%) | 16.94% |
| Screened, triple replay | 3 | 1,215 / 6,488 (18.73%) | 345 / 2,451 (14.08%) | **16.40%** |
| All, triple replay | 3 | 1,197 / 6,488 (18.45%) | 364 / 2,451 (14.85%) | 16.65% |

## Held-out comparisons

The [paired ZIPA decoder](context-experiments.md) includes dictionary spelling. For sentences and drills, replay the same width-four ReazonSpeech candidate probabilities with each independent ZIPA reading, before single-kanji disambiguation. All original combined readings matched the saved benchmark. On Common Voice 7 run the full recognizer including disambiguation. One FLEURS and one Common Voice 7 clip failed speech detection for both systems.

| Set and decoder | Original | Screened, triple replay |
| --- | ---: | ---: |
| Common Voice near 111 Hz, ZIPA | 1,219 / 5,905 (20.64%) | 1,194 / 5,905 (20.22%) |
| Common Voice near 111 Hz, combined | 541 / 5,905 (9.16%) | 540 / 5,905 (9.14%) |
| FLEURS, ZIPA | 522 / 4,377 (11.93%) | 510 / 4,377 (11.65%) |
| FLEURS, combined | 124 / 4,377 (2.83%) | 124 / 4,377 (2.83%) |
| Third-round drills, ZIPA | 13 / 48 (27.08%) | 11 / 48 (22.92%) |
| Third-round drills, combined | 5 / 48 (10.42%) | 5 / 48 (10.42%) |
| Common Voice 7 single words, combined | 65 / 340 (19.12%) | 65 / 340 (19.12%) |

On the pitch-matched group the ZIPA edit count improved on 55 clips and worsened on 38. Exact readings fell from 56 to 54. Combined recognition improved on two and worsened on one, with 196 versus 197 exact. Paired 95% bootstrap intervals for the change in percentage points were −0.92 to +0.05 for ZIPA and −0.07 to +0.04 combined (5,000 contributor resamples, seed 42). Both include zero. The two models each gave 161 compatible short words under the app's vowel equivalences.

## ReazonSpeech candidate scoring

In a second experiment, add a multiple of the robust head's whole-reading CTC log score to each pooled kana score. On FLEURS development, compare edit penalties of 1, 0 and 0.5 in that order, each with CTC weights of 0, 0.05, 0.1, 0.2, 0.4 and 0.8. Use the original acoustic head for selection. The first minimum kept the unit edit penalty and added 0.1 times the CTC score, reducing 19 / 2,451 (0.78%) to 17 / 2,451 (0.69%).

With the selected fine-tune and that rule together, pitch-matched error reached 535 / 5,905 (9.06%). The paired 95% interval for the change relative to production was −0.33 to +0.07 percentage points. FLEURS improved to 120 / 4,377 (2.74%) while the drills worsened to 6 / 48 (12.50%). Even picking the lowest-error reading using the reference for each pitch-matched clip would leave 479 / 5,905 (8.11%) errors in this fixed candidate pool. A larger gain requires better candidates, including cases where ZIPA has the right reading and ReazonSpeech omits it.

Adding the original ZIPA reading to the pool would give that idealized selector 441 / 5,905 (7.47%). ZIPA beat every available ReazonSpeech reading on 17 clips, with four exact matches. These figures use the answer key to estimate headroom. They cannot be achieved by simply adding a candidate without also learning when to trust it.

## Timing and pitch

Repeat the [Prosodic ABX target evaluation](prosodic-abx.md) on all 909 recordings with the original and selected acoustic heads. Use the existing timing correction and 180 ms pause rule. The original head reproduced all 906 saved target boundaries, durations, pitch bins and mora medians. The new one excluded one more target for uncertain timing.

Restrict the comparison to the 905 targets aligned by both heads. Each produced pitch measurements for 1,887 of 2,301 mora. The original located both ends within 50 ms on 641 targets and the fine-tune did so on 638. With the JSUT pitch classifier the number of correctly located internal drops or no-drop decisions rose from 776 to 778. Five improved and three worsened. At the existing 0.90 confidence screen the original gave 488 correct decisions out of 509 and the fine-tune gave 487 out of 509. The small changes offer little evidence for better learner feedback.

## Reproduction on the experiment machine

The local, Git-ignored directory `build/emilia-transfer/` holds the research weights, results and scripts. The scripts depend on the private training index, audio, reference manifests, ABX readings and cached ReazonSpeech candidates from the preceding experiments. The checkpoint contains just the adapted convolution layers for `evaluate_short.load_weights`. The practice server continues to load `models/context/robust`.

To repeat from the repository root, use an unused `build/emilia` directory for intermediate features. Run sequentially with the existing training Python, the practice runtime, DuckDB CLI and FFmpeg.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE MALLOC_ARENA_MAX=2
scripts=build/emilia-transfer/scripts
runtime=models/context/runtime/bin/python
mkdir -m 700 build/emilia
run_transfer() { ionice -c3 nice -n 17 taskset -c 2,4 "$@"; }
run_transfer python3 "$scripts/subset.py"
run_transfer "$runtime" "$scripts/cache.py"
run_transfer python3 "$scripts/fit.py"
run_transfer python3 "$scripts/score.py"
run_transfer python3 "$scripts/rank.py" test
run_transfer "$runtime" "$scripts/words.py"
run_transfer python3 "$scripts/verify.py"
run_transfer "$runtime" "$scripts/abx.py"
run_transfer python3 "$scripts/measure.py" test
```

The [candidate generation experiment](candidate-generation.md) tests wider text search, direct ZIPA readings and selective retries with the original weights.
