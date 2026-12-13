# Generating and choosing Japanese readings

The [combined recognizer](context-experiments.md#combining-kana-readings) first searches for Japanese text, then chooses a reading. Width four retains up to four text prefixes at each audio frame. Homophones can collapse into a single reading. ZIPA independently predicts kana and helps rank the readings. Its own reading can win directly when none of the text candidates convert to kana. The practice prompt remains separate from both guesses and continues to determine forced alignment.

## What a wider search buys

On 310 Common Voice contributors near 111 Hz, increasing search width from four to twelve yielded a mean of 7.14 distinct final readings per clip, up from 2.59. These counts include phonetic fallback for empty lists. Comparing every candidate with the reference gives a lower bound on error for each pool.

| Possible answers | Exact reading available | Lowest possible edits / mora (rate) |
| --- | ---: | ---: |
| Width four | 214 / 310 | 479 / 5,905 (8.11%) |
| Width twelve | 230 / 310 | 414 / 5,905 (7.01%) |
| Both lists | 230 / 310 | 412 / 5,905 (6.98%) |
| Both lists plus ZIPA | 233 / 310 | 393 / 5,905 (6.66%) |

The answer key is unavailable at inference. With the existing ranking rule, width twelve alone produced 542 / 5,905 (9.18%) versus 541 / 5,905 (9.16%) for width four. The median time for the text search and reading conversion rose from 56 to 158 ms on this machine. This excludes audio encoding and ZIPA decoding. Times include contention from a second low-priority worker.

## Ranking experiments

Use the original weights throughout. Independently decode at widths four and twelve on the same ReazonSpeech frames, sum probabilities of homophones within each beam, and retain the larger pooled log probability when comparing the union. Subtract one log unit per mora edit from the independent ZIPA reading. Apply the app's single-word dictionary disambiguation to the chosen spelling. A direct ZIPA replacement has no corresponding text and can lose its lexical pitch guide.

For each search pool, try adding 0, 0.1 or 0.2 times the robust ZIPA head's CTC log score for each candidate. Also allow ZIPA to replace a lexical answer when its CTC lead over every lexical candidate exceeds 0.5, 1, 2 or 3.5 log units per ZIPA mora. Include keeping the lexical answer unconditionally. Preserve dictionary disambiguation when it changed the winner. Select on the mean of the development error rates on 61 FLEURS clips and the [193 Emilia development clips](emilia-transfer.md). No audio or labels from the tests enter this selection.

The first minimum used width twelve, CTC weight 0.2 and a lead of 2. Emilia improved from 1,368 / 6,488 (21.09%) to 883 / 6,488 (13.61%). FLEURS development slipped from 19 / 2,451 (0.78%) to 20 / 2,451 (0.82%). On pitch-matched Common Voice it worsened to 577 / 5,905 (9.77%). Large gains on conversational clips often came from recovering speech missing from a very short transcript.

## Testing a narrower fallback

After inspecting these errors, try width twelve with a CTC weight of 0.1. Only allow the direct ZIPA replacement above a lead of 2 if the lexical reading is at least four mora shorter and at most 70% as long as ZIPA. A cheaper variant starts with width four. It retries when there is no lexical candidate or when the selected reading differs from ZIPA and its mean forced alignment gap exceeds 0.5. Keep the original decision when disambiguation gave a reading outside the scored candidates. These comparisons are exploratory.

| Audio | Width four | Wider with CTC | Plus length check for ZIPA | Conditional retry with length check |
| --- | ---: | ---: | ---: | ---: |
| FLEURS development | 19 / 2,451 (0.78%) | 20 / 2,451 (0.82%) | 20 / 2,451 (0.82%) | 21 / 2,451 (0.86%) |
| Emilia development | 1,368 / 6,488 (21.09%) | 1,186 / 6,488 (18.28%) | 876 / 6,488 (13.50%) | 878 / 6,488 (13.53%) |
| Common Voice near 111 Hz | 541 / 5,905 (9.16%) | 533 / 5,905 (9.03%) | 530 / 5,905 (8.98%) | 531 / 5,905 (8.99%) |
| FLEURS test | 124 / 4,377 (2.83%) | 105 / 4,377 (2.40%) | 91 / 4,377 (2.08%) | 92 / 4,377 (2.10%) |
| Third-round drills | 5 / 48 (10.42%) | 4 / 48 (8.33%) | 4 / 48 (8.33%) | 4 / 48 (8.33%) |
| Common Voice 7 words | 65 / 340 (19.12%) | 63 / 340 (18.53%) | 63 / 340 (18.53%) | 61 / 340 (17.94%) |

The conditional rule retried 160 of 310 pitch-matched recordings. It gave 200 exact readings against 196 with width four. On short words it retried 63 of 195 detected recordings and raised vowel-compatible matches from 161 to 163. On learner drills the lower mora error concealed a drop from eight to seven exact readings out of eleven. These experiments measure free recognition. They do not show that a forced alignment, pitch measurement or pronunciation score improved.

## Additional contributors

Freeze the narrower rule and conditional retry before scoring the additional group. Draw one recording per contributor from Common Voice 25 test, excluding contributor IDs and normalized readings from the pitch-matched and single-word comparisons. Exclude the Emilia sample and FLEURS development readings too. Retain the existing speech detection exclusions. Use Python seed 2026 to sample 384 sorted eligible contributor IDs and choose one clip per ID in manifest order. Earlier work had already scored the original model on this corpus. This check tests the new decision rules on different contributors within the corpus.

| Search on additional speakers | Edits / mora (rate) | Exact / 384 | Clips improved / worsened |
| --- | ---: | ---: | ---: |
| Width four | 1,041 / 7,823 (13.31%) | 250 | — |
| Width twelve alone | 1,008 / 7,823 (12.89%) | 252 | 12 / 6 |
| Width twelve with CTC weight 0.1 | 995 / 7,823 (12.72%) | 253 | 22 / 8 |
| Plus length check for ZIPA | 999 / 7,823 (12.77%) | 253 | 24 / 12 |
| Conditional retry with length check | 999 / 7,823 (12.77%) | 253 | 22 / 11 |

The strongest result on these contributors kept the text candidates and used ZIPA for ranking. One 47-mora recording contributed most of the gain, going from 29 / 47 (61.70%) to 1 / 47 (2.13%). Excluding that clip as a sensitivity check gave 1,012 / 7,776 (13.01%) versus 994 / 7,776 (12.78%). Keep it in the primary measurement.

The paired 95% bootstrap interval for the change with width twelve and CTC weight 0.1 was −1.46 to −0.05 percentage points here and −0.53 to +0.26 in the pitch-matched group. Resample contributors with replacement 5,000 times with NumPy seed 42 and recompute total edits over total mora in each draw. These intervals describe individual comparisons across multiple experiments. The small pitch-matched change remains uncertain.

## Choosing a rule for practice

The app can only attach a lexical pitch guide to a spelling it actually selected. Keep ZIPA as a fallback for unreadable text. When the independent ZIPA dictionary reading has **six mora or fewer**, use the original width of four and the existing agreement score. Count しゃ as one mora. For longer readings, keep up to twelve text prefixes per frame. Score each distinct reading by adding 0.1 times its robust ZIPA CTC log score to the pooled text log probability and subtracting the mora edit distance from ZIPA. The CTC term sums over possible timings using frames the app already computed. Apply single-word dictionary disambiguation to the winning spelling as before.

The prompt never sets the search width or enters the ranking. The change applies to combined practice recognition and single-recording inference. Cached JSONL benchmarks using `--rerank` have no frame scores and continue to measure the agreement rule at the requested width. Model weights, forced alignment of a supplied reading and pitch measurement are unchanged.

### Development comparisons

Compare 240 combinations of CTC weight, agreement penalty, score clipping, short-utterance protection and decoding rule. For the alternative consensus rule, choose the reading with the smallest probability-weighted edit distance to the other candidates. Rank by the mean of the changes in mora error and whole-clip error, giving equal weight to each of FLEURS development, Emilia development and the first two Common Voice groups. Reusing these groups makes them development evidence.

For another 512 contributors, exclude speakers and normalized readings from both earlier Common Voice groups and all Common Voice 7 single-word splits. Also exclude readings from the Emilia sample, FLEURS development and test, and the learner collection. Keep the existing speech detection exclusions. Use Python seed 739 on sorted eligible contributor IDs and sample one clip per contributor. The stronger acoustic weight of 0.2 yielded 1,044 / 9,927 (10.52%) with 345 exact readings. Consensus yielded 1,055 / 9,927 (10.63%) with 348 exact readings. The lighter weight of 0.1 improved both measures against width four and kept all learner drill decisions with the six-mora rule. Treat the 512 as selection data too.

| Audio | Original edits / mora (rate) | Selected edits / mora (rate) | Exact before → after |
| --- | ---: | ---: | ---: |
| Common Voice near 111 Hz | 541 / 5,905 (9.16%) | 533 / 5,905 (9.03%) | 196 → 199 / 310 |
| Additional contributors | 1,041 / 7,823 (13.31%) | 998 / 7,823 (12.76%) | 250 → 252 / 384 |
| Selection contributors | 1,075 / 9,927 (10.83%) | 1,037 / 9,927 (10.45%) | 346 → 347 / 512 |
| FLEURS development | 19 / 2,451 (0.78%) | 20 / 2,451 (0.82%) | 47 → 46 / 61 |
| FLEURS test | 124 / 4,377 (2.83%) | 105 / 4,377 (2.40%) | 67 → 74 / 113 |
| Emilia development | 1,368 / 6,488 (21.09%) | 1,186 / 6,488 (18.28%) | 41 → 48 / 193 |
| Learner drills, all rounds | 23 / 148 (15.54%) | 23 / 148 (15.54%) | 19 → 19 / 33 |
| Common Voice 7 words, detected development and test | 136 / 674 (20.18%) | 136 / 674 (20.18%) | 279 → 279 / 387 |

The pitch-matched change has a paired 95% bootstrap interval of −0.52 to +0.26 percentage points. Its direction remains uncertain. The learner drills and detected single words had identical predicted readings across both rules, including recordings for which ZIPA heard more than six mora.

### Final contributor check

Freeze the lighter weight and six-mora rule before scoring the remaining eligible contributors. Apply the same exclusions, additionally excluding contributors and normalized readings from the 512. Sample one recording per remaining contributor in sorted ID order using Python seed 999. All four Common Voice 25 groups are disjoint by contributor and normalized reading. Earlier research evaluated the original system on the full corpus.

On 925 contributors, the original decoder made 2,165 / 18,139 (11.94%) errors and the selected rule made 2,133 / 18,139 (11.76%). Both got 593 clips exactly right. Of the 82 readings that changed, 45 improved, 30 worsened and seven had the same number of edits. The paired 95% bootstrap interval for the change was −0.41 to +0.04 percentage points. The direction agrees with earlier groups, but the interval includes no change.

Across all 2,131 contributors, edits fell from 4,822 / 41,794 (11.54%) to 4,701 / 41,794 (11.25%). Exact readings rose from 1,385 to 1,391. This descriptive total includes the groups used to choose the rule.

### Runtime check

Recompute the independent ZIPA prediction from audio and run both searches. Both versions reproduced their cached readings on all 33 learner drills and 60 clips from the 512 contributors, including all 45 changed readings and 15 controls. The recognized text and kana stayed the same on `japanese.wav` and all 39 saved practice takes. The 36 takes with a saved target had 48 / 314 (15.29%) differences from that target in both versions, with 24 exact readings. Three takes had no saved target after pitch analysis failed. Prompt agreement cannot distinguish a reading mistake from a recognition error.

Alternate the order of the two searches and share the ZIPA pass. On this local sample, the median paired increase was 83 ms for the 83 longer recordings and under 1 ms for the other 50. This times recognition only. The sample deliberately includes changed predictions and does not represent the frequency of changes in normal use.

## Local reproduction

The private experiment files in `build/candidates/` include the scripts, retained text and kana hypotheses, scores, timing samples, development sweep and `summary.json`. Keep the directory local. No model weights change. The generator requires the existing corpus manifests, cached ZIPA predictions, [Emilia pilot files](emilia-transfer.md), DuckDB CLI, MeCab, FFmpeg and the practice runtime. Run sequentially from the repository root. The generator resumes from saved clip IDs. Move the existing results aside before intentionally changing the model or rerunning timing measurements.

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE MALLOC_ARENA_MAX=2
runtime=models/context/runtime/bin/python
run_candidates() { ionice -c3 nice -n 17 taskset -c 2,4 "$@"; }
run_candidates "$runtime" build/candidates/generate.py
run_candidates "$runtime" build/candidates/generate.py emilia
run_candidates "$runtime" build/candidates/generate.py independent
run_candidates python3 build/candidates/report.py independent
run_candidates python3 build/candidates/check.py
run_candidates "$runtime" build/candidates/fresh.py
run_candidates python3 build/candidates/ranking.py
run_candidates python3 build/candidates/confirm.py dev emilia near independent fresh learner drills words shortcheck fleurs
run_candidates "$runtime" build/candidates/fresh.py final
run_candidates python3 build/candidates/confirm.py final
run_candidates "$runtime" build/candidates/live.py
```
