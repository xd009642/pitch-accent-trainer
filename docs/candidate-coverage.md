# Where Japanese readings disappear

The [combined recognizer](candidate-generation.md#choosing-a-rule-for-practice) keeps four text prefixes per frame for a ZIPA reading of up to six mora and twelve otherwise. We can separate cases where the correct reading survived but lost the vote from cases where it was never available at the final decision.

## How much can ranking alone fix?

Use the four disjoint Common Voice 25 groups from the decoder experiment, one recording per contributor. For each clip, compare the reference with every distinct kana reading after single-word disambiguation. Include ZIPA as the sole candidate if no text converts. The **best available** column sums the smallest edit distance on each clip. It uses the answer key and measures a lower bound for the existing shortlist. Only the **app** column measures actual recognition.

| Audio | Clips | App edits / mora (rate) | Best available edits / mora (rate) | Exact | Correct available but lost | Correct missing |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice 25 | 2,131 | 4,701 / 41,794 (11.25%) | 4,030 / 41,794 (9.64%) | 1,391 | 197 | 543 |
| Near 111 Hz, part of the above | 310 | 533 / 5,905 (9.03%) | 420 / 5,905 (7.11%) | 199 | 27 | 84 |
| Separate contributor check, also part of the above | 925 | 2,133 / 18,139 (11.76%) | 1,842 / 18,139 (10.15%) | 593 | 80 | 252 |
| Learner drills | 33 | 23 / 148 (15.54%) | 12 / 148 (8.11%) | 19 | 9 | 5 |

The corpus targets come from IPADIC applied to written prompts. They can differ from the spoken audio. Allowing the app's vowel spelling equivalences reduces the 543 missing readings to 536. Only three clips had no convertible spelling at all. In one of the 543 cases the default reading was present before single-word disambiguation.

## Why the largest errors deserve a separate check

On 94 recordings every candidate was at least ten mora shorter than the target. These clips account for 2,309 / 2,595 (88.98%) errors within the subset, almost half of all edits on just 4.4% of recordings. They were retained throughout. ZIPA's independent top reading was also at least ten mora short on 54 of them. For these 54, the median target length divided by detected speech duration was 13.67 mora per second, compared with 7.48 on exact matches. This proxy can be inflated by missed speech at the boundaries.

The source files include listener votes. Of the 94 large shortfalls, 67 had at least one downvote. Across all recordings the app made 2,167 / 33,227 (6.52%) errors on the 1,707 clips with no downvotes and 2,534 / 8,567 (29.58%) on the 424 with downvotes. The same pattern appears near 111 Hz, with 295 / 4,795 (6.15%) and 238 / 1,110 (21.44%) respectively. Votes and length differences are useful for prioritizing listening review. Neither determines whether the speaker read the prompt, the microphone captured it, or the decoder lost it.

## Adding candidates

Run additional searches on all 84 and 252 missing cases in the two groups below. Reproduce the original beam from audio, then add each source separately to that beam. Keep the original best available result on the other clips, which already have an exact answer. Each entry gives the number of missing exact readings recovered and the best possible error over the **whole group**.

| Added source | Near 111 Hz, out of 84 | Separate contributors, out of 252 |
| --- | ---: | ---: |
| Text search at width 32 | 17 · 353 / 5,905 (5.98%) | 42 · 1,691 / 18,139 (9.32%) |
| 120 ms silence at each edge, original width | 6 · 379 / 5,905 (6.42%) | 17 · 1,790 / 18,139 (9.87%) |
| UniDic sentence readings for the original texts | 2 · 414 / 5,905 (7.01%) | 2 · 1,821 / 18,139 (10.04%) |
| All final phonetic paths from both ZIPA heads | 8 · 382 / 5,905 (6.47%) | 16 · 1,724 / 18,139 (9.50%) |
| All sources together | 21 · 327 / 5,905 (5.54%) | 53 · 1,590 / 18,139 (8.77%) |

Only one of the 84 and five of the 252 had the original written sentence in the text beam after Unicode normalization and removal of punctuation and spaces. Alternative spellings and homophones make this a conservative check. For example, the comma after ええ in a written prompt changed IPADIC's pronunciation from ええ to えー. This counts as a strict miss even though the app accepts the vowel spelling. The UniDic check uses one sentence analysis per text. It does not exhaust dictionary pronunciations.

## What the decoder actually picked

Run width 32 on the full 310-clip group with the same ranking and disambiguation. This gave 505 / 5,905 (8.55%). Restricting the wider search to ZIPA readings above six mora gave 503 / 5,905 (8.52%). Twelve clips improved and five worsened. One previously incorrect recording became exact and one exact reading was lost, leaving 199 exact. Neither version changed the total of 23 / 148 (15.54%) on the 33 learner drills, with 19 exact.

On the 84 missing cases near 111 Hz the median text search alone took 348 ms at width 32 and 99 ms at the app's width, excluding the common audio encoder. This timing sample overrepresents errors. To limit the cost, try width 32 only when ZIPA heard over six mora and the text search returned no readable candidates or the selected reading had a forced-path gap above two log units per mora. The gap sums the difference between the strongest logit on each frame and the one required by the chosen alignment, then divides by mora count. Keep dictionary overrides that had no cached gap.

After exploring gap thresholds of 0.5, 1, 1.5 and 2 on the pitch-matched group, freeze the rule and check the other 925 contributors. The two groups had already been used to examine missing candidates. The retry decision sees no target, votes or speaker information. Resample contributors in pairs across systems 5,000 times with NumPy seed 42.

| Group | Retries | App edits / mora (rate) | With retry | Exact before → after | 95% interval for rate change in percentage points |
| --- | ---: | ---: | ---: | ---: | ---: |
| Near 111 Hz | 32 / 310 | 533 / 5,905 (9.03%) | 507 / 5,905 (8.59%) | 199 → 199 | −0.98 to −0.05 |
| Separate contributors | 99 / 925 | 2,133 / 18,139 (11.76%) | 2,123 / 18,139 (11.70%) | 593 → 594 | −0.13 to +0.01 |

In the second group the retry improved five clips and worsened two. This small effect and the additional search cost do not yet justify changing the default.

## Learner recordings

The lexical beam contained the expected reading on 28 of 33 drills. On the five misses, ZIPA's **second** distinct reading matched the prompt every time. These were two takes of 注文も and one each of 切手が, 魚が and 花が. To check ranks, recompute the two CTC heads' shared candidate scores with the existing language model, apply vowel spelling, deduplicate in score order and verify that the top guess matches the cached prediction.

For 24 prompts ending in が, adding ZIPA's first two guesses made the intended target available on all 24, up from 21. The same combined lists also contained the corresponding か reading on 22, up from 20. This contrast uses alternative labels on the same audio. It does not measure false acceptance on genuine か recordings. The next useful learner check is to compare these competing readings on matched recordings of both endings, with the prompt withheld from recognition. A phonetic alternative also needs a defensible spelling before it can supply a free-practice pitch target.

## Reproduction

Private scripts and per-clip evidence are in `build/coverage/`. Use the existing [candidate caches](candidate-generation.md#local-reproduction), Common Voice vote manifests, `models/asr/cv25-audit.jsonl` for speech duration, and the practice runtime. Run from the repository root. Cached searches resume by clip ID and assume unchanged models and audio. The independent recount uses the bit-vector distance from `models/reazon/verify.py`.

```bash
export PYTHONPATH="$PWD:$PWD/build/candidates:$PWD/build/coverage"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE MALLOC_ARENA_MAX=2
coverage_run() { ionice -c3 nice -n 17 taskset -c 2,4 models/context/runtime/bin/python "build/coverage/$1.py" "${@:2}"; }
coverage_run audit
coverage_run probe learner drills near final
coverage_run availability near
coverage_run availability final
coverage_run availability drills learner
coverage_run lengths
coverage_run trial drills learner near
coverage_run retry
coverage_run particles
coverage_run verify_counts
```

## Can ZIPA alternatives improve the decision?

Keep the text beam fixed. For each distinct kana string from the two ZIPA heads, use the highest path score after vowel spelling. Normalize the exponentiated scores of the top one, two, five or all distinct guesses to sum to one. These weights are a ranking heuristic. They have no probability calibration. Replace the edit distance to ZIPA's first guess with the weighted mean distance to these readings.

Evaluate 480 settings. Vary the distance penalty over 0.5, 1, 1.5 and 2, and use either the app's acoustic score or 0, 0.05, 0.1 or 0.2 times the paired CTC log score. The paired score combines the robust and fusion heads with weights of 0.625 and 0.375. Either keep the text candidates or admit ZIPA's first two readings with a penalty of 2, 4, 6, 8 or 12 relative to the best text score plus the phonetic path's deficit from the top path. Retain single-word disambiguation.

Choose on the mean of the changes in mora error and whole-clip error, weighting the 310 pitch-matched clips, FLEURS development and Common Voice 7 word development equally. Previously examined learner recordings did not enter that objective. Check the reconstructed first ZIPA choice and relative robust CTC scores against the saved app scores before ranking.

* Allowing direct kana replacements lost the selected spelling on 61 of the 925 additional contributors. Errors rose from 2,133 / 18,139 (11.76%) to 2,530 / 18,139 (13.95%) even with the largest tested penalty.
* The strongest rule confined to text used five guesses, a unit distance penalty and a paired acoustic weight of 0.05. Errors fell to 2,116 / 18,139 (11.67%) on the 925 contributors. It changed a correct 電車が to 電車か and raised learner errors from 23 / 148 (15.54%) to 24 / 148 (16.22%). It also worsened detected Common Voice 7 test words from 65 / 340 (19.12%) to 67 / 340 (19.71%).
* A separate flag asked whether both heads favored ZIPA's top choice by more than eight CTC log units over the app reading. Three learner clips triggered it. All three targets were the second guess. On the 925 contributors, 106 of 269 flags were already exact and only five flagged targets were in the first two guesses. Using the same absolute margin at all lengths is especially problematic because the scores accumulate across frames.

### Check the long-utterance rule before deciding

Retain the app's original choice when ZIPA hears at most six mora. Otherwise use the five-guess text vote and paired acoustic weight of 0.05. Freeze this after reviewing the initial regressions, then evaluate it on 896 more contributors. These are the previous 384 and 512 groups. They are disjoint from the other two by contributor and normalized reading and had been used for earlier decoder research. The rates below count actual selected readings.

| Group | App edits / mora (rate) | Five guesses on longer clips | Exact before → after |
| --- | ---: | ---: | ---: |
| Near 111 Hz, tuning | 533 / 5,905 (9.03%) | 530 / 5,905 (8.98%) | 199 → 200 / 310 |
| Initial contributor check | 2,133 / 18,139 (11.76%) | 2,117 / 18,139 (11.67%) | 593 → 594 / 925 |
| Repeat check | 2,035 / 17,750 (11.46%) | 2,041 / 17,750 (11.50%) | 599 → 600 / 896 |
| FLEURS test | 105 / 4,377 (2.40%) | 106 / 4,377 (2.42%) | 74 → 73 / 113 |
| Learner drills | 23 / 148 (15.54%) | 23 / 148 (15.54%) | 19 → 19 / 33 |

Keep the current decoder. On the repeat check eight recordings improved and twelve worsened. The paired 95% interval for the change was −0.055 to +0.125 percentage points using 5,000 contributor resamples with NumPy seed 42. There is no repeatable gain to warrant the additional scoring. Keep a supplied transcript for alignment and use independent listener transcriptions to evaluate the recognizer and the learner separately.

### Isolating the last consonant

Compare two readings with the same supplied prefix and either が or か at the end. Choose by paired acoustic score alone. In the independent app column, count a match only if the last recognized mora equals the intended ending. Other endings stay in the denominator. All clips passed detection and had finite scores.

| Audio | Ending | Independent app matches | Known-prefix matches |
| --- | --- | ---: | ---: |
| Learner drills | が | 13 / 24 | 12 / 24 |
| Common Voice sentences | が | 29 / 32 | 21 / 32 |
| Common Voice sentences | か | 28 / 32 | 32 / 32 |
| JSUT phrase crops | が | 99 / 157 | 155 / 157 |
| JSUT phrase crops | か | 20 / 23 | 23 / 23 |

The Common Voice controls use 64 distinct speakers outside the pitch-matched and single-word development groups. Require both text and kana to end in the tested character after allowing final punctuation. Pair each eligible が with the closest available か in reference length, breaking ties by recording ID. These are different sentences and can overlap the larger Common Voice checks. The JSUT controls use contiguous two-to-six-mora accent phrases from the test manifest with matching final phone labels, 5 ms fades and 200 ms padding. They come from a single speaker and most were cut from inside a sentence. The learner set has no matched isolated か controls. These three settings answer different questions.

The learner recordings make the ambiguity concrete. Adding the first two ZIPA guesses to the single displayed reading raises exact target availability from 13 to 18 of 24. It also raises availability of the same word with か from 7 to 14. Nine recordings offer both. Even requiring both heads to favor the same ending by over two log units leaves 11 decisions, three of which disagree with the intended が. Prompt agreement alone cannot establish what the speaker pronounced.

A [blind listening round](listening.md) at `recordings/listening/round-02/listen.html` contains six selected が takes and four other drills. It includes disagreements and controls, so its average is unsuitable as a population estimate. The first pass asks listeners to transcribe without seeing any guesses. Review the raw final kana before the rating scores. The page contains identifiable audio. Keep the key and returned responses private.

### Local reproduction of the joint ranking and contrast checks

The scripts, score caches and anonymous results for this part are under `build/joint-reading/`. Keep the entire directory private as some files include learner transcripts and source paths. Use the same two-core environment as above with the JSUT test manifest at `build/jsut-test.jsonl`. The recount uses a separate implementation of mora distance and checks every changed lexical decision against the sweep where available.

```bash
export PYTHONPATH="$PWD:$PWD/build/candidates:$PWD/build/coverage:$PWD/build/joint-reading"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" OMP_WAIT_POLICY=PASSIVE MALLOC_ARENA_MAX=2
joint_run() { ionice -c3 nice -n 17 taskset -c 2,4 models/context/runtime/bin/python "build/joint-reading/$1.py" "${@:2}"; }
joint_run collect learner drills shortcheck words near dev final fleurs
joint_run rank tune near dev shortcheck
joint_run rank drills learner near dev shortcheck words final fleurs
joint_run flag drills learner near words shortcheck dev final fleurs
joint_run contrast
joint_run contrast_results
joint_run collect independent fresh
joint_run recount near final dev fleurs learner drills words shortcheck independent fresh
joint_run panel
```

The panel script verifies existing audio and study IDs. It creates the targeted round only when the directory is absent. Put listener downloads in `recordings/listening/round-02/responses/` and run `python3 -m pitch_accent.listening report recordings/listening/round-02` locally.
