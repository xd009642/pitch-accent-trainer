# Comparing text-derived pitch guides

This experiment compares the [Open JTalk sentence predictor](dictionary.md) with [Mecari](https://github.com/google/mecari) on the same JSUT BASIC5000 scripts. The predictors receive only the original Japanese text. The test measures agreement with one annotated reading of each script. Several phrasings can sound natural. It does not evaluate microphone audio, pitch extraction, the recognizer or learner proficiency.

## Reproduce the benchmark

From the project root, prepare the [JSUT test split](jsut.md) with the corpus dependencies. The example uses the existing local practice Python for Open JTalk and Node 22 for the optional Mecari demo.

```sh
mkdir -p build
python3 -m pitch_accent.prepare_jsut ~/data/audio/jsut_ver1.1 \
  ~/data/audio/jsut-label --split test > build/jsut-test.jsonl

models/context/runtime/bin/python -m benchmarks.targets build/jsut-test.jsonl \
  ~/data/audio/jsut_ver1.1/basic5000/transcript_utf8.txt
```

Use the same files as the practice server in `models/mecari/`. Git LFS supplies the [20261212 spoken model](https://github.com/google/mecari/releases/expanded_assets/models-20261212) and WebAssembly binary. The [demo wrapper](https://github.com/google/mecari/blob/main/mecari/web_demo/README.md) runs locally in Node. The runner checks the SHA-256 hashes of all three files before use. When updating, keep the JavaScript and Wasm from the same build. Only text goes to the local worker. No network connection or additional Node packages are needed.

```sh
models/context/runtime/bin/python -m benchmarks.targets build/jsut-test.jsonl \
  ~/data/audio/jsut_ver1.1/basic5000/transcript_utf8.txt --mecari models/mecari
```

## What counts as a match

- Mora error rate counts substitutions, deletions and insertions against all reference mora. The comparison uses the guide's kana equivalences including conventional long-vowel spellings. Literal reading matches are reported separately.
- Only compatible readings have comparable mora positions. Boundary F1 counts internal phrase starts, excluding the beginning and end of the sentence. H/L accuracy compares individual mora even across a misplaced phrase break.
- Downstep agreement compares the pattern on phrases with both endpoints in common. A final accent and a flat phrase of the same length have no distinguishable internal drop. A [Mecari accent index](https://github.com/google/mecari/blob/main/mecari/pitch_accent/japanese_accent_state.h) is local to a pronunciation part, so preceding mora in the phrase count towards its position.
- An exact sentence requires a compatible reading, identical boundaries and identical patterns. Every test sentence counts towards the denominator, including abstentions.
- The paired report also evaluates pitch on the intersection of compatible readings. It counts cases where the two systems give the same plan, including shared mistakes, and how often only one system is exactly correct.
- Warm latency measures calls in each runtime after an unrelated warmup. It excludes startup, IPC and scoring. Python includes phrase construction and Node includes extracting pronunciation parts from Wasm. Linux peak RSS is for each whole process and includes its runtime, imports and loading allocations. These numbers cannot establish native C++ performance.

## Results on JSUT BASIC5000

Using the existing practice runtime, the importer retained 424 test sentences with 2,420 phrases. The phrase spans and contours agreed with the alternate JSUT hiragana prosody annotation for all 424. This checks the conversion of the same annotations.

| Measure | Open JTalk | Mecari |
| --- | ---: | ---: |
| Literal reading | 333 / 424 | 387 / 424 |
| Compatible reading | 368 / 424 (86.8%) | 402 / 424 (94.8%) |
| Mora error rate | 129 / 11,545 (1.12%) | 64 / 11,545 (0.55%) |
| Internal boundary precision | 1,512 / 1,608 (94.0%) | 1,871 / 1,877 (99.7%) |
| Internal boundary recall | 1,512 / 1,696 (89.2%) | 1,871 / 1,881 (99.5%) |
| Boundary F1 | 91.5% | 99.6% |
| Correct patterns on reference spans | 1,401 / 1,617 (86.6%) | 2,199 / 2,257 (97.4%) |
| Matching H/L labels | 8,892 / 9,822 (90.5%) | 10,756 / 10,861 (99.0%) |
| **Complete agreement** | **77 / 424 (18.2%)** | **336 / 424 (79.2%)** |
| Warm median / 95th percentile | 0.46 / 0.81 ms | 5.10 / 8.38 ms |
| Peak process RSS | 310 MiB | 231 MiB |

These measurements used pyopenjtalk-plus 0.4.1.post10, Node 22.23.4, and the 20261212 Mecari spoken model. Each process was restricted to two CPU cores. Node runs before the Open JTalk dictionary loads so its peak RSS excludes that dictionary. The model stays loaded for the entire batch.

Of the 424 scripts, 56 differed in reading with Open JTalk and 22 with Mecari. Among compatible readings, 202 and 16 respectively differed in phrasing. A further 89 and 50 had the same phrasing with at least one different pitch pattern. Removing only the final 。 from every script gave 79 and 320 complete matches respectively.

### Paired comparison

Both predictors got the reading right on 367 sentences. On these identical inputs Open JTalk matched 8,870 of 9,800 H/L labels and Mecari matched 9,715. Where both predictors and the reference also shared both phrase endpoints, Open JTalk got 1,395 of 1,610 accent patterns right (86.6%) and Mecari got 1,578 (98.0%).

On all 424 sentences, both matched the full annotation 69 times. Only Open JTalk matched 8 times, only Mecari matched 267 times, and neither matched 80 times. Requiring both to agree would keep just 77 guides, 69 of them correct. At phrase level 1,375 of 1,387 agreed patterns were correct on the common reference spans. This subset requires known reference boundaries and readings, which are unavailable at practice time.

[Mecari’s model documentation](https://github.com/google/mecari#models) says the training data is closed. The test split is local to this project. Prior exposure to JSUT cannot be ruled out. The 120 JLAB practice sentences were selected partly for agreement with Open JTalk and would favor that system.

## Check against recorded speech

With the local [Japanese ASR corpora](japanese-asr.md) and the practice models installed, run

```sh
models/context/runtime/bin/python -m benchmarks.target_audio --mecari models/mecari
```

This is a separate diagnostic of the app's scoring rule. Only identical predicted mora sequences were aligned. The two guides share one ZIPA alignment and one pitch track. Skip alignment warnings, missing measurements, reductions, long pauses and breaks proposed by either system. Each remaining adjacent pair is classified as rising, falling or level using the practice threshold of 1.2 semitones.

| Test pool | Clips with measurements | Open JTalk matches | Mecari matches |
| --- | ---: | ---: | ---: |
| Common Voice 25, speakers near the learner's pitch | 230 / 310 | 892 / 1,571 (56.8%) | 875 / 1,571 (55.7%) |
| Japanese FLEURS | 91 / 114 | 783 / 1,530 (51.2%) | 793 / 1,530 (51.8%) |

Common Voice excluded 50 different readings, 12 alignment warnings and 18 clips without any remaining transitions. FLEURS excluded 22 different readings and one clip with too little detected speech. Across 3,101 measurable pairs, the systems disagreed 300 times. The observed movement matched Open JTalk alone 120 times, Mecari alone 113 times, and neither 67 times.

This check excludes disagreements at phrase breaks. It measures how often the app would endorse a local change in pitch. Microprosody, sentence intonation and timing errors can all affect it. Multiple pairs share a recording and some scripts repeat. Treat the JSUT result as evidence for trying Mecari as an editable sentence guide. Collect independent native judgments before making grading stricter.
