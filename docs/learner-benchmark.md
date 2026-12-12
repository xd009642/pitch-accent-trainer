# First learner benchmark

The [collection](collection.md) contains 33 distinct mono 48 kHz WAVs, 74.41 seconds including pauses, with no samples at the 16-bit limits. Every clip has measurable pitch. All rounds took place within a few minutes on the same day. Round three tests new takes of familiar words plus one new sentence. This is a small, same-session evaluation.

Open `models/learner/review.html` on this machine for playback and measured F0 across all rounds. Keep the report in place so the relative audio links resolve. The shaded short-word intervals use the acoustic template and are approximate. The report shows the personal model's open guesses independently. The clips and model are private local files.

## Recognition

Each recognizer decoded before seeing the prompt. The denominator is the number of reference mora. Insertions count, so errors can exceed 100%. The intended readings alone cannot establish what the learner actually pronounced.

| Recognizer | First 22 takes, edits / 100 | Last 11 takes, edits / 48 | Exact last-round readings |
| --- | ---: | ---: | ---: |
| Original Kokoro | 112 | 61 | 0 |
| Kokoro control | 111 | 57 | 0 |
| Kokoro + JSUT | 101 | 56 | 0 |
| Kokoro + JVS | 113 | 57 | 0 |
| Personal copy of Kokoro + JVS | Training data | 9 | 6 |

The personal checkpoint made five edits across 39 mora on repeated short prompts. It recognized both readings of あめが, plus 電車が, 学校が, 切手が and 猫が. This does not distinguish 雨 from 飴. The spelling of the reading is identical.

| Prompt | Intended reading | Personal prediction |
| --- | --- | --- |
| 魚が | さかなが | さかなまが |
| すみません | すみません | すみませ |
| 注文も | ちゅーもんも | もんも |
| 花が | はなが | ななが |
| 駅まで歩きます。 | えきまであるきます | まあきます |

The new sentence alone accounts for four of nine edits. None of the five wrong guesses triggered an uncertainty warning. Check the reading before using pitch feedback. On 30 independent native JVS development clips (the first three eligible nonparallel files per speaker in sorted archive order), the base model made 85 edits over 714 mora and the personal copy made 293. That increase from 11.9% to 41.0% is why the personal model stays opt-in. The [speaker comparison](speaker-comparison.md) examines F0, rate and possible group differences separately.

## Pitch and timing

All three isolated 注文も takes have a pronounced dip followed by a recovery. In the first take, harmonic peaks support a change from about 176 Hz at 1.23 s to 80 Hz at 1.53 s and back to 129 Hz at 1.89 s. The second follows roughly 164 → 84 → 108 Hz, and the third 125 → 81 → 105 Hz. The dip persists outside the original question. For the [flat practice target](learner-sample.md), try reducing the dip while keeping a comfortable starting pitch. There are no human accent labels.

CTC sometimes places the last emission near the consonant. In round three, 切手が ended at 1.23 s in the estimated alignment. The measurable final vowel started at 1.24 s. The practice pipeline now follows a contiguous voiced run starting within one pitch window of an otherwise unpitched final endpoint, bounded by the 180 ms pause threshold. It preserves any existing final pitch and skips warned alignments and っ.

On the ten short third-round prompts, final-mora pitch coverage rose from 3/10 to 9/10. Across all eleven prompted recordings 33/48 mora have pitch, including the previously missed ending of 切手が. Four of the 30 native development takes changed, all closer to the automatic final boundary. This timing fix used inspection of the last round. Coverage is diagnostic and does not establish boundary accuracy. Recognition was scored before the fix and checked again afterward, with identical guesses.

## Try or reproduce

From the repository root, run the personal copy with the existing accent classifier.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent serve \
  --mora-model models/learner/mora.npz --accent-model models/jvs/accent.pt
```

The adaptation command uses the training extra. It loads the folded acoustic kernels, keeps the normalization statistics and original language prior fixed, and updates acoustic weights using CTC, single-take batches, speed and frequency augmentation, AdamW at 0.00015 and seed 42. A pilot trained one development round and decoded the other in both directions. At 30 passes per round the JVS copy made 11 short-prompt edits across both directions. The combined run uses 15 passes over twice the data for the same 330 optimizer steps. It excludes round three. Only the mora model was trained.

```sh
python3 -m pitch_accent.adapt_mora models/jvs/mora.npz \
  recordings/learner-v1/dev.jsonl models/learner/retrained.npz
OMP_NUM_THREADS=1 python3 -m pitch_accent.evaluate recordings/learner-v1/test.jsonl \
  --recognize --mora-model models/learner/mora.npz
```

The local reports in `models/learner/` retain raw predictions and initial timings in `benchmark.jsonl`, revised intervals in `pitch-coverage.json`, and the two app evaluation modes in `open-test.json` and `prompted-test.json`. The table uses direct decoder outputs for all takes, including cases where later pitch checks might withhold an analysis. The two personal model evaluations now both complete all 11 takes.

`models/learner/pilot.txt` records the development runs. Columns are base model, training round, epoch, short-prompt edits, exact short-prompt readings, sentence edits, then the guesses in the opposite round's recording order.
