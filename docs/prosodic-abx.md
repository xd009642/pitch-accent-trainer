# Japanese speech benchmark and training audit

## Pitch accent on Prosodic ABX

Use the [natural Japanese subset](https://huggingface.co/datasets/HaitongSUN/prosodic-abx/tree/main/japanese_pitch_accent)
from Sun et al., [Prosodic ABX](https://arxiv.org/abs/2604.02102),
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
All 909 recordings from ten speakers are reserved for evaluation.
The question here is whether the app's pitch estimators can locate the
internal fall in a target word or short expression embedded in a sentence.
The paper's ABX task compares speech representations across triplets.
This experiment instead predicts the drop on each recording.

| Estimator | Correct / issued | Accuracy when issued | Coverage of 909 | Both members correct / pairs answered |
| --- | ---: | ---: | ---: | ---: |
| Always no internal drop | 434 / 906 | 47.9% | 99.7% | 0 / 446 |
| Two-level fit | 298 / 373 | 79.9% | 41.0% | 41 / 76 |
| JSUT CNN | 777 / 906 | 85.8% | 99.7% | 327 / 446 |
| JSUT CNN, screened | 488 / 509 | 95.9% | 56.0% | 157 / 172 |
| JVS CNN | 776 / 906 | 85.7% | 99.7% | 329 / 446 |
| JVS CNN, screened | 481 / 518 | 92.9% | 57.0% | 160 / 185 |

Group by speaker and context ID. There are 449 complete pairs and 11
singletons. Three uncertain targets each removed one pair from scoring.
For 雨 and 飴 there were 20 examples each. The two-level fit got 9 of 14
answers right, the JSUT CNN got 37 of 40 and its screened version got 29
of 29. The screened result leaves 11 takes without a judgment.

Median absolute error against the reviewed target boundaries was 30 ms
at onset and 10 ms at offset. The 90th percentiles were 70 and 30 ms.
The median signed onset error was −20 ms. Both ends were within 50 ms
on 642 of 906 aligned targets. Pitch was measurable on 1,888 of 2,303
target mora, including closures in the denominator.

### Reproducing the measurement

- Read `~/data/audio/prosodic-abx/japanese_pitch_accent/japanese_pitch_accent.parquet`.
  Decode the full sentence from `audio.bytes`. Remove spaces from the
  transcript and split it at the target surface. Use the supplied
  `surface_kana` for that span, mapping を to お. Read the surrounding text
  with the IPADIC corpus frontend, using ひとりで for 一人で.
- Force-align the complete reading with `zipa_mora.recognize_practice`
  and `models/context/robust`. Neither reference times nor accent labels
  enter alignment. Call `analysis.aligned_pitches` on the sentence with
  boundaries at the target edges. Exclude alignment warnings, uncertain
  or reduced target mora and pauses inside the target.
- Slice the target and run `prosody.estimate_accent` and the two
  [phrase classifiers](accent-experiment.md) on the same intervals.
  Screen at the existing 0.90 confidence threshold with at least two
  measurable pitches and intervals of at least 35 ms. Count a final
  accent as no internal fall in the 40 cases where the recording's target
  ends on the accented mora. A following syllable outside that target
  cannot resolve the distinction for these estimators.
- Local results in `models/asr/prosodic-abx/scored.jsonl` contain the
  reference, extracted contour and predictions. `summary.json` holds
  aggregate counts. Keep these files with the local experiment.

The caller supplies the target span in mora. The practice page does not
currently classify arbitrary embedded words this way. Native minimal
pairs cannot establish how well the score grades a learner. Median
measured target pitch by speaker ranged from 124 to 294 Hz, above the
learner's 111 Hz reference.

## Emilia-YODAS training candidates

The [Japanese selection by dabsdamoon](https://huggingface.co/datasets/dabsdamoon/emilia-yodas-ja-ready)
uses He et al.'s [Emilia](https://huggingface.co/datasets/amphion/Emilia-Dataset)
and Li et al.'s YODAS. Keep the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
attribution and follow the repository's access and removal terms.
Preserve the video identifier in the local index to support removal.

All 87 top-level Parquet shards in `~/data/audio/emilia-yodas-ja-ready/`
were readable. The 86,256 unique IDs account for 181.33 hours. All audio
fields had FLAC headers. The 10,760 speaker labels span 7,930 source
videos. A label describes a speaker within a video. The same person can
appear in multiple videos.

The original 843 validation rows share 711 source videos with training.
Reserve all validation videos by stripping the final `_SPEAKER_NN` from
the speaker field. This excludes 22,974 training clips (48.15 hours).
The following exclusions are sequential.

| Reason | Rows |
| --- | ---: |
| Validation | 843 |
| Training audio from a validation video | 22,974 |
| Over 15 seconds | 19 |
| Unresolved IPADIC reading or unsupported mora | 17,923 |
| Over 48 mora | 18,135 |
| Outside 3–11 mora/s over the full clip | 352 |
| Reserved reading | 289 |
| Repeated candidate reading | 1,219 |
| Retained for acoustic screening | 24,502 |

Use `prepare_jlab.reading_key` for comparisons. Reserve the JLAB exclusion
snapshot and practice pool, the Common Voice 7 and 25 benchmark readings,
FLEURS dev/test, Prosodic ABX sentence readings and resolvable Emilia
validation readings. Keep the first remaining row per reading in UID order.
The private index `models/asr/emilia-ja/candidates.jsonl` references the
original shards by filename and UID. Its 36.35 hours still have estimated
transcripts and may include background speech, misread words and noise.

For an acoustic pilot, sample 320 rows without replacement using Python
`random.Random(42).sample` on that index. Decode the FLAC and compare
the independent robust ZIPA reading with the IPADIC reading using the
same normalized keys. There were 1,944 edits over 10,881 mora (17.9%).
Four clips triggered alignment warnings and 168 had uncertain timings.
Of the 148 remaining, 82 had at most 10% edits. Fourteen of these had
median voiced pitch in the 101–121 Hz range. The local `pilot.jsonl` and
`pilot-summary.json` record these checks alongside the index.

Agreement with the current model favors examples it already handles.
Review a sample of disagreements before adopting this filter for training.
No model weights changed during either experiment.

The [Emilia transfer experiment](emilia-transfer.md) compares seven fine-tuning recipes and checks the selected model against these target boundaries and pitch labels.
