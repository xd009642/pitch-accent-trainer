# Speaker range and recognition

The [learner collection](learner-benchmark.md) sits near the low end of the JVS voices. The native-speaker tests show a large difference between speaker groups for the Kokoro control, very little difference for the JVS mora recognizer, and a smaller difference in how often the accent classifier offers an estimate.

## What was measured

The [JVS paper](https://arxiv.org/pdf/1908.06248) describes 49 male and 51 female professional speakers. The archive's `gender_f0range.txt` supplies M/F tags and manually chosen pitch search limits. Those limits are unsuitable as estimates of typical pitch. We measured the audio with the same 65–450 Hz tracker throughout, taking the median of voiced frames per clip. JVS has no per-speaker ages in the supplied metadata. [JSUT](https://arxiv.org/pdf/1711.00354) has a single female speaker. Kokoro's local transcripts provide neither age nor speaker demographics. The comparison uses corpus tags only. No age or gender was inferred from anyone's audio.

| Sample | Median F0 | Approximate mora/s |
| --- | ---: | ---: |
| Learner, 33 takes | 111 Hz | 4.35 |
| Learner, first two rounds | 115 Hz | 4.32 |
| Learner, last round | 103 Hz | 4.48 |
| Kokoro, 120 sampled clips | 131 Hz | 7.41 |
| JSUT, 50 sampled clips | 216 Hz | 8.12 |
| JVS training, 32 M speakers | 152 Hz | 7.23 |
| JVS training, 36 F speakers | 243 Hz | 6.94 |
| JVS test, 10 M speakers | 136 Hz | 7.11 |
| JVS test, 10 F speakers | 249 Hz | 6.90 |

For JVS, take the median per speaker across VOICEACTRESS100 prompts 001, 003, 004, 006 and 008, then the median across speakers. These five readings have usable labels for all 98 speakers in the split. Speaker medians span 105–199 Hz for M and 211–318 Hz for F across all splits. The nearest test speaker, jvs071, measured 114 Hz and 5.14 mora/s, with 9.9% mora error on the strict test. A low register alone is compatible with good recognition.

Other rows use medians over clips. JSUT samples every hundredth sorted BASIC5000 label starting with the first. Kokoro samples every hundredth of the first 12,000 shuffled training records. Rate divides reference mora by the duration after trimming, including internal pauses. Short isolated words and read sentences have different pacing and edge effects. The learner's rates describe the recordings, not a recommended practice speed.

## Mora recognition by corpus tag

The [strict JVS comparison](jvs.md#recognition-results) uses 281 different sentences across 20 unseen voices. Aggregate edits and reference mora within each tag from the three local `models/jvs/*-unseen.json` reports.

| Checkpoint | M, 3,847 mora | F, 3,749 mora |
| --- | ---: | ---: |
| Kokoro control | 39.1% | 80.8% |
| Kokoro + JSUT | 24.7% | 28.2% |
| Kokoro + JVS | 15.2% | 15.0% |

Here the JVS gap is only about 0.2 percentage points. On the shared-prompt test the JVS rates are 16.3% M and 17.2% F. Neither comparison establishes equal performance on other populations or recording conditions.

## Pitch accent is a separate task

For matched text, retain only parallel prompts with valid timing on every test speaker. Exclude an entire prompt if any recording is absent, unsupported or has a label over 10 ms past the audio. This leaves 68 shared sentences and 473 eligible 2–9 mora phrases per speaker. Use the supplied automatic boundaries for the same 4,730 phrases per group, so mora recognition cannot cause the difference. Compare the predicted internal drop with the JVS text template, treating a final accent as no internal drop. The template can differ from a speaker's realization.

| Accent classifier | All predictions agreeing M / F | Score ≥ 0.90 M / F | Agreement at that cutoff M / F |
| --- | ---: | ---: | ---: |
| JSUT | 60.6% / 65.4% | 46.9% / 54.1% | 73.7% / 74.7% |
| JVS pretraining then JSUT | 65.9% / 69.2% | 53.7% / 58.7% | 76.1% / 77.5% |

The JVS-pretrained model clears its score threshold about five percentage points more often on F voices. The model uses pitch relative to each phrase's median, but voicing masks and durations still vary. With only ten speakers per group this is a lead to investigate. Resampling speakers within each group 10,000 times with NumPy seed 42 gives a rough 95% interval of −1.8 to +7.4 points for F minus M agreement across all predictions. The score cutoff here is separate from the app's additional checks for adequate pitch and duration.

## Changing pitch and pace separately

Use the first 22 learner takes only. They contain exactly 100 reference mora. Apply FFmpeg Rubber Band with formant preservation to the waveform before trimming, or interpolate the normalized log-mel sequence at a faster frame step before recognition. Keep the underlying recordings intact. Duration changes here apply only to recognition features, never the displayed pitch or audio.

| Transformation | Measured median | JSUT mixed edits | JVS edits |
| --- | ---: | ---: | ---: |
| Original | 115 Hz | 101 | 113 |
| Pitch ×1.2 | 139 Hz | 114 | 110 |
| Pitch ×1.5 | 170 Hz | 130 | 117 |
| Pitch ×1.8 | 204 Hz | 126 | 128 |
| Feature speed ×1.25 | 115 Hz | 98 | 87 |
| Feature speed ×1.5 | 115 Hz | 82 | 77 |
| Feature speed ×1.75 | 115 Hz | 71 | 72 |
| Feature speed ×2 | 115 Hz | 71 | 79 |

The strongest speed change still leaves substantial error. Audio processing artifacts, microphone acoustics, pronunciation and phrasing remain confounded. There is little support for asking the learner to speak higher. Age effects remain unmeasured.

Local evidence under `models/learner/` includes `native-profile.jsonl` for the F0 and rate samples, `parallel-accent.jsonl` for matched phrase predictions, and `diagnostics.jsonl` for the perturbations. In the last file, factor 0 bypasses Rubber Band and 1 is its unity control.
