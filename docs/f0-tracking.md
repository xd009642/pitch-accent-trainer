# Measuring pitch tracking on short Japanese vowels

The practice app uses `pitch_accent.acoustics.pitch_track` with 16 kHz input,
a 10 ms hop and a 65–450 Hz range. The default sequence tracker needs only
NumPy. [Praat recovery](usage.md#optional-pitch-recovery) is opt-in.
In the tables, **Legacy** is the previous independent-frame tracker,
**Sequence** is the default, and **Hybrid** is sequence with Praat recovery.

Each frame offers a set of YIN minima plus an unvoiced state. A Viterbi
pass weighs periodicity, preference for the shortest plausible period,
the cost of starting and ending voicing, and changes in log frequency.
Small changes are free so a fast glide can survive a short vowel.
The jump penalty saturates so evidence for a real register change can win.
Every nonzero output comes from an observed minimum. There is no interpolation
through missing frames or feedback from the dictionary pattern.

## Reference pitch

Use the [PTDB-TUG report](https://www2.spsc.tugraz.at/databases/PTDB-TUG/DOCUMENTATION/PTDB-TUG_REPORT.pdf)
for details on the English microphone recordings and the reference tracks
derived from simultaneous laryngograph signals. These are algorithmic
references, with uncertainty around voicing boundaries and irregular voice.

From the repository root, use Python with NumPy and the unexpanded archive.

```sh
python3 -m benchmarks.f0_reference ~/data/audio/SPEECH_DATA_ZIPPED.zip --development --limit 26
python3 -m benchmarks.f0_reference ~/data/audio/SPEECH_DATA_ZIPPED.zip
python3 -m unittest discover -s tests -p test_f0_tracking.py
```

F01–04 and M01–04 were used for development. Reference tracks lack explicit
timestamps. On development recordings, matching reference row zero to the
30 ms microphone frame minimized baseline error among offsets 0 through
50 ms. Apply this same offset to all methods. Output keys ending in
`@3` use this offset. The other test offsets check sensitivity.

The other twelve speakers contributed 2,830 recordings with 1,986,833
frames, including 472,569 reference-voiced frames. These speakers were
held out from the parameter search. The test set was scored twice, with
the second run following a revision prompted by a short Japanese practice
recording. Treat it as a repeated comparison.

| Metric | Legacy | Sequence |
| --- | ---: | ---: |
| Missed voiced frames / reference voiced | 15.49% | 12.05% |
| False voicing / reference unvoiced | 1.78% | 2.05% |
| More than three semitones off / jointly voiced | 2.45% | 2.09% |
| Within one semitone of an octave error | 8,345 | 7,237 |
| Within one semitone of a factor-of-three error | 445 | 441 |
| Voicing disagreement or more than one semitone off / all frames | 5.71% | 5.08% |

Total error fell for 11 of 12 speakers. At offsets of 20 and 40 ms the
same comparison was 5.88% to 5.24% and 7.38% to 7.01%. Pooling the four
speakers with median reference pitch between 90 and 120 Hz gave 5.70% to
4.66%. The six F speakers went from 5.43% to 5.17%, the six M speakers
from 5.99% to 5.00%. These small groups describe this test set only.

The stricter temporal settings achieved 1.95% large errors, 1.71% false
voicing and 5.29% combined error, but lost a short voiced glide in 今日.
A strong utterance-median pitch prior halved a sustained 330 Hz test tone
following a longer 98 Hz tone. Keep that prior out of the tracker.

## Japanese checks

I repeated the [Prosodic ABX evaluation](prosodic-abx.md) on all 909
Japanese recordings. Both runs used the same forced alignment, existing
mora boundary recovery and frozen classifiers. Three targets were
excluded by the same alignment checks. The baseline reproduced the
published local counts.

| Measure | Legacy | Sequence |
| --- | ---: | ---: |
| Measured target mora, including closures in denominator | 1,888 / 2,303 | 1,948 / 2,303 |
| JSUT correct | 777 / 906 (85.8%) | 793 / 906 (87.5%) |
| JSUT correct after confidence screening | 488 / 509 | 525 / 545 |
| JSUT pairs with both members correct | 327 / 446 | 340 / 446 |
| JVS correct | 776 / 906 (85.7%) | 783 / 906 (86.4%) |
| JVS correct after confidence screening | 481 / 518 | 516 / 551 |
| JVS pairs with both members correct | 329 / 446 | 333 / 446 |
| Two-level fit correct when issued | 298 / 373 | 320 / 394 |

JSUT corrected 22 targets and lost six. Seven speakers improved, two
regressed and one tied. JVS corrected 22 and lost 15. These are internal
drop decisions on embedded words. The labels do not establish whether
every individual pitch sample is correct or whether a learner deserves
a particular grade.

Across 44 saved practice takes, both methods produced 39 usable analyses,
four warnings and one failure. Excluding っ from the usable takes,
the sequence tracker retained all 275 measured mora and recovered five more
out of 319. The number of graded pitch comparisons rose from 140 to 146.
The short 今日 still has two readings at about 109 and 98 Hz.

In お父さん, the legacy tracker briefly picks the third harmonic near
420 Hz. A median over four frames spanning two registers gives a misleading
277.7 Hz for ー. The sequence tracker measures とー at 152.8 and 136.5 Hz.
In 東京, rejecting two weak high readings before the vowel lets the
existing boundary recovery split the voiced region. The readings change
from 418.6 and 188.1 Hz to 182.1 and 187.1 Hz. A separate window-corrected
autocorrelation check supports the direction and register in both examples.
It performed worse overall on PTDB-TUG with 7.20% total error. This was a
local implementation.

## External trackers

The comparison used praat-parselmouth 0.4.7 (Praat autocorrelation),
pyworld 0.3.5 (DIO with StoneMask), and torchcrepe 0.0.24 (Tiny, Viterbi).
They are optional benchmark dependencies. The hybrid runs the sequence
tracker first and adds a Praat measurement only where the sequence is
unvoiced and has an original voiced observation within 30 ms and one
semitone. The new samples cannot extend that window. This was an exploratory
follow-up after seeing the individual tracker results.

Run these commands from the repository root in the benchmark environment.

```sh
P=build/f0-lab/.venv/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
ZIP=~/data/audio/SPEECH_DATA_ZIPPED.zip
"$P" -m benchmarks.f0_reference "$ZIP" --development --limit 8 --external praat world edges
"$P" -m benchmarks.f0_reference "$ZIP" --external praat world edges
"$P" -m benchmarks.f0_reference "$ZIP" --limit 6 --external praat world crepe
"$P" -m unittest discover -s tests -p 'test_f0*.py'
```

The trackers use different window centers. The adjusted column uses the
offset with lowest combined error on development speakers, 30 ms for
the two YIN trackers and 20 ms for Praat and WORLD. For the hybrid
the development sweep also favored 20 ms, but it was run after viewing the
test offsets. Treat its adjusted results as exploratory. The shared column
uses 30 ms for everyone.
The offset changes the evaluation against PTDB-TUG only. All Japanese
measurements use the original microphone timeline.

| Tracker | Adjusted error | Shared error | 90–120 Hz group, adjusted | Missed voicing | False voicing | Large pitch error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy | 5.71% | 5.71% | 5.70% | 15.49% | 1.78% | 2.45% |
| Sequence | 5.08% | 5.08% | 4.66% | 12.05% | 2.05% | 2.09% |
| Praat | 5.14% | 6.08% | 3.99% | 8.24% | 2.76% | 2.90% |
| WORLD | 7.46% | 8.55% | 6.13% | 6.36% | 5.36% | 3.82% |
| Hybrid | 4.80% | 5.14% | 3.93% | 8.35% | 2.68% | 2.09% |

The Japanese evaluation kept the same 906 aligned targets. Both classifiers
are frozen. The screened column counts JSUT correct answers out of answers
issued at the existing confidence and coverage thresholds.

| Tracker | Mora measured / 2,303 | JSUT | JVS | JSUT screened | JSUT pairs / 446 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy | 1,888 | 777 (85.8%) | 776 (85.7%) | 488 / 509 | 327 |
| Sequence | 1,948 | 793 (87.5%) | 783 (86.4%) | 525 / 545 | 340 |
| Praat | 2,038 | 796 (87.9%) | 783 (86.4%) | 567 / 588 | 346 |
| WORLD | 1,900 | 743 (82.0%) | 738 (81.5%) | 483 / 519 | 299 |
| Hybrid | 1,996 | 798 (88.1%) | 790 (87.2%) | 559 / 580 | 344 |

### CREPE and CPU cost

Tiny was tested on six randomly selected PTDB-TUG files per held-out
speaker (72 files, 50,045 frames). A separate 16-file development sweep
selected a periodicity threshold of 0.50 and 10 ms reference offset.
Adjusted total error on the same 72 clips was 5.76% legacy, 5.10%
sequence, 5.08% Praat, 7.55% WORLD and 6.90% Tiny. At the shared
30 ms offset, Tiny scored 8.09%. These are small-sample comparisons.

On eight randomly sampled Japanese targets per speaker (80 total), Tiny
got 73 correct with each classifier. Sequence got 72 with each. One
example on this subset is insufficient to establish a winner.

With models warm and one thread, median CPU milliseconds per second
of audio across one PTDB-TUG file per test speaker were 1.74 legacy,
1.72 sequence, 3.77 Praat, 5.14 WORLD and 211.45 Tiny. Full CREPE took
about 37 seconds of wall time for a 7.39-second clip in an initial run.
Only the two practice excerpts were compared with Full. On お父さん it
estimated 162 to 139 Hz and on 東京 174 to 188 Hz, supporting the
conclusion that the large spikes were tracking errors.

## Choosing a tracker

The sequence tracker is the dependency-free default. The optional
hybrid produced the most correct Japanese classifications
and reduced total error for the lower-pitched group at both offsets.
At the shared offset, however, the sequence tracker had lower overall
error (5.08% versus 5.14%) and fewer false voiced frames (2.05% versus
2.91%). The hybrid's small margin on Japanese warrants a fresh evaluation,
especially on naturally devoiced vowels, before relying on the extra grades.

On the same 39 usable practice takes, Praat measured 290 of 319 non-っ
mora and the hybrid measured 284. The hybrid increased graded comparisons
from 140 to 151 and preserved the short 今日 at 109 and 98 Hz. Praat
alone measured that word at 122 and 80 Hz. There are no reference tracks
for these practice takes. Both sequence and hybrid issued four warnings
and failed once on the other five recordings. Praat issued five warnings.
