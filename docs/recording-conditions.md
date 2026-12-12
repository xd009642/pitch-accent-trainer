# Recording conditions and pronunciation feedback

These paired tests vary the signal while keeping the speaker and reading fixed. They measure how consistently the current pipeline scores a recording. The original pitch estimate can itself be wrong. The tests provide no listener judgments, microphone identification or ASR error rates.

## What changed on the same speech

The [pronunciation study](pronunciation-experiments.md) supplies 281 held-out JVS clips from 20 speakers, the frozen models, conservative alert thresholds and 404 matched pairs of edits. Each waveform goes through alignment and pitch tracking again. All 281 clips aligned in each condition. Low support counts raw acoustic scores below 0.5 among 7,596 mora. Pitch agreement includes missing measurements as misses among 6,571 originally measurable mora. Large changes count only measurable differences over three semitones. The final column counts experimental detector alerts among 160 unedited closures.

| Input | Low support | Within one semitone | Large changes | っ alerts |
| --- | ---: | ---: | ---: | ---: |
| Original | 292 | 6,571 | 0 | 10 |
| Gain −18 dB, 16-bit | 284 | 6,564 | 1 | 10 |
| Mono Opus at 32 kb/s | 301 | 6,542 | 1 | 11 |
| Clipping at twice the speech level | 305 | 6,552 | 2 | 10 |
| Background from japanese.wav | 333 | 6,506 | 1 | 10 |
| Approx. 250–3,400 Hz | 310 | 5,877 | 255 | 12 |
| Simulated room | 468 | 5,794 | 95 | 11 |
| Pink noise 20 dB below speech | 571 | 6,425 | 4 | 17 |
| Pink noise 10 dB below speech | 2,058 | 5,312 | 78 | 55 |
| Room, limited band and noise 15 dB below speech | 2,484 | 4,116 | 436 | 65 |

Speech level uses the 90th percentile of 25 ms frame RMS to reduce sensitivity to quiet margins. Noise amplitude uses whole-noise RMS. The room has reflections around 8, 13 and 19 ms and a diffuse tail decaying by 60 dB in 450 ms. The background test loops 4.34–5.24 s of the local japanese.wav with a 20 ms crossfade and varying offsets, 25.92 dB below speech. This estimates the effect of that particular quiet interval. It cannot reproduce the microphone response, room acoustics or changes in noise during speech.

## Frequency response

To separate the two ends of the band, apply smooth high-pass and low-pass filters separately and together. Group JVS speakers by median measured mora pitch in their original recordings. Nine speakers fall below 150 Hz and eleven above. The lowest speaker median was 121 Hz. These groups describe voices in this sample and cannot separate pitch from other speaker characteristics.

| Approximate passband | Below 150 Hz, of 2,842 | Higher, of 3,729 | Learner, of 123 |
| --- | ---: | ---: | ---: |
| Above 250 Hz | 82.2% | 95.4% | 85 |
| Below 3,400 Hz | 99.5% | 99.6% | 122 |
| 250–3,400 Hz | 82.0% | 95.1% | 85 |
| 80–3,400 Hz | 99.1% | 99.6% | 120 |

The same one-semitone agreement criterion applies throughout. Preserving bass mattered most for the lower voices. A 250 Hz high-pass filter alone left acoustic support nearly unchanged on JVS, yet introduced 257 large pitch changes. This is a simulated sensitivity test. It cannot establish which filters were active in the original recording.

## Learner recordings

All 33 drills were evaluation-only. None reached either digital limit in the original 16-bit PCM. Median peak after decoding was −9.4 dBFS. The older japanese.wav is different, with 0.51% of its original samples at a digital limit. There is no reason here to increase gain. Prefer a quiet location and a recording mode that preserves low frequencies.

Two original drills had alignment warnings. Of 142 mora in the remaining 31, 123 had pitch. Six of the 19 gaps were っ, deliberately excluded because the closure need not be voiced. Four were す and three were しゃ. Missing pitch by itself cannot diagnose pronunciation. Lowering gain retained all 123 within one semitone and Opus retained 122. Heavy noise lost five previously aligned takes. The report counts alignment losses separately and compares mora only on takes that aligned on both sides.

## Testing noise suppression

The offline filter bypasses takes with at least 32 dB between the 10th and 90th percentiles of frame level. This contrast is a proxy for background conditions. On other takes it estimates stationary noise from the quietest 15% of spectral frames and limits attenuation to a minimum amplitude gain of 0.12. A separate pitch-only pass reuses the original alignment and accepts only missing estimates within seven semitones of the take median, excluding っ.

- Under the heavier pink noise, filtering the whole signal increased low support from 2,058 to 2,156 mora. On the original learner recordings it lost two previously aligned clips and recovered one.
- Pitch-only recovery added 313 estimates within one semitone and six more errors over three semitones in heavy noise. In the combined condition it added 279 close estimates and 107 large errors. It filled only two gaps in the original drills, with no independent pitch reference for either.
- On 74 paired っ edits, alerts on mild cuts rose from 1 to 21 under heavy noise and to 22 with full filtering. Alerts on strong cuts were 59, 66 and 69 respectively. On the 110 pitch pairs, both edits were measurable in 94 original, 54 noisy, 79 filtered and 71 pitch-only cases. On the 53 jointly measurable pairs the respective ranking AUCs were .800, .816, .811 and .816.
- On the Common Voice cohort near 111 Hz, the filter bypassed 106 of 111 graded closures, including 24 of 26 alerts. Among the other five closures, alerts rose from two to three. This contrast rule leaves most of the original issue unexplained.

Both filters remain offline. The measurements support preserving the original audio for scoring and testing microphone settings with matched recordings before changing the practice app.

## Reproduction

Run from this checkout with the existing pronunciation study artifacts, JVS archive, local recordings, Common Voice data and FFmpeg with libopus and Rubber Band. The CPU list selects eight physical cores here. Each stage creates a fresh file. Outputs contain measurements and identifiers. Transformed speech stays in memory.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
out="$(mktemp -d "$PWD/models/pronunciation/conditions.XXXXXX")"
cores=0,2,4,6,8,10,12,14
for stage in matched bandwidth ambient filtered edits recovery; do
    taskset -c "$cores" models/context/runtime/bin/python -m pitch_accent.recording_conditions \
        --stage "$stage" "$out/$stage.jsonl"
done
taskset -c "$cores" python3 -m pitch_accent.condition_report "$out"
```

The retained run is in `models/pronunciation/conditions/`. Its `report.json` includes raw counts, boundary shifts, detector alerts and comparisons on jointly measurable pairs.
