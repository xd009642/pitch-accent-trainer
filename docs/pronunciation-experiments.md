# Pronunciation experiments on held-out speech

The candidate models run offline. They rank a specific suspected pronunciation issue in a known reading. Their outputs have no calibration against listener judgments. They leave the practice server, recognition models and blind listening pilot unchanged.

## What worked

The main result is the ranking of **strong edits versus matched controls** on 281 JVS recordings from 20 held-out speakers. An AUC of 0.5 means chance ranking and 1 means perfect separation. AUC compares all measurable strong edits with all measurable controls in that category. Ties receive half credit. The last column gives a 95% bootstrap interval for the change from baseline to the trained detector, resampling all recordings of each speaker together 3,000 times with seed 42.

| Intervention | Pairs | Baseline AUC | Native model alone | Trained detector | AUC change interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shorten the second beat of a long vowel | 110 | .816 | .785 | .886 | +.049 to +.092 |
| Shorten っ | 74 | .924 | .898 | .953 | +.002 to +.059 |
| Replace a ら行 mora | 110 | .901 | .860 | .892 | −.028 to +.009 |
| Shift pitch | 110 | .596 | .758 | .764 | +.065 to +.256 |

Both pitch measurements were usable in 94 of the 110 pairs. The pitch baseline is the existing binary movement mismatch, which produces many ties. The trained detector uses continuous evidence. Other baselines rank by low raw ZIPA support. The comparisons use backend evidence before UI rounding or suppression. They do not measure ASR error, teacher agreement or the probability of an actual learner mistake.

On JSUT, a separate single-speaker check with 90 pairs per intervention, baseline and detector AUCs were .883 and .891 for length, .946 and .971 for っ, .883 and .869 for ら行, and .734 and .936 for pitch. Only 59 pairs had measurable pitch in both versions. Some JSUT texts also occur in JVS evaluation. The new training split shares neither speakers nor exact readings with evaluation. These checks cannot establish independence from the frozen encoder's pretraining.

## How the models work

The reference model uses 64,359 mora from 2,202 recordings by 68 JVS training speakers. Separate ridge regressions estimate individual and neighboring log durations, register-relative pitch and within-phrase pitch change. Predictors include the intended mora, phrase position, target H/L context, median mora duration and median F0 of the take. The acoustic reference averages normalized ZIPA features per mora. The native-only comparisons use the shortfall in expected two-beat duration for long vowels, individual duration for っ, the competing prototype margin for ら行 and absolute pitch movement residual for pitch.

Four regularized logistic regressions each use 160 training pairs. Timing models combine acoustic support, prototype distances, neighboring support and duration residuals. The consonant model uses the acoustic features. The pitch model uses the two pitch residuals. Unmeasured pitch transitions abstain at scoring time. Corpus H/L labels describe expected accent and may disagree with the performance.

The editor uses automatic corpus timings. Every modified waveform passes through ZIPA alignment and F0 measurement again with the original reading. The scoring features never use the edit timestamps. The experiment evaluates a specified mora, so it gives no guarantee that a detector will find the right location when scanning an entire sentence.

- Cut 70% or 10% from the middle of a long vowel’s second beat or a consonant closure, with a 5 ms crossfade.
- Shift one mora by five or half a semitone in the same direction using FFmpeg Rubber Band with formant preservation. Move against the expected rise or fall, choosing either direction on level targets. The nominal shift is approximate. On 110 and 220 Hz test tones an independent spectral check measured up to 0.23 semitones of error.
- Substitute らりるれろ with だじぬでど respectively, or transplant the intended mora as the control. Both donor recordings come from another take by that speaker within the same split, matched within 40 ms of the target duration. This tests category substitutions. It cannot diagnose an English R or identify tongue placement.

Across all splits there are 1,684 pairs and 3,368 edited waveforms. A mild edit or a transplant can itself sound unusual. The controls reduce the opportunity to detect a splice in isolation. Real learner errors can differ in magnitude, articulation and context.

## Transfer and calibration

The initial alert thresholds use the 95th percentile of each score among unmodified, aligned JVS development examples from 10 speakers. This is a research operating point. It does not reproduce the 50/100 display cutoff. The binary pitch baseline retains its existing rule. Because alerts were frequent on Common Voice, a follow-up used the more conservative of the JVS and FLEURS development cutoffs for each score. The models stayed fixed. This follow-up is exploratory because the initial transfer results motivated it.

| Detector | Alerts on Common Voice near 111 Hz | With FLEURS calibration | Strong JVS edits detected before and after |
| --- | ---: | ---: | ---: |
| Long vowel | 76/299 | 30/299 | 72 → 50 of 110 |
| Closure | 26/111 | 26/111 | 59 → 59 of 74 |
| ら行 | 97/423 | 35/423 | 88 → 75 of 110 |
| Pitch | 119/1,941 | 90/1,941 | 38 → 25 of 110 |

Of 310 Common Voice clips, 292 passed alignment, 16 had warnings and two lacked usable readings. The FLEURS check used 59 development clips and 113 test clips. Open JTalk provided readings and expected accent for transfer, so dictionary and alignment errors can contribute to alerts. Unedited Common Voice and FLEURS audio has no per-mora correctness judgment. Alert rates are not verified false-positive rates. The high closure alert rate warrants keeping the detector out of automatic feedback.

All 33 learner takes were reserved for evaluation. Two had alignment warnings. Neither threshold flagged any of the eight long vowels or six closures on the remaining takes. The only ら行 example, る in 駅まで歩きます, crossed just the initial threshold. Of 76 measurable pitch transitions, 16 crossed the initial threshold and nine crossed the conservative one. No human rating was used. The [blind listening pilot](listening.md) can measure overall agreement once responses arrive. A separate segment-level judgment would be needed to validate individual mora.

## Reproduction

From this checkout use a fresh disk-backed work directory. The processor IDs below select one hardware thread per physical core on this machine. The commands use existing JVS, JSUT, FLEURS and Common Voice data, the current ZIPA model, FFmpeg with Rubber Band, PyYAML for JSUT import and the local practice runtime for inference.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$PWD"
work="$(mktemp -d "$PWD/.pronunciation.XXXXXX")"
dest=models/pronunciation
py=models/context/runtime/bin/python
cores=0,2,4,6,8,10,12,14
taskset -c "$cores" python3 -m pitch_accent.prepare_jsut ~/data/audio/jsut_ver1.1 ~/data/audio/jsut-label > "$work/jsut.jsonl"
taskset -c "$cores" "$py" -m pitch_accent.pronunciation_data "$work/jsut.jsonl" "$work/cache"
taskset -c "$cores" "$py" -m pitch_accent.pronunciation_edits "$work/cache"
taskset -c "$cores" python3 -m pitch_accent.pronunciation_study "$work/cache" "$dest"
taskset -c "$cores" "$py" -m pitch_accent.pronunciation_transfer "$dest"
```

Training uses eligible JVS nonparallel utterances and up to eight shared prompts per speaker. The fixed strict test IDs come from `models/context/pair/jvs.jsonl`. The JSUT test set contains 422 usable clips. BASIC5000_2371 and BASIC5000_2620 were excluded because ゔぁ or ゔぇ was outside the head vocabulary.

Keep `native.npz`, `probes.npz`, `metrics.json`, `transfer.json`, `calibration.json` and the per-example JSONL outputs in the destination directory. Score arrays use the order baseline, native reference, trained detector, with higher values indicating stronger evidence of an issue. Paired rows list control first and strong edit second. Indices start at zero. The temporary work directory contains speech and feature caches and can be removed after verification.
