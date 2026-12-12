# Speed, pitch and tempo for mora recognition

The [joint model](joint-training.md) already used augmentation during its original 12 epochs. The trainer independently stretches the log-mel sequence in time and resamples its frequency bands, each with probability 0.75. The speed factor is uniform from 0.82 to 1.15 and the mel-axis scale from 0.90 to 1.10. Interpolating features cannot reproduce every change in the waveform's harmonics and transients.

The [Kaldi three-way recipe](https://github.com/kaldi-asr/kaldi/blob/master/egs/wsj/s5/utils/data/perturb_data_dir_speed_3way.sh) and [Ko et al. (2015)](https://www.isca-archive.org/interspeech_2015/ko15_interspeech.pdf) motivate changing playback speed before extracting the features. At 0.90× speed, a 150 Hz tone becomes 135 Hz and two seconds last about 2.22 seconds. The direction is reversed at 1.10×. This couples a lower pitch with slower speech, which is only one possible relationship between those properties.

## Controlled comparison

Each run starts independently from `models/joint/mora.npz` and uses seed 42. The training set comprises all 1,286 eligible [Japanese FLEURS](japanese-asr.md) training clips, including long sentences, and 1,659 JVS nonparallel training clips. The JVS speaker holdouts are unchanged. No Common Voice or learner examples enter training. All four models see each clip three times with the same batch membership, order and number of optimizer steps.

| Run | What changes across the three passes |
| --- | --- |
| Original | The same unmodified audio each time |
| Features | The existing random time and mel-axis transforms on batches |
| Speed | Original waveform plus playback at 0.90× and 1.10×, once each |
| Separate | Original waveform, one tempo-only change and one pitch-only change. Each factor is drawn independently from 0.90 and 1.10 |

For the waveform runs, the order of the three versions is randomized for each clip. SoX processes mono float samples at the source rate, 16 kHz for FLEURS and 24 kHz for JVS. It uses `speed`, speech-mode `tempo -s` or `pitch` with a shift of 1,200 times the base-two logarithm of the factor in cents. The pitch effect shifts the spectrum as well as fundamental frequency. The app extracts fresh features and computes CTC lengths from the transformed signals before padding. A slowed training example can exceed 15 seconds. Only the original input has the 15-second import limit.

This experiment keeps the kana transcript for every version. It supplies no duration, F0 or accent targets to CTC. Never reuse absolute mora boundaries from the original recording on the modified audio. The boundary and pitch evaluations use untouched recordings. The separate accent classifier and trigram prior remain fixed.

The optimizer uses AdamW with initial learning rate 0.00015 and cosine decay to 0.00003 over three passes. Each pass has 185 batches of up to 16. Folded normalization statistics stay fixed. All reported models come from pass three so each comparison uses 555 updates, regardless of earlier development scores. A single training seed limits conclusions about small differences.

## Results

Keep the joint model for general practice. All four fine-tuning runs improved Common Voice, with little separation between them. The waveform methods did not clearly improve on the existing feature augmentation there. The separate pitch and tempo run is worth retaining for JVS and FLEURS comparisons, though it also lost accuracy on the two corpora omitted from fine-tuning.

The table gives unprompted mora error in percent. Lower is better. Joint is the unchanged base. Original includes the extra training steps on unmodified audio.

| Evaluation | Scored clips | Joint | Original | Features | Speed | Separate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Common Voice 25 | 7,569 | 50.75 | 49.05 | 48.93 | 48.95 | 48.96 |
| Near 111 Hz | 310 | 49.53 | 48.06 | 48.30 | 48.87 | 48.33 |
| Near 4.35 mora/s | 874 | 65.32 | 62.53 | 61.27 | 62.17 | 62.17 |
| Strict JVS | 281 | 14.02 | 13.94 | 14.30 | 14.23 | 13.61 |
| FLEURS | 113 | 44.46 | 43.59 | 43.20 | 44.41 | 42.93 |
| JSUT | 424 | 7.97 | 9.35 | 10.14 | 9.87 | 9.87 |
| Kokoro | 174 | 11.91 | 15.23 | 15.56 | 15.78 | 14.87 |

Use the [joint evaluation protocol](joint-training.md#evaluation-protocol). All Common Voice and FLEURS references are estimated readings. Speech detection excluded the same 81 Common Voice and one FLEURS clip as before. The first three rows overlap. The pitch subset uses one clip per contributor from the [nearby manifest](japanese-asr.md#comparison-near-111-hz). The exploratory rate subset uses all scored Common Voice clips with 3.35–5.35 reference mora per trimmed second, inclusive, from 604 contributors. This proxy includes internal pauses and is sensitive to prompt length and trimming.

For each paired comparison, resample contributors with replacement 5,000 times using seed 42. Keep all recordings for each sampled ID and recompute total edits divided by total reference mora. Across 2,140 Common Voice IDs, the 95% interval for speed minus features was −0.14 to +0.19 percentage points. For separate minus features it was −0.13 to +0.19. On the 20 JVS speakers, separate beat features by 0.69 points, though the interval for separate minus original included zero (−0.73 to +0.08). These are exploratory intervals across speakers with fixed models. All four models gave the same median and 90th percentile JVS boundary errors of 20 and 60 ms against automatic alignments.

Across the eleven learner takes, joint made 45 edits over 48 reference mora. Original made 50, features 51 and both waveform runs 49. Insertions can push error above 100%. On `japanese.wav`, joint, original, features and speed made eight errors each, and separate made nine. Use the existing [personal checkpoint](fleurs-transfer.md) for the learner. Nothing in this comparison establishes improved pitch accent accuracy.

The four runs took 6 minutes 43 seconds combined on two low-priority logical CPUs, followed by 9 minutes 32 seconds of evaluation. Local checkpoints are under `models/speed/seed42/`. Logs and predictions live in `models/speed/`. In `results.json`, use the listed model order for counts and rates. Interval rows correspond to speed and separate, with columns for joint, original and features. Negative differences favor the waveform run.

## Reproduce

Install SoX alongside the existing training dependencies. Prepare the extended FLEURS and JVS folders as in [joint training](joint-training.md#low-priority-reproduction). That page defines the low-priority shell function and `work` variable used below. Choose a new output directory. The script runs the four conditions sequentially and keeps perturbed audio in memory only.

```sh
out=models/speed/reproduction
run_quiet_training python3 -m pitch_accent.train_speed models/joint/mora.npz \
    "$work/fleurs" "$work/jvs" "$out" --threads 2 --seed 42
run_quiet_training python3 -m pitch_accent.benchmark_asr models/asr/cv25/test.jsonl \
    "$out/original.npz" "$out/features.npz" "$out/speed.npz" "$out/separate.npz" \
    --workers 2 > "$out/cv25.jsonl"
for model in original features speed separate; do
    run_quiet_training python3 -m pitch_accent.benchmark_jvs "$work/jvs/unseen.jsonl" \
        --mora-model "$out/$model.npz" --workers 2 > "$out/jvs-$model.json"
done
```
