# Local JLAB practice and dialogue screening

Choose **Random** beside **Practice prompt** to draw a sentence and see its pitch estimate. A page session shuffles through 120 sentences before repeating. The button appears when `models/asr/jlab/practice.json` exists. The preview keeps the saved reading and recomputes phrase breaks with Mecari or Open JTalk. This matters for ambiguous readings such as 下りて in 椅子から下りてください. With neither predictor installed, the app uses the saved H/L sequence.

## Selection

Only the JLAB A package and its corresponding `../scraping/anki-sentences.json` export supplied notes. Both TTS gap-deck packages were excluded. All 120 prompts came from reviewed cards. Candidate filtering allowed at most one kanji outside the familiar list and two lemma strings outside the combined vocabulary per prompt. The deck reading and pitch frontend had to agree on mora, allowing particle and long-vowel variants. Selection favored underrepresented sounds, followed by a manual text pass for everyday language. Review history measures exposure and cannot establish recall.

The pool spans 7–18 mora per prompt, 1,347 total and 81 distinct mora. It includes 13 ら, 14 り, 25 る, 17 れ, 10 ろ, 42 っ, 57 ん and 56 long marks. All prompts passed preview generation with the local practice dictionaries.

## Training candidates

The original audio is used only for the separate ASR corpus. From 2,076 notes, 45 clips from 37 source titles survived screening, with 512 mora over 97.38 seconds. There are 14 clips below 150 Hz median pitch. Each accepted WAV is 16 kHz mono PCM16. `models/asr/jlab/train.jsonl` uses relative audio paths and includes the original sentence, estimated spoken reading, duration and provenance. `audit.jsonl` records the first rejection reason per note. All 45 passed the alignment check. No weights changed.

The importer checks archive media checksums and pairs filenames to note IDs. Stereo side power must be at least 25 dB below the center. Frame levels must span at least 22 dB between the 10th and 90th percentiles. Additional checks reject near-clipping, short clips, sustained tones, low voicing, extreme delivery rates and pitch excursions over 13 semitones. The 95–290 Hz median range is a conservative sampling choice informed by JVS. It excludes some natural voices and cannot certify acting style.

The combined recognizer must match the estimated reading without a ZIPA fallback. The separate ZIPA reading may differ by at most one mora or one sixth of the reference length, whichever is greater. Equivalent long vowels and kana are normalized for duplicate and held-out checks. The recognizers participated in selection, so this set favors speech they already handle. Keep it out of validation, pitch target calibration and listener-quality benchmarks.

A synthetic check mixed a three-note backing track with two sustained tones into each retained clip, using different frequencies from tuning. At 15 dB below clip RMS, the background checks caught all 45 centered and all 45 stereo mixes. At 25 dB below clip RMS they caught 33 centered and 12 stereo mixes. Quiet or changing music and stylized deliveries can still pass. No human listening labels are available.

## Rebuild on this machine

The local selection in `models/asr/jlab-selection.json` fixes the curated note IDs. The exclusion snapshot in `models/asr/jlab-exclusions.json` covers the prepared JSUT, nonparallel JVS, Kokoro, FLEURS and Common Voice evaluation readings and local learner prompts at extraction. The exporter also reserves every practice-pool reading. Refresh the exclusions if changing evaluation data. Keep these files with the local corpus.

Use FFmpeg, zstd, MeCab and the practice environment with both recognizers. Each stage creates fresh output. Choose a new destination next to the selection and exclusions. The work directory contains intermediate audio and can be removed after verification.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
work="$(mktemp -d "$PWD/.jlab.XXXXXX")"
for stage in screen recognize export; do
    taskset -c 0,2,4,6,8,10 models/context/runtime/bin/python -m pitch_accent.prepare_jlab \
        "$stage" "$work/clips" --output models/asr/jlab-repeat
done
```
