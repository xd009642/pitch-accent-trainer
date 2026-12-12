# Listening review for Kokoro Speech

Open `models/review-001/review.html` in a browser on the machine with the corpus. The 24 WAV excerpts live beside it in `clips/`. No server or network connection is needed. The context player points to the original FLAC, so moving the corpus breaks that player. The page contains local paths and corpus text. Keep the batch private.

## Automatic screening

For practice you can skip manual annotation. The [JSUT classifier experiment](accent-experiment.md) produced `models/kokoro-screened.jsonl`. Its 2,564 provisional suggestions agree with a single dictionary entry at a model score of at least 0.90. You can listen to the clips without making any decisions. Keep self-assessment separate from expert review.

## How to label a clip

1. Play the word with が, then the sentence if the segment sounds clipped or the word is unclear. The times under **Listen in context** are seconds from the start of the FLAC.
2. Choose what you hear. Use **0 · Flat** for no lexical drop, or select the last high mora before the fall. For はしが, LHH is flat, HLL drops after は and LHL drops after し. A rise at the start is compatible with flat.
3. Check **Show UniDic suggestions and measured pitch** after making an initial judgment. A missing dot indicates unavailable F0. You can change the choice or clear it. Skip when the reading, segmentation or contour is doubtful. A fall at a phrase boundary may be hard to distinguish from a lexical drop.
4. **Save decisions** downloads `decisions.jsonl`, including skips. Save before closing the tab. **Load decisions** restores the choices for that batch. Keep each batch's downloads separate.
5. **Export reviewed labels** writes only explicit accent choices to `reviewed.jsonl`. A choice of 0 is a label. Skips and untouched entries have none. The export retains the corpus ID, clip offset, suggested accents and automatic mora times. Listening review covers the accent only.

To inspect the contour estimator on the reviewed subset, use the batch directory as the audio root. Run this from the project root and adjust the download path as needed.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.evaluate ~/Downloads/reviewed.jsonl \
  --audio-root models/review-001 --mora-model models/mora.npz
```

This is a diagnostic on training books. The same recognizer proposed the clip boundaries. The acoustic filter also favors voiced examples and seeing suggestions can bias decisions. For a generalization estimate, reserve separate recordings and have listeners annotate them without seeing predictions or dictionary entries.

## Reproduce the index and batches

Use MeCab with [UniDic 2.1.2](dictionary.md), the [local checkpoint](kokoro.md) and FFmpeg. For this run the dictionary directory was `/home/xd009642/.cache/uv/archive-v0/-eDEUbJuE-zx6XmOZYsAM/unidic_lite/dicdir`. A fresh installation of unidic-lite can supply the path instead.

```sh
corpus="$HOME/data/audio/kokoro-speech-v1_3-xlarge-flac"
pitch_dic="$(python3 -c 'import unidic_lite; print(unidic_lite.DICDIR)')"
mkdir -p models
python3 -m pitch_accent.review_kokoro index "$corpus" --dictionary-dir "$pitch_dic" \
  > models/kokoro-candidates.jsonl
OMP_NUM_THREADS=1 python3 -m pitch_accent.review_kokoro pack \
  models/kokoro-candidates.jsonl models/review-001 --limit 24
```

Each pack needs a new directory. The printed next offset counts inspected candidates, including rejected ones. The first 24 clips used 28 candidates. To continue with the retained index, run

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.review_kokoro pack \
  models/kokoro-candidates.jsonl models/review-002 --offset 28
```

## What the index means

The index contains 7,922 proposed noun + が spans from 7,437 of 43,617 eligible Kokoro training utterances, with 1,708 distinct written forms. UniDic gave multiple accent positions for 666 spans. For example, 花弁が with the reading はなびらが has suggestions 3, 0 and 4. None of the suggestions populate `observed_accent`.

- The particle gives a final-accent noun a following mora on which a fall can be heard. Restricting this pass to nouns immediately followed by が avoids guessing the effect of inflection or other particles. The scan excludes kana-only surfaces, nouns immediately preceded by another noun or prefix, and words over eight mora.
- The dictionary pronunciation must match the complete phone-derived utterance reading, allowing compatible long-vowel spellings. Even a single earlier reading error can shift the slice. Punctuation blocks adjacency but takes no mora.
- The CTC model aligns the source sentence before cropping. The pack omits alignment warnings, internal gaps over 100 ms and mora shorter than 35 ms. The particle and at least one word mora must have measurable pitch. Dictionary and contour estimates may disagree. In the first batch the estimator returned a candidate on only 6 of 24 clips. That count measures coverage, not accuracy.
- The local check compared all 24 excerpts to their source samples, validated the relative times, exercised navigation and selection in jsdom, and round-tripped flat, final and skipped choices through the JavaScript data functions. Browser audio playback and listening judgments remain unverified.
