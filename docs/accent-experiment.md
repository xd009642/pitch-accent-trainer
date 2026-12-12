# Locating a drop inside a phrase

The training target comes from the [JSUT BASIC5000 manual prosodic annotations](https://github.com/sarulab-speech/jsut-label). The Julius boundaries are automatic. The model receives the phrase and mora boundaries. It does not have to discover them from continuous audio.

## What counts as an answer

For a phrase of N mora, predict 0 for no internal drop or k for a drop after mora k, where 1 ≤ k < N. The [Open JTalk HTS context writer](https://github.com/r9y9/open_jtalk/blob/master/src/jpcommon/jpcommon_label.c#L733-L739) encodes an unaccented phrase with the phrase length in the F field. Both 0 and N map to 0 here. An isolated word ending high can be flat or final-accented. With an attached が, a word-final fall is internal to the combined phrase.

The model operates on 2–9 mora to cover the practice vocabulary plus an optional particle. The reference label is the annotated phrase category. A visible fall in the acoustic contour can also result from sentence intonation. Agreement with a category on read speech does not establish how a listener would judge a learner.

## Model and controls

For each mora, measure median voiced F0 in four successive bins. Express it relative to the phrase median in units of three semitones, clipped at ±9 semitones. Include voicing masks, log duration, first and last position flags and a valid-mora mask. Missing bins remain distinguishable from measured pitch at the median. Changing the speaker's register by a constant frequency factor leaves the relative pitch features unchanged.

Three convolution layers with 48 channels score each interior boundary. A separate output on the pooled representation scores no internal drop. Softmax excludes positions beyond the last interior boundary. The network sees no kana, dictionary, word identity or HTS accent field as input. The experiment selects weights by development cross-entropy over 18 epochs. It trains a second network with pitch values set to zero, retaining the voicing and timing cues. This isolates the contribution of the measured F0 values in this architecture.

Compare both networks against predicting no internal drop and against the practice tool's existing two-level fit. The fit may abstain. Read accuracy together with coverage. For internal drops, a correct answer must give the exact position. The 0.90 score cutoff was chosen before fitting. It is a screening threshold, not a calibrated probability.

## Run locally

Prepare the three [JSUT manifests](jsut.md) and install the training extra. Keep the split by whole utterance so phrases from the same utterance cannot occur on opposite sides of the split.

```sh
export OMP_NUM_THREADS=1
mkdir -p models/jsut/phrases
for split in train dev test; do
  python3 -m pitch_accent.phrase_data jsut "models/jsut/$split.jsonl" \
    > "models/jsut/phrases/$split.jsonl" || break
done
python3 -m pitch_accent.train_accent benchmark models/jsut/phrases \
  models/jsut/accent.pt > models/jsut/accent-results.json
```

## Screening Kokoro

The [dictionary index](label-review.md) provides noun + が locations in training books. The Kokoro mora model aligns each sentence first. The same pause, duration, warning and pitch checks as the listening batch apply. These are automatically selected spans and may differ from actual accent phrases. The network predicts the location of a drop before comparing its answer with UniDic.

```sh
export OMP_NUM_THREADS=1
python3 -m pitch_accent.phrase_data kokoro models/kokoro-candidates.jsonl \
  > models/kokoro-phrases.jsonl
python3 -m pitch_accent.train_accent screen models/kokoro-phrases.jsonl \
  models/jsut/accent.pt > models/kokoro-screened.jsonl
```

Only agreement with a single dictionary entry at a model score of at least 0.90 yields a `provisional_accent`. The output includes all screened candidates so disagreements and abstentions are available for inspection. Join on `id` with the original index to find the FLAC. No automatic decision sets `observed_accent`. To measure transfer, have an independent trained listener check a sample across score ranges, including rejected items and both flat and accented dictionary entries.

## Results on JSUT v1.1

The pitch model used 18,605 training and 2,479 development phrases. The 2,385 test phrases come from 424 separate utterances by the same speaker. The HTS conversions for all 23,911 imported phrases, including lengths outside model scope, matched the phrase lengths and internal drops in the [alternate JSUT symbol transcription](https://github.com/sarulab-speech/jsut-label/tree/master/e2e_symbol). Both encodings come from the same annotations. This checks label conversion, not annotation quality.

| Method with Julius times | Correct / issued | Agreement when issued | Test coverage |
| --- | ---: | ---: | ---: |
| Always no internal drop | 762 / 2,385 | 31.9% | 100% |
| CNN with pitch values removed | 1,201 / 2,385 | 50.4% | 100% |
| Two-level fit | 287 / 457 | 62.8% | 19.2% |
| CNN with relative F0 | 2,053 / 2,385 | 86.1% | 100% |
| Same CNN with score ≥ 0.90 | 1,392 / 1,441 | 96.6% | 60.4% |

Of 1,623 phrases annotated with an internal drop, the full model gave the exact position for 1,361. The 96.6% figure describes only the selected subset with supplied timings. The practice page also applies alignment, duration and pitch checks before displaying feedback. There is no measured learner accuracy.

### Replacing the timings

To check the cost of automatic alignment, keep the known reading and phrase membership and replace the Julius times with a CTC forced alignment. The extraction step excludes utterances with unsupported readings or alignment warnings. Use this command with the desired mora checkpoint.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.phrase_data jsut models/jsut/test.jsonl \
  --mora-model models/mora.npz > models/jsut/ctc-test.jsonl
OMP_NUM_THREADS=1 python3 -m pitch_accent.train_accent evaluate \
  models/jsut/ctc-test.jsonl models/jsut/accent.pt > models/jsut/ctc-accent-results.json
```

The original Kokoro checkpoint supplied timings for 1,936 of 2,385 test phrases. On those exact phrases, the classifier matched 1,649 labels with Julius timings (85.2%) and 1,545 with the Kokoro timings (79.8%). At the 0.90 cutoff with Kokoro timings it matched 978 of 1,067 issued guesses (91.7%). Phrase membership is still supplied in both cases.

### Kokoro screening results

Of 7,922 proposed spans, 6,690 passed acoustic filtering. There were 6,112 single-entry suggestions. Among these the original two-level fit issued 2,163 predictions, agreeing with the dictionary 819 times. The trained model scored at least 0.90 on 2,907 single-entry examples and agreed on 2,564, spanning 803 written forms. The remaining 343 high-scoring conflicts are useful review candidates. The 578 spans with multiple dictionary accents received no provisional label.

Agreement here is a consistency check. The voices, aligner and method of locating a phrase all differ from JSUT. The model never trained on these proposed Kokoro accent labels. The 2,564 suggestions are retained in `models/kokoro-screened.jsonl` alongside the other predictions and their scores.

### Previously unseen phrase readings and noun drills

The split groups complete utterances, so some short phrases recur. With Julius timings the classifier matched 803 of 915 phrases whose kana also occurred as training phrases (87.8%) and 1,250 of 1,470 with new phrase readings (85.0%).

For a closer approximation to word practice, I ran the same UniDic candidate search over the 424 test utterances using jsut-label's `text_level2`. Of 76 noun + が spans, 66 coincided exactly with a whole 2–9 mora annotated phrase by utterance, offset and phonetic reading. The model matched 59 of those 66. At the 0.90 cutoff, 46 of 47 issued estimates matched. Requiring a single agreeing dictionary entry selected 39 examples, all matching. With the original Kokoro CTC timings, only 53 of the 66 passed the utterance check, and 32 of 34 high-scoring predictions matched. These are small, selected samples from one speaker. A valid phrase boundary is a prerequisite here. The Kokoro screening process cannot independently confirm that boundary.

### Mixed-corpus alignment

Repeating the CTC timing check with `models/jsut/mixed.npz` retained 2,376 test phrases, excluding two recordings with unsupported mora. The accent model agreed on 1,977 (83.2%), compared with 2,047 (86.2%) on the same phrases using Julius timings. At the 0.90 cutoff with mixed-model timings, it agreed on 1,202 out of 1,252 issued estimates (96.0% at 52.7% coverage of the retained set). For the 66 matching noun + が phrases, 55 predictions matched overall and 38 of 39 matched at the cutoff. The JSUT speaker was in both training sets. Results are in `models/jsut/mixed-accent-results.json`.

See [practice usage](usage.md#try-the-jsut-accent-model) for the opt-in model. The recorded sentence in `japanese.wav` has 15 mora and several phrases. It is suitable for checking the recognizer, while the drop model requires one short phrase.
