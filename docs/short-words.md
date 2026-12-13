# Short words in pitch practice

## Isolated long vowels

On three microphone takes of 今日, the combined recognizer returned きょー twice and きよー once. The two correct readings still produced errors because the brief voiced part of the vowel straddled the estimated boundary. Neither mora retained three pitch estimates inside its usual measurement window.

When either measurement is missing on an aligned two-mora long vowel, the analyzer looks for six consecutive 10 ms frame estimates at the boundary, allowing one frame of timing correction. At least four consecutive estimates must pass the ordinary YIN check. Up to two edge estimates can use a normalized difference threshold of 0.35 instead of 0.25. A gap or a step above 1.5 semitones between frames prevents recovery. The two medians use separate groups of three estimates. A successful recovery recomputes both measurements because the boundary can move. A failed recovery preserves any existing measurement and the original boundary. The analysis skips this pass across phrase boundaries, gaps in alignment, contractions and reading warnings.

Reanalysis returned falls of 112.9 to 103.7 Hz and 108.8 to 97.8 Hz. The きよー take still triggered the mismatch warning and received no grade. These recordings guided the fix. Two short runs of voicing cannot establish the naturalness of the accent, and the warning alone cannot distinguish a pronunciation difference from recognition error.

Across seven saved 今日 takes, this rule recovered one more complete pair, giving 116.9 and 108.4 Hz for a take that previously had only the first pitch. The other partial take had disjoint voiced runs. It retained its single 81.4 Hz measurement. In the [recording margin study](short-specialist.md#pitch-and-recording-margins), complete pairs without warnings rose from 56 to 82 across 119 versions of the same seven takes.

## Word extraction

Use the full [JSUT manifest](jsut.md) and the [prepared JVS directory](jvs.md). From the project root, choose a new output directory.

```sh
python3 -m pitch_accent.short_words models/jvs/data ~/data/audio/jvs_ver1.zip models/asr/jvs-short
```

Only nonparallel sentences with matching MeCab and aligned mora sequences supply word boundaries. Each word has two to four mora, no internal pause and no final closure. The cutter applies a 5 ms fade inside each edge and adds 200 ms of silence on each side. The WAV files and JSONL manifests stay local. The manifests retain source IDs, speaker IDs and timestamps so a crop can be checked against its sentence.

| Split | Speakers | Source sentences | Crops |
| --- | ---: | ---: | ---: |
| Train | 68 | 592 | 3,446 |
| Development | 10 | 96 | 584 |
| Test | 20 | 195 | 1,194 |

These are automatically timed connected-speech fragments. Word identities can repeat between splits. The split holds out JVS speakers, with no claim of unseen scripts in encoder pretraining or the full JSUT corpus.

## Adaptation pilot

Only the final 96-to-116 projection and bias of the robust ZIPA mora head were updated. The encoder, temporal convolutions, second head, language models and ReazonSpeech were frozen. Learner audio was evaluation-only. The installed weights are unchanged.

For each split, retain supported vocabulary, shuffle with seed 42, then run the usual speech detector and padded encoder. Of 3,000 sampled training crops, 2,996 passed. All 584 development crops and 1,193 test crops passed. Five training crops had the reading きょー. No test crop did.

Train with CTC loss, AdamW at 0.0004, batch size 32, length-sorted batches shuffled each epoch and four epochs. Compare words alone against mixing in 128 full training sentences. Select by total greedy edits across the development crops and 80 development sentences. The fourth word-only epoch had 271 and 161 edits respectively, versus 736 and 97 before training. The mixed fourth epoch had 274 and 166 edits. Full sentences alone gave 705 and 94.

The following results use beam decoding and count insertions, deletions and substitutions. Each comparison holds the decoder fixed.

| Evaluation | Clips | Reference mora | Original edits | Adapted edits |
| --- | ---: | ---: | ---: | ---: |
| JVS crops, robust head | 1,193 | 3,296 | 1,627 | 582 |
| Full JVS sentences, robust head | 100 | 2,686 | 115 | 152 |
| Common Voice 25 short clips, robust head | 392 | 1,339 | 664 | 541 |
| Common Voice 25 short clips, paired ZIPA with spelling | 392 | 1,339 | 592 | 470 |
| Common Voice 25 short clips, combined recognizer | 392 | 1,339 | 217 | 213 |
| Third-round learner drills, combined recognizer | 11 | 48 | 5 | 5 |
| Isolated 今日, combined recognizer | 3 | 6 | 2 | 2 |

Of 395 Common Voice test clips with two to four reference mora, three failed speech detection. Both combined systems matched 291 whole clips exactly. The paired ZIPA exact count fell from 174 to 164, despite the lower edit count. The large crop improvement did not transfer reliably to the app. The [short-utterance specialist study](short-specialist.md) tests variable recording margins, simulated microphones and pause-separated speech, including whole-clip accuracy and sentence performance.
