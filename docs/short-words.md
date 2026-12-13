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

## Common Voice 7 Japanese single words

The local [Single Word Target Segment](https://mozilladatacollective.com/datasets/cmkzhp64p00wlno07elrmt20y) is under `~/data/audio/cv7-singleword/ja/`. It contains 644 MP3s. The three supplied splits partition the 592 validated clips (21.92 minutes) across 70 distinct contributor IDs. No contributor crosses a split. Exclude the 34 invalidated and 18 other clips. Twelve test clips appear byte-for-byte in both earlier Japanese Common Voice test sets. All splits here are for evaluation.

Local manifests and results are under `models/asr/cv7-singleword/`. The manifests reference the original files. Keep the audio and per-clip records private. The TSV sentence is already a kana prompt, including し, しち and く for four, seven and nine. Preserve it directly. The recordings have no verified mora boundaries or pitch labels.

| Split | Contributors | Clips | Recognized reading matches | Passed alignment | Pitch on at least one mora | Pitch on every mora |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Train | 17 | 204 | 156 | 190 | 189 | 157 |
| Dev | 17 | 192 | 140 | 181 | 180 | 167 |
| Test | 36 | 196 | 152 | 179 | 175 | 145 |
| All | 70 | 592 | 448 | 550 | 544 | 469 |

The paired ZIPA and ReazonSpeech recognizer receives no prompt for decoding. Literal matches total 402. The additional 46 all differ only by いーえ versus いいえ, which the app treats as compatible. One clip failed speech detection. Six passed alignment but lacked usable pitch. For 125 takes the free reading differed from the prompt and forced alignment still gave usable pitch. Across all 1,033 reference mora, 892 had reportable F0. These are coverage measurements. A high pitch count cannot establish correct timing or accent, and a devoiced vowel may legitimately lack F0.

### Diagnostic comparisons

- **Kanji readings.** Only five of 48 しち prompts matched in free recognition. In 28 cases the winning text was 七 and the dictionary chose なな. Scoring both readings acoustically favored しち in all 28. For the two 九 results, the comparison favored く once and きゅー once. Together these changes would give 477 compatible matches. The corpus lacks the reverse controls なな and きゅー. Check those before changing free recognition.
- **Long vowels.** Forcing the literal いいえ gave pitch on every mora for 41 of 52 takes. The practice dictionary's いーえ gave 48. The first い scored below 50 on 47 of 51 graded takes with the literal reading and two of 52 with the dictionary reading. Changing れい to れー reduced complete contours from 44 to 35 of 50. With れい, 35 of 46 graded れ scored below 50. A low score alone is weak evidence of a learner's difficulty with Japanese R sounds.
- **Wrong prompts.** Trying all 11 other readings on each of the 591 detected clips gave 139 accepted pairings out of 6,501 before pitch checks. Of those, 47 had at least one uncertain timing. The most common confusions were し paired with しち (25), しち with いち (21), and はち with はい (17).
- **Known vocabulary.** Ranking the 12 readings by CTC likelihood picked the listed prompt on 573 of 591 detected clips. As an exploratory second check, rejecting a passing prompt more than two natural log units behind the best of the 12 retained all 550 correct-prompt alignments and reduced accepted alternatives to 27. On the test split alone the counts were 179 retained and nine alternatives accepted out of 60 previously accepted. This threshold comes from inspecting this corpus. The app accepts arbitrary text and does not use this restriction.

### Resolving ambiguous readings

With UniDic installed, the combined recognizer now checks the winning spelling after pooling homophones and choosing the transcript. For a single kanji noun, optionally followed by が, it compares whole readings from the same UniDic word and part of speech. For 四, 七 and 九 (including digit spellings), only ordinary standalone readings compete. The robust head already supplies the logits. A switch requires a finite default alignment, evidence above blank for the alternative and a lead of more than eight natural log units over the runner-up. Supplied readings still determine practice timing. The pitch guide uses the accent entry for the selected reading.

Replaying the manifests with `reazon.recognize_audio` raised compatible matches from the baseline above to 168/204 train, 147/192 dev and 161/196 test, or 476/592 overall. The same clip failed speech detection. All 28 changes were 七 from なな to しち, bringing しち to 33/48. All 28 received the LH target in free practice. No transcript changed. The two 九 comparisons were too close to switch.

The margin was chosen after inspecting these data. As reverse controls, score the same spelling against cuts of the corresponding mora sequence from the JSUT manifest, padded by 150 ms of silence at each end, and the matching JVS short-word crops. All 23 なな, 171 きゅー, 31 よん and 221 きょー controls retained their readings. A きゅー cut favored く by as much as 6.36 log units. These are acoustic checks, often on training material or fragments of longer words. They cannot establish performance on independent, isolated digits. Forcing the spelling 明日 in this check changed three of 19 labeled あした cuts to あす. None of those three had 明日 as the actual winning transcript.

### Repeating the checks

Use the revision recorded in `summary.json`. Read the three TSVs by filename, confirm they match `validated.tsv`, and compare MP3 SHA-256 values with `models/asr/cv8-audit.jsonl` and `models/asr/cv25-audit.jsonl`. For each clip, call `analysis.analyze_audio` with the decoded recording, the literal kana in `reading`, `models/context` and `models/reazon-k2`. Count pronunciation and pitch only on results without warnings. On a pitch failure retain the independent reading and alignment decision from `zipa_mora.recognize_practice`. For the long-vowel check, change only the reading.

For contrastive checks, reuse the robust head's logits from the original padded take. Use `zipa_mora.prompt_alignment` on each candidate with the regular extra frame offsets for short speech. Compare `sequence_scores` for the 12 readings without a word prior. For the kanji diagnostic, use only readings of the winning character. The local `results.jsonl` stores alternative prompts that passed, per-reading gaps from the best candidate and the separate vowel and kanji checks. The following command reruns the stock prompted evaluator on test audio. It uses ZIPA alone and reports raw timing and pitch counts, including warned takes, so its summary uses different denominators from the table.

```sh
models/context/runtime/bin/python -m pitch_accent.evaluate models/asr/cv7-singleword/test.jsonl --mora-model models/context
```
