# Practice archive and pronunciation ratings

## Save microphone takes

The local practice page saves microphone recordings by default. Clear **Save microphone takes on this device** before recording to opt out. The preference is saved in this browser when local storage is available. Start the server with `--no-archive` to disable saving for every tab. Uploads, samples and terminal analysis stay outside this archive.

Each decoded recording has its own directory under `recordings/practice-v1/`. The saved ID starts with the eight characters shown on the page. Each directory contains a 16 kHz mono PCM `audio.wav` and a timestamped JSON file for each analysis. **Analyze again** with saving enabled records corrections against the same audio. The input fields, transcript, target, method, timing, pitch, feedback and scores stay together. Analysis errors are also retained for review. The original browser encoding is discarded. Keep the whole directory private. To forget a take, remove its directory and any listening studies made from it. There is no automatic expiry.

Each new practice take stores the **Native Japanese speaker** checkbox as a top-level `native_speaker` boolean. Changing the checkbox affects future recordings. Corrections retain the original tag. A missing or null value means the speaker status is unknown. The tag stays in the private study key and is hidden from listeners.

## Sample a listening round

From the project root, run the following with the practice Python environment and the local models. Omit the output directory to get a new random directory under `recordings/listening/` each time.

```sh
models/context/runtime/bin/python -m pitch_accent.listening sample recordings/listening/round-01 --rescore
xdg-open recordings/listening/round-01/listen.html
```

Each run scans `recordings/practice-v1/` and the drills listed in `recordings/learner-v1/manifest.jsonl`. A take with several analyses counts once, using its latest inputs. New takes enter the pool on the next run. An existing round stays fixed so that everyone hears the same clips.

- The default is eight clips without replacement. Selection spreads clips over distinct prompts before repeating one. Use `--uniform` to give every take equal probability, including repeated attempts at the same word.
- Use `--count 4` for a shorter round or `--archive recordings/practice-v1` to limit the pool to practice takes. The archive can also point at a different recordings root or a drill directory.
- `--rescore` runs the current practice models on the selection without modifying the archive. Without it, the report uses saved analyses where available. Drills have no saved scores. Failed analyses remain eligible for human judgments.
- `private.json` records the sample seed, take IDs, references and predictions. With an unchanged archive, `--seed` reproduces the selection. A new export always has new IDs. Send the **same HTML file** to all listeners in a round.

Review the audio for anything private. Share only `listen.html`. The page runs offline and contains your identifiable voice. Keep the key, individual answers and reports private. For a pilot, try five native Japanese listeners working independently in quiet surroundings. Avoid mentioning suspected errors, showing prompts or giving feedback. Ask each person to complete the page once and return the downloaded JSON. Reloading loses progress and assigns a fresh listener code. Keep your own preview downloads out of the responses folder.

### What listeners do

The page shuffles the clips for each pass. Eight clips mean 40 listening tasks plus any replays. Listeners can revise answers within a pass. Moving to a new question closes the previous pass.

1. Type what they heard in kana or kanji, even if only part of the utterance was clear. They may separately indicate that nothing was intelligible or that a recording problem prevented judgment.
2. Rate overall pronunciation naturalness from 1 to 5.
3. Rate vowel and consonant quality, pitch accent, and rhythm in three separate passes presented in random order. Each pass allows a comment and an independent abstention.

These are whole-clip impressions. To isolate a particular consonant or lexical accent, follow up with controlled words in similar contexts. For example, the kana あめ alone cannot distinguish 雨 from 飴.

### Read the results

Put each returned `ratings-*.json` in `recordings/listening/round-01/responses/` and run

```sh
python3 -m pitch_accent.listening report recordings/listening/round-01
```

The overall mean opinion score (`mos`) comes from the overall question alone. Each of `sounds`, `pitch` and `timing` has its own mean, count and votes. Skips contribute to none of the calculations for that question. Check `listener_means` for differences in how people use the scales.

Each clip's `responses` links transcriptions, scores and comments by listener. MeCab and the project's mora rules compare the reading to the reference. `match` includes equivalent long-vowel spellings. Inspect `review` by ear alongside the raw text and any mora edit distance. Dictionary ambiguities, partial answers and natural reductions can all produce differences. `unintelligible`, `skip` and `no_reference` are separate outcomes. No transcription outcome removes a rating.

The report compares sound judgments with mora support and pitch judgments with the fraction of measurable pitch movements matched. The timing comparison uses articulation rate in mora per second. A speaker can sound natural at several speeds, so a weak correlation here tells you little about rhythm accuracy. Check the paired clip counts, warnings and listener disagreement before drawing conclusions. Eight clips are useful for spotting examples to review. They give imprecise correlation estimates.

### Bias and interpretation

[Rosenberg and Ramabhadran](https://www.isca-archive.org/interspeech_2017/rosenberg17_interspeech.html) found substantial effects of both listener and text on MOS. [Cooper and Yamagishi](https://www.isca-archive.org/interspeech_2023/cooper23_interspeech.html) found that listeners adapt their scale to the range of samples. Both studies concerned synthesized speech. For this pilot, compare ratings on shared clips and avoid interpreting a difference in means across unrelated random rounds as improvement. For a progress test, mix earlier and later takes of the same prompts in one blinded round.

[Research on learner Japanese](https://www.jstage.jst.go.jp/article/onseikenkyu/19/3/19_KJ00010220645/_article/-char/en) suggests pitch and duration both affect perceived naturalness. [A review of second-language pronunciation measures](https://www.cambridge.org/core/journals/studies-in-second-language-acquisition/article/study-and-instrument-quality-in-perceptionbased-l2-pronunciation-research/1B8C91F183556A574F19514E499780E3) distinguishes intelligibility from other perceptual judgments. Asking for a transcription first preserves an unaided account of what was heard. Asking about specific features last avoids directing attention to those features during the overall judgment. Repetition can still produce familiarity and fatigue. If first-impression naturalness is the main outcome, collect that from a separate group using the single-pass format below.

## Original single-pass listening pilot

Open `recordings/listening/pilot/listen.html` locally. This self-contained page includes the 33 learner drills, with a new order per opening. It contains the voice itself, so treat it as identifiable. **Only the listener HTML is for sharing.** The separate `private.json` links random clip IDs to take IDs, prompts and predictions. There is no automatic upload or messaging.

For an initial pilot, ask five native Japanese speakers to rate independently, once each. Use headphones in a quiet place. The page asks how natural the Japanese pronunciation sounds overall, including accent and rhythm, on a scale from 1 to 5. Listeners can replay, mention specific sounds and skip clips they cannot judge. Each listener saves a JSON file at the end. Collect one file per person. Reloading generates a fresh listener code, so code checks alone cannot detect someone taking the test twice.

This is an informal pronunciation MOS study using five-point ratings. [ITU-T P.800](https://www.itu.int/rec/T-REC-P.800/en) covers transmission quality. The question here is about speech production. Keep ratings blind to feedback, avoid coaching listeners about suspected errors and keep the pilot out of future model training if it will serve as an evaluation set.

Put completed files in `recordings/listening/pilot/responses/` and run from the project root.

```sh
python3 -m pitch_accent.listening report recordings/listening/pilot \
  recordings/listening/pilot/responses/ratings-*.json
```

Each clip gets a vote count, individual ratings, mean opinion score and any comments. Skips are excluded. The report compares MOS separately with mean graded mora support and the fraction of measurable target pitch movements matched. Spearman correlations use tied ranks and omit unpaired clips. Fewer than three pairs or a constant ranking gives no correlation. Inspect coverage, listener disagreement and the largest discrepancies. A single listener's rating and an utterance-level mean cannot establish which individual sounds need practice. Repeated prompts from one speaker limit generalization.

## Make another single-pass study

Select the take directories explicitly, review the audio for anything private and use a fresh output directory. The latest analysis for each selected take supplies the predictions. For example, after replacing the example IDs with actual directory names, run

```sh
python3 -m pitch_accent.listening prepare recordings/listening/round2 \
  recordings/practice-v1/TAKE_ID_1 recordings/practice-v1/TAKE_ID_2
```

For a follow-up on らりるれろ, collect repeated words in carrier phrases, with similar non-R words interleaved. Ask about specific segments in a separate listening pass after collecting the overall scores.
