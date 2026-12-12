# Practice archive and pronunciation ratings

## Save microphone takes

The local practice page saves microphone recordings by default. Clear **Save microphone takes on this device** before recording to opt out. The preference is saved in this browser when local storage is available. Start the server with `--no-archive` to disable saving for every tab. Uploads, samples and terminal analysis stay outside this archive.

Each decoded recording has its own directory under `recordings/practice-v1/`. The saved ID starts with the eight characters shown on the page. Each directory contains a 16 kHz mono PCM `audio.wav` and a timestamped JSON file for each analysis. **Analyze again** with saving enabled records corrections against the same audio. The input fields, transcript, target, method, timing, pitch, feedback and scores stay together. Analysis errors are also retained for review. The original browser encoding is discarded. Keep the whole directory private. To forget a take, remove its directory and any listening studies made from it. There is no automatic expiry.

## Blind listening pilot

Open `recordings/listening/pilot/listen.html` locally. This self-contained page includes the 33 learner drills, with a new order per opening. It contains the voice itself, so treat it as identifiable. **Only the listener HTML is for sharing.** The separate `private.json` links random clip IDs to take IDs, prompts and predictions. There is no automatic upload or messaging.

For an initial pilot, ask five native Japanese speakers to rate independently, once each. Use headphones in a quiet place. The page asks how natural the Japanese pronunciation sounds overall, including accent and rhythm, on a scale from 1 to 5. Listeners can replay, mention specific sounds and skip clips they cannot judge. Each listener saves a JSON file at the end. Collect one file per person. Reloading generates a fresh listener code, so code checks alone cannot detect someone taking the test twice.

This is an informal pronunciation MOS study using five-point ratings. [ITU-T P.800](https://www.itu.int/rec/T-REC-P.800/en) covers transmission quality. The question here is about speech production. Keep ratings blind to feedback, avoid coaching listeners about suspected errors and keep the pilot out of future model training if it will serve as an evaluation set.

Put completed files in `recordings/listening/pilot/responses/` and run from the project root.

```sh
python3 -m pitch_accent.listening report recordings/listening/pilot \
  recordings/listening/pilot/responses/ratings-*.json
```

Each clip gets a vote count, individual ratings, mean opinion score and any comments. Skips are excluded. The report compares MOS separately with mean graded mora support and the fraction of measurable target pitch movements matched. Spearman correlations use tied ranks and omit unpaired clips. Fewer than three pairs or a constant ranking gives no correlation. Inspect coverage, listener disagreement and the largest discrepancies. A single listener's rating and an utterance-level mean cannot establish which individual sounds need practice. Repeated prompts from one speaker limit generalization.

## Make another study

Select the take directories explicitly, review the audio for anything private and use a fresh output directory. The latest analysis for each selected take supplies the predictions. For example, after replacing the example IDs with actual directory names, run

```sh
python3 -m pitch_accent.listening prepare recordings/listening/round2 \
  recordings/practice-v1/TAKE_ID_1 recordings/practice-v1/TAKE_ID_2
```

For a follow-up on らりるれろ, collect repeated words in carrier phrases, with similar non-R words interleaved. Ask about specific segments in a separate listening pass after collecting the overall scores.
