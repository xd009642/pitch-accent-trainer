# Native speech benchmark

The [Kokoro split and model](kokoro.md) provide 174 eligible clips from a book excluded from training, with 4,525 reference mora over about 794 seconds. Readings range from 11 to 47 mora. This benchmark primarily tests running speech. Short word practice and new speakers require separate checks.

## Reproduce

After [building the manifests](kokoro.md#prepare-and-train), run these from the project directory. Each evaluator output includes the summary and per-clip results. The thread limit reduces contention on machines with threaded numerical libraries.

```sh
export OMP_NUM_THREADS=1
corpus="$HOME/data/audio/kokoro-speech-v1_3-xlarge-flac"
test_set=models/kokoro/test.jsonl
python3 -m pitch_accent.evaluate "$test_set"
python3 -m pitch_accent.evaluate "$test_set" --mora-model models/mora.npz
python3 -m pitch_accent.evaluate "$test_set" --mora-model models/mora.npz --recognize
python3 -m pitch_accent.evaluate docs/kokoro-timings.jsonl --audio-root "$corpus"
python3 -m pitch_accent.evaluate docs/kokoro-timings.jsonl --audio-root "$corpus" --mora-model models/mora.npz
python3 -m pitch_accent.check_pitch "$test_set"
```

## Recognition and coverage

| Known-reading analysis | Clips analyzed | Nonempty intervals | Mora with F0 | Warnings |
| --- | ---: | ---: | ---: | ---: |
| Acoustic template | 174 | 4,521 | 3,420 | 0 |
| Kokoro mora CTC | 174 | 4,525 | 3,070 | 1 |

A nonempty interval can be wrong. F0 coverage also depends on vowel devoicing, closures and the amount of voiced audio inside each estimated span. The flagged CTC take is included in the counts.

With no prompt, the recognizer returned a reading on all 174 takes. It made 507 edits over 4,525 mora (11.20%) and 546 over 4,605 kana characters (11.86%). Only 17 transcripts matched exactly. The evaluator counts reference-matched timing and pitch coverage only for those exact matches in open mode. Kana error is based on the phonetic spelling in the manifest, including long-vowel marks. The same predictions appeared with and without a prompt.

On `japanese.wav`, open recognition made 14 edits over 16 reference characters. The guess triggered the uncertainty warning. With the correct prompt, the model placed 15 mora with 9 pitch measurements. The default template placed 15 with 11 measurements. Use the prompt for this voice. Recognition error on the test book substantially understates the difficulty of transfer to this recording.

## Timing spot check

[Approximate intervals](kokoro-timings.jsonl) cover Gongitsune clips 00001, 00010 and 00083. I estimated boundaries visually from spectrograms using the reference readings, before comparing the predicted spans. The marks follow visible speech transitions, bursts, frication and pauses. Divisions within sustained vowels and nasal transitions are particularly subjective. These clips were used during development to diagnose pause handling. Treat this as a diagnostic sample with approximate labels.

| Backend | Scored starts and ends | Median absolute difference | 90th percentile |
| --- | ---: | ---: | ---: |
| Acoustic template | 76 / 76 | 21.5 ms | 139 ms |
| Kokoro mora CTC | 76 / 76 | 15 ms | 90 ms |

There are 38 mora. The evaluator counts each start and end, so neighboring spans can share a boundary. Differences of a few milliseconds are below the precision of this visual review.

## Pitch tracking

For each clip, the consistency check changes playback speed by linear resampling. A periodic component at frequency F should move to 0.9 F or 1.1 F. The comparison uses every tenth probe frame to coincide exactly with source analysis hops, includes originally voiced frames whose expected pitch lies in range, and reports paired frames separately.

| Speed | Eligible | Voiced in both | Median absolute error | 90th percentile | Over 100 cents |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.9× | 4,017 | 3,981 | 2.14 cents | 11.00 cents | 3 |
| 1.1× | 3,276 | 3,269 | 2.10 cents | 10.56 cents | 3 |

One semitone is 100 cents. A systematic octave error in both tracks can pass this test. No native accent accuracy is available from these transcripts. For a useful next evaluation, collect isolated words with following particles from multiple speakers and independently label perceived downsteps, pauses and missing pitch. The [evaluator](benchmarking.md) already accepts those timing and accent labels.

## Sentence feedback on native speech

The pitch scorer measures sustained vowel glides across the mora boundary. A fall within the first low mora can realize the accent. A rising approach to a plateau followed by a fall one whole boundary later leaves two comparisons ungraded because the location is ambiguous. A continuing descent through successive lows and a final rise from an established low can both be compatible with the target. The graph centers each phrase separately on a shared semitone scale. The timeline retains absolute Hz.

These are **feedback alerts** on read speech. Neither corpus has listener judgments of each movement. JSUT has one voice and the Japanese FLEURS metadata here lacks reliable speaker IDs. The native examples informed development, including a check for lost vowel measurements. Treat the figures as diagnostics.

| Test audio | Pitch mismatches at b65bf72 | With contour scoring | Ungraded transitions before → after |
| --- | ---: | ---: | ---: |
| JSUT, 422 clips | 3,968/7,328 (54.1%) | 3,176/7,240 (43.9%) | 1,738 → 1,826 |
| Japanese FLEURS, 113 clips | 1,043/2,145 (48.6%) | 951/2,157 (44.1%) | 1,284 → 1,272 |

The denominators count graded within-phrase transitions. The scorer withheld 120 JSUT and 16 FLEURS comparisons for uncertain drop timing. Pitch coverage rose by 25 and 20 mora respectively. No previously measured mora lost pitch. Onsets of explicit or same-vowel length pairs scoring below 50 fell from 23/857 (2.7%) to 19/857 (2.2%) on JSUT and from 46/401 (11.5%) to 43/401 (10.7%) on FLEURS.

As a sensitivity check, invert H and L and evaluate just the non-level targets. Alerts fell from 2,269/2,727 (83.2%) to 2,270/2,743 (82.8%) on JSUT and from 626/699 (89.6%) to 624/708 (88.1%) on FLEURS. Some of the reduction in native alerts comes with reduced sensitivity. Reversed dictionary targets are only a proxy for learner errors.

### Measurement protocol

Use the JSUT test manifest from [JSUT preparation](jsut.md) and the 48-mora test split from [Japanese FLEURS preparation](japanese-asr.md). Use JSUT phrase labels and the Open JTalk plan from `pronunciation_transfer.example` for FLEURS. Two of 424 JSUT clips contain unsupported mora. One of 114 eligible FLEURS clips failed speech detection.

For each clip, run the robust ZIPA head once on the whole waveform with `speech_frames`, `acoustics` and `prompt_alignment` on the reference mora without offset views. Use `pronunciation_data.ORIGIN` for CTC intervals, `phrase_levels` for H/L and the default sequence F0 track. Keep the same original spans, logits and track for both runs. Recompute `aligned_pitches` on a fresh copy of the spans in each version. Compare the baseline `compare` results at the indices retained by `pitch_feedback`, excluding pauses, phrase boundaries and uncertain timings. The pronunciation check uses `support` and `pronunciation` on the same reference. This isolates scoring from recognition, contractions and target selection.
