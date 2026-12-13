# Record a learner sample

From the repository root, run

```sh
python3 -m pitch_accent collect
```

Leave the terminal open. If a browser doesn't open, visit [the local recording page](http://127.0.0.1:8766). Use a recent Chrome or Firefox on this computer and allow microphone access. The server listens on loopback. Use `--no-browser` to skip automatic launch or `--port 8767` if the default port is busy.

If the page cannot load prompts after an update, stop the old server with Ctrl+C, rerun the command and refresh the page. [The local takes endpoint](http://127.0.0.1:8766/api/takes) should show JSON containing `total` and `remaining`. The page uses this path for reads and saves because [EasyPrivacy](https://easylist.to/easylist/easyprivacy.txt) matches requests ending in `/api/collect`.

## During recording

- Use your usual microphone in a reasonably quiet room. Keep its position steady.
- Press **Record** and wait for **Speak now**. Say the Japanese prompt once at a comfortable pace, including any particle. Leave a short pause before pressing **Stop**.
- Listen to the first take to check the mic. Retake if you miss a word, cut off the ending or catch a loud interruption. Keep ordinary variations in pronunciation. No pitch judgment is needed.
- **Save & next** writes the recording to disk. During review, Space plays the clip, R retakes it and Enter saves it. Space also starts and stops recording when a button doesn't have keyboard focus.
- There are three rounds of ten repeated prompts in different orders, each ending with a different sentence. Ideally record round three later, using the same equipment. Stop after any save by closing the page and pressing Ctrl+C in the terminal. Run the same command from the same directory to resume.

## Data and evaluation

The browser requests mono audio with echo cancellation, automatic gain control and noise suppression disabled. Device settings may vary. Each accepted take is a 16-bit mono PCM WAV at the browser audio context's rate, with pauses preserved. The app saves only on confirmation. Recordings stay in `recordings/learner-v1/`, which is ignored by Git. There is no upload to an external service.

The WAV filenames identify the prompt and round. The server rebuilds the JSONL indexes from those files at startup and after each save. If you discover a bad take after saving, stop the server, move its WAV outside the folder and restart. The first missing prompt comes up again. Keep the directory private.

For a single speaker, an optional `recordings/learner-v1/speaker.json` containing `{"native_speaker": false}` or `{"native_speaker": true}` tags every drill when the server rebuilds the indexes. Use the practice page for sessions with different speakers so each take gets its own tag.

| File | Use |
| --- | --- |
| `manifest.jsonl` | All accepted takes, including timestamps and intended readings |
| `dev.jsonl` | Rounds one and two for investigation |
| `test.jsonl` | Round three, reserved for evaluating changes |

The repeat split checks fresh takes from the same speaker on familiar words. Only the sentences differ between rounds. The displayed kana use ordinary spelling, while the recognition reference uses pronunciation, e.g. ちゅーもんも for 注文も. Neither reading nor prompt establishes the speaker's realized pitch accent. The collector deliberately omits pitch targets, model-based rejection and observed accent labels.

To measure unprompted recognition on the development takes, run

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.evaluate recordings/learner-v1/dev.jsonl \
  --recognize --mora-model models/jvs/mora.npz
```

Omit `--recognize` to check prompted alignment warnings and pitch coverage. Without human timing labels, those numbers cannot establish boundary accuracy. See [the original learner sample](learner-sample.md) for the comparison case.
