# Japanese pitch practice

## Run from a fresh clone

Install Git LFS, Python 3.11 or newer, Node.js 22 for Mecari, FFmpeg and MeCab with UTF-8 IPADIC. Python 3.13 was tested on Linux. The template aligner also requires eSpeak NG and its Japanese voice data. Run the following in a shell with those programs on the path.

```sh
git lfs install
git clone https://github.com/xd009642/pitch-accent-trainer.git
cd pitch-accent-trainer
git lfs pull
python3 -m venv .venv
. .venv/bin/activate
python -m pip install '.[practice]'
python -m pitch_accent serve
```

Run the server from the repository root so it can find `models/context/`, `models/reazon-k2/` and `models/mecari/`. Recognition and pitch analysis run locally on the CPU. The server loads Mecari once through Node.js. No npm install is needed. If Node.js or the Mecari files are missing, the practice environment uses Open JTalk for sentence guides. Run `git lfs pull` after updating an older checkout and restart the server. The optional `japanese.wav` sample, JLAB practice pool and previous microphone takes are local files. You can practice using the built-in drills, type a sentence or leave the prompt blank for recognition.

Open [the practice page](http://127.0.0.1:8765). Select a drill or enter any Japanese word or short phrase, select **Record**, wait for **Speak now**, then speak and select **Stop recording**. The page dims for a three-second countdown while the microphone settles. The prompt stays visible below the countdown. Only the last quarter-second before the cue is kept to protect the first sound. Select **Cancel** or press Escape during the countdown to discard the attempt. **Upload audio** accepts an existing clip. If `japanese.wav` is present, **Try sample recording** loads it with its prompt. The page uses loopback HTTP for microphone access. A recording can be up to 15 seconds or 8 MiB.

- The page [saves microphone takes locally](listening.md) by default. Clear **Save microphone takes on this device** before recording to opt out, or start the server with `--no-archive`. Uploads and samples are excluded.
- Tick **Native Japanese speaker** before recording a native speaker. Clear it when speakers change. Reloading the page resets it.
- When **Random** is available, choose a **Reading time** and press **Start autoplay**. Read the new sentence silently, wait for the three-second countdown, then speak. Press **Stop recording** after each sentence. A successful analysis starts the next reading pause. **End autoplay** finishes the current recording or cancels a pending one. Cancelling the countdown, leaving the tab, hitting the recording limit or an analysis error ends the loop.
- **Hear pitch tones** plays the selected target before you record. See [listening to a target](practice-guide.md).
- **Customize the reading and target** accepts the actual kana pronunciation and an optional pattern such as `HLL`. Use the kana override when the intended reading differs from MeCab's choice.
- **Final mora is a particle** draws the last point as an open circle. Include the particle in the prompt and the recording. 雨が and 飴が use the same kana and show contrasting pitch patterns.
- The mora plot gives equal horizontal space to each mora. It shows the estimated high/low pattern for sufficiently clear word recordings and relative measured pitch otherwise. The time plot shows the measured F0 in hertz, using the original recording's timestamps. A dash marks a mora without usable pitch.
- Select a mora below the time plot to hear its estimated audio span. Select **Analyze again** after editing a reading or target to reuse the current take.

Use [terminal recording](terminal-recording.md) to capture and analyze directly from an ALSA input on Linux. For JSON output from an existing clip:

```sh
python3 -m pitch_accent analyze your-recording.wav --prompt 'すみません注文もいいですか？'
```

If NumPy is missing, install the project in a virtual environment with `python -m pip install -e .`. See [model setup](models.md) for ZIPA phone-to-kana recognition and Japanese kana CTC. Both models support a blank prompt or a supplied reading.

## Optional pitch recovery

The sequence tracker runs by default using NumPy. To try Praat alongside
it, install the optional dependency in the environment that runs the app.

```sh
python -m pip install '.[practice,praat]'
python -m pitch_accent serve
```

Open **Customize the reading and target** and tick **Recover missing pitch
with Praat**. Use **Analyze again** to compare the same take. This choice
applies to subsequent takes in the tab, including autoplay. Restarting the
page restores the server default. Start with
`python -m pitch_accent serve --praat` to turn the checkbox on by default. The same flag works with
`analyze` and `record`. The checkbox is hidden when the dependency is absent.

Praat can supply a missing reading close to a voiced frame. It can also
report voicing in a naturally devoiced sound. See the [comparison on
recorded speech](f0-tracking.md). The result and saved analysis identify
the selected tracker in `pitch_tracker` as `sequence` or `sequence+praat`.

## Try the local recognizer

The server automatically selects the [combined recognizer](context-experiments.md) when the two ZIPA heads and ReazonSpeech K2 v2 are available. When ZIPA hears more than six mora, the recognizer [checks a wider set of readings against the audio](candidate-generation.md#choosing-a-rule-for-practice). An explicit model takes precedence. For `analyze` and `record`, select the combined model explicitly.

```sh
python -m pitch_accent analyze your-recording.wav --reazon-dir models/reazon-k2
```

Leave the prompt empty for automatic transcription. Check the transcript before interpreting your results. Enter the intended sentence and select **Analyze again** to correct a recognition error. With a prompt or reading, the app aligns the expected kana and puts the independent transcript under **Speech recognition guess**. For a kana-only correction, supply the target pattern or Japanese text if you want a particular accent. [Uncertain timings](acoustics.md#prompted-zipa-alignment) are excluded from coaching. The optional `practice` dependencies include ONNX Runtime, UniDic and Open JTalk. Git LFS supplies the model weights.

With the [dictionary frontend](dictionary.md), each accent phrase gets its own estimated H/L pattern. Select a mora to replay it and inspect its [pronunciation evidence](acoustics.md). Speaking rate excludes longer pauses. Overall rate includes them. The comparison range comes from native read speech and is shown for ten or more timed mora.

The [Kokoro model](kokoro.md) trained on this CPU can guess kana from audio. The [native speech benchmark](native-benchmark.md) found substantial differences between book narration and the supplied learner recording. Start with a known prompt for practice.

```sh
python3 -m pitch_accent serve --mora-model models/mora.npz
```

Select **Clear prompt to recognize speech** for an unprompted take. Check the guess, select **Edit the recognized reading**, correct it, then select **Analyze again**. [Practice controls and replay](practice-updates.md) explains how the page handles pauses and uncertain readings.

## Try the JSUT accent model

The optional [phrase classifier](accent-experiment.md) accepts short words and words with a particle. With PyTorch installed and the local checkpoints present, run

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent serve \
  --mora-model models/mora.npz --accent-model models/jsut/accent.pt
```

The same `--accent-model` option works for `analyze` and `record`. Select a drill with が, record the word and particle together and check the kana. The estimated pattern is based on the recorded pitch. The target still comes from the drill, an override or UniDic. The classifier withholds estimates below its screening threshold, when fewer than two mora have a pitch measurement, when a mora is shorter than 35 ms or when the particle lacks a measurement. A movement between two measured pitches may still be visible when the classifier abstains.

## Try the multi-speaker checkpoints

For [JVS speaker transfer](jvs.md), use the two experimental weights together or choose the mora recognizer independently. Both commands keep the original checkpoint files intact.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent serve \
  --mora-model models/jvs/mora.npz --accent-model models/jvs/accent.pt
OMP_NUM_THREADS=1 python3 -m pitch_accent analyze japanese.wav \
  --prompt 'すみません注文もいいですか？' --mora-model models/jsut/mixed.npz
```

The first command starts the practice page. The second analyzes the supplied learner take using a known prompt and the earlier Kokoro + JSUT model. The JVS recognizer flagged a mismatch on that take.

## Other notes

- [Record a learner sample](collection.md)
- [Personal checkpoint and learner results](learner-benchmark.md)
- [New personal model and FLEURS comparison](fleurs-transfer.md)
- [Speaker range and recognition](speaker-comparison.md)
- [Automatic dictionary targets from UniDic](dictionary.md)
- [Acoustic pipeline and interpretation](acoustics.md)
- [Verification and the supplied sample](validation.md)
- [Corpus preparation and training](training.md)
