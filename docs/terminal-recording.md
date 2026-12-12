# Record from the terminal

On Linux, the `record` command captures from the default ALSA input using `arecord` from `alsa-utils`. It runs the same mora and pitch analysis as the browser page. Recording starts when the terminal displays **Speak now**. [ALSA PCM interface](https://www.alsa-project.org/alsa-doc/alsa-lib/pcm.html)

```sh
python3 -m pitch_accent record --prompt 雨が --target HLL --particle --seconds 3
```

For a different input, run `arecord -L` and pass the desired PCM name with `--device`. A take can last 1 to 15 seconds. Use `--save-wav take.wav` to preserve a take for replay or upload to the practice page. The save path must be new. Use `--json` for the same output format as `analyze`. The terminal command also accepts the same kana recognizer, ZIPA, and UniDic settings.

## Capture check

The real `arecord` process ran against a local ALSA file-backed capture device using the supplied sentence converted to 16 kHz PCM. The saved six-second WAV reproduced its input PCM byte for byte. Analysis returned the intended reading and 15 estimated mora. The fixture includes trailing silence to verify capture duration. The microphone hardware path remains unverified in this environment, where ALSA exposes no sound card. [ALSA file capture plugin](https://www.alsa-project.org/alsa-doc/alsa-lib/pcm_plugins.html)
