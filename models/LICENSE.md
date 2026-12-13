# Model licenses and training data

The [application license](../LICENSE) covers the application code. Model
files have separate terms, including when Git LFS supplies them during a
clone. Paths below are relative to `models/`.

## Upstream models

### ZIPA small CR-CTC, 300k

`context/encoder.onnx` is an adaptation of the [AnySpeech ZIPA
model](https://huggingface.co/anyspeech/zipa-small-crctc-300k) at revision
`2f458a4dd4102d49d2c7e54d9ccf69c660866256` from the
[ZIPA project](https://github.com/lingjzhu/zipa), under
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).

The upstream export is downloaded separately for conversion. The modified
graph is tracked in Git LFS. It exposes `/Transpose_1_output_0` as a
floating-point output for Japanese mora recognition. The pretrained weights
are unchanged. Preserve the [source attribution and paper reference](context/ZIPA-ATTRIBUTION.txt),
[change notice](context/encoder-notes.txt) and license link when sharing it.
The upstream authors do not endorse this application.

### ReazonSpeech K2 v2

Reazon Human Interaction Lab publishes the [source checkpoint and
vocabulary](https://huggingface.co/reazon-research/reazonspeech-k2-v2/tree/291488c8151be24d7da4bf7af26e533fad96e407)
under the [Apache License 2.0](mecari/LICENSE-APACHE-2.0).
This covers the encoder, decoder and joiner int8 ONNX files and `tokens.txt`
in `reazon-k2/`, listed in the [checksum manifest](reazon-k2/checksums.sha256).
Include a copy of the Apache license when redistributing them.

### Mecari

Google's [Mecari](https://github.com/google/mecari) pronunciation and pitch
model, JavaScript wrapper and WebAssembly binary in `mecari/` are unmodified
copies from the upstream demo. Retain the [release and source notice](mecari/ATTRIBUTION.txt),
[Apache License 2.0](mecari/LICENSE-APACHE-2.0) and
[Unicode License v3 for ICU](mecari/LICENSE-ICU).

## Locally trained models

**No separate license to redistribute or commercially exploit the locally
trained artifacts is granted here.** The project has not established those
permissions for checkpoints trained on JSUT or JVS audio. The published
corpus terms address the recordings and do not explicitly resolve the
status of recognition weights. Seek clarification before distributing these
checkpoints or using them commercially. This notice does not limit rights
available independently under applicable law or upstream licenses.

The following inventory groups the local files by training history.
The default recognizer combines the ZIPA encoder with locally trained heads,
projections, a language model and a spelling table. Permission to distribute
the encoder alone does not establish permission for that complete bundle.

| Files or directories | Provenance |
| --- | --- |
| `context/first/`, `context/full/`, `context/mixed/`, `context/fusion/`, `context/robust/`, `context/spelling.json.gz` | [ZIPA experiments](../docs/context-experiments.md) using different subsets of Kokoro Speech, JSUT, JVS and Japanese FLEURS. The [runtime manifest](context/checksums.sha256) identifies the deployed files. |
| `mora.npz`, `jsut/`, `jvs/` | [Kokoro baseline](../docs/kokoro.md), [JSUT transfer and controls](../docs/jsut.md), [JVS transfer](../docs/jvs.md) and [accent classifiers](../docs/accent-experiment.md). |
| `joint/`, `speed/seed42/`, `research/run01/` | [Joint training](../docs/joint-training.md) on all four corpora, [speed augmentation](../docs/speed-augmentation.md) and [architecture experiments](../docs/autoresearch.md). |
| `asr/transfer/`, `learner/` | [FLEURS transfer](../docs/fleurs-transfer.md) and [learner adaptation](../docs/learner-benchmark.md). The personal checkpoints also use learner recordings. |
| `asr/short-specialist/` | [Short-word experiments](../docs/short-specialist.md) starting from the robust head and using JVS and JSUT excerpts. |
| `pronunciation/` | [Pronunciation models and calibration](../docs/pronunciation-experiments.md) using JVS training examples and cross-corpus evaluation. |

## Data sources

- [JSUT](https://sites.google.com/site/shinnosuketakamichi/publication/jsut)
  and [JVS](https://sites.google.com/site/shinnosuketakamichi/research-topics/jvs_corpus)
  permit academic research, non-commercial research and personal use of
  their audio. Both restrict redistribution of recordings, allow limited
  examples and provide contacts for commercial use. See each publisher's
  terms for the scope of those exceptions.
- JSUT text licenses vary by source. The [jsut-label license](https://github.com/sarulab-speech/jsut-label/blob/master/LICENCE.txt)
  identifies the sources and terms for BASIC5000 pronunciation data. JVS
  uses JSUT text and licenses its tags under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- Google's [FLEURS](https://huggingface.co/datasets/google/fleurs) is
  licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
  The project filtered Japanese recordings and estimated kana readings
  from transcripts for [training and evaluation](../docs/japanese-asr.md).
- [Kokoro Speech](https://mozilladatacollective.com/datasets/cmmknsho4014wmf087kvq5rc6)
  combines LibriVox recordings and Aozora Bunko texts. Its publisher
  describes the dataset as public domain in the United States.
- Japanese [Common Voice](../docs/japanese-asr.md) and the
  [single-word subset](../docs/short-words.md) supplied evaluation audio.
  The [JLAB dialogue excerpts](../docs/jlab.md) were screened separately.
  The project did not fit these checkpoints on those recordings.
