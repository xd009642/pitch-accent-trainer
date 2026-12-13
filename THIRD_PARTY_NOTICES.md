# Pitch Accent Trainer licenses and notices

The original application source code is licensed under the [GNU General Public
License](LICENSE), version 3 or, at your option, any later version
(`GPL-3.0-or-later`). It is distributed without warranty. The following
components retain their own terms. See [model licenses and training
data](models/LICENSE.md) for the scope of permissions for each model.

## Included in this repository

| Component | Files and notices |
| --- | --- |
| [ZIPA small CR-CTC, 300k](https://huggingface.co/anyspeech/zipa-small-crctc-300k) by AnySpeech | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Keep the [source credits](models/context/ZIPA-ATTRIBUTION.txt) and [graph modification notice](models/context/encoder-notes.txt) with the encoder. |
| [ReazonSpeech K2 v2](https://huggingface.co/reazon-research/reazonspeech-k2-v2) by Reazon Human Interaction Lab | The three int8 ONNX graphs and vocabulary in `models/reazon-k2/` are covered by the [Apache License 2.0](models/mecari/LICENSE-APACHE-2.0). |
| [Mecari](https://github.com/google/mecari) by Google | The pitch model and JavaScript/WebAssembly wrapper in `models/mecari/` are distributed with their [source notice](models/mecari/ATTRIBUTION.txt), [Apache License 2.0](models/mecari/LICENSE-APACHE-2.0) and [Unicode License v3 for ICU](models/mecari/LICENSE-ICU). |
| [Inter Display](https://github.com/rsms/inter) | Copyright (c) 2016 The Inter Project Authors. The SIL Open Font License 1.1 and copyright notice for `pitch_accent/static/inter-display.woff2` are included in [type.css](pitch_accent/static/type.css). |

The Apache license text in `models/mecari/` serves both Apache-licensed
model distributions. If distributing ReazonSpeech separately, include a
copy of that text with it.

## Installed separately

The [Python package configuration](pyproject.toml) lists the runtime and
optional dependencies. The following notices identify the principal software
used by the application, training scripts and corpus tools. If bundling a
runtime, check the licenses and notices shipped with the exact builds,
including their libraries, dictionaries and voice data.

| Software | License information |
| --- | --- |
| [eSpeak NG](https://github.com/espeak-ng/espeak-ng) | [GPL-3.0-or-later](https://github.com/espeak-ng/espeak-ng/blob/master/src/include/espeak-ng/speak_lib.h). The template aligner loads the shared library and calls the command-line tool. |
| [Mutagen](https://mutagen.readthedocs.io/en/latest/) | GPL-2.0-or-later. Used for MP3 metadata during corpus preparation. |
| [FFmpeg](https://ffmpeg.org/legal.html) | LGPL-2.1-or-later for the base distribution. Build options can change the applicable terms. |
| [MeCab](https://taku910.github.io/mecab/) | GPL, LGPL or BSD at the user's choice. The IPADIC dictionary has separate terms. |
| [UniDic Lite](https://pypi.org/project/unidic-lite/) | MIT or WTFPL for the package code. UniDic 2.1.2 is distributed under BSD terms by the UniDic Consortium. |
| [pyopenjtalk-plus](https://pypi.org/project/pyopenjtalk-plus/) | MIT for the Python wrapper and modified BSD for Open JTalk. See the package for dictionary and voice notices. |
| [NumPy](https://github.com/numpy/numpy/blob/main/LICENSE.txt) and [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE) | BSD-style project licenses with additional notices for included components. |
| [ONNX Runtime](https://github.com/microsoft/onnxruntime/blob/main/LICENSE) and [PyYAML](https://pypi.org/project/PyYAML/) | MIT. |
| [ONNX](https://github.com/onnx/onnx/blob/main/LICENSE) and [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx/blob/master/LICENSE) | Apache-2.0. |
| [Node.js](https://github.com/nodejs/node/blob/main/LICENSE) | MIT with separate notices for bundled components. |

## Audio and data

The application license grants no separate rights to the sample recording
`japanese.wav`, personal practice recordings, Anki decks or third-party
corpora. The [example timings](docs/kokoro-timings.jsonl) are annotations
for [Kokoro Speech](https://mozilladatacollective.com/datasets/cmmknsho4014wmf087kvq5rc6).
See the [data sources](models/LICENSE.md#data-sources) before reusing corpus
material.
