# Pretrained models

The [locally trained Kokoro recognizer](kokoro.md) is available in this workspace without downloading pretrained weights. Its [evaluation](native-benchmark.md) covers both prompted and open mode.

## Japanese kana CTC

The optional pipeline takes frame logits from the `soulman-inc/daimao-w2v-ja-onnx` export, which directly recognizes Japanese kana. It greedily decodes kana when the prompt is blank and applies CTC Viterbi alignment to the given reading when there is a prompt. Repeated kana must cross a blank state. Adjacent emission times are converted to approximate intervals, then merged according to the mora parser. Long gaps stay unassigned. The recognizer output is shown alongside the chosen reading when the two differ. [Model card and tensor contract](https://huggingface.co/soulman-inc/daimao-w2v-ja-onnx)

With network access, use the official Hugging Face CLI to download the public model. The files are then read locally and inference runs through ONNX Runtime on the CPU.

```sh
python3 -m pip install -e '.[ctc]' huggingface_hub
hf download soulman-inc/daimao-w2v-ja-onnx w2v_ja.onnx vocab.json --local-dir models/kana
python3 -m pitch_accent analyze japanese.wav --model-dir models/kana
python3 -m pitch_accent serve --model-dir models/kana
```

The first analysis after launch loads the model. Run once with an empty prompt to evaluate recognition, then with the known sample text to evaluate alignment independently. The publisher reuses the source vocabulary, where `[PAD]` is the blank at ID 85 and お is ID 0. The waveform input and logits output follow the model card. [Export contract](https://huggingface.co/soulman-inc/daimao-w2v-ja-onnx), [Source vocabulary](https://huggingface.co/vumichien/wav2vec2-large-xlsr-japanese-hiragana/blob/main/vocab.json), [Source model configuration](https://huggingface.co/vumichien/wav2vec2-large-xlsr-japanese-hiragana/blob/main/config.json)

CTC emits short token spikes, so mora intervals remain estimates. A recognized long-vowel spelling such as きょう can supply timings for the prompt きょー. For other disagreements, the app checks whether each forced kana has support in the logits at its assigned frames. It withholds pitch coaching when a forced kana is strongly outscored throughout its span. This check uses an initial relative logit margin and requires calibration on the real model.

The CPU loader ran in ONNX Runtime 1.29 with a small control graph using the same tensor interface and published blank ID. Feeding the supplied WAV through the app with controlled logits verified the compatibility path, equivalent long vowels, and coaching suppression when the prompt disagreed with those logits. The pretrained checkpoint itself remains unavailable in the sandbox. [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)

Other candidates include [Parseh's quantized Japanese alignment network](https://huggingface.co/parseh/aligner-ja), which aligns known Japanese text, and [sakasegawa's kana/phoneme dual CTC model](https://huggingface.co/sakasegawa/japanese-wav2vec2-large-hiragana-ctc), which offers both outputs with a custom checkpoint layout.

## ZIPA

ZIPA is a multilingual phone recognizer with a roughly 67 MB Sherpa ONNX int8 package. It is a candidate for a lighter CPU deployment and for feedback about what sound was produced. Evaluation should compare its Japanese phone substitutions and timestamps against the kana path, especially for palatalized consonants, devoiced /i/ and /u/, moraic nasal allophones, geminate closures, and long vowels. [ZIPA paper](https://aclanthology.org/2025.acl-long.961/), [Sherpa ZIPA package and CLI](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/icefall/zipa.html)

Install the ZIPA extra and unpack the Sherpa ZIPA [int8 release](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-zipa-small-crctc-multi-lang-int8-2026-02-12.tar.bz2) under `models/zipa`. The directory passed to the app contains `model.int8.onnx` and `tokens.txt`. Use Sherpa ONNX 2.0.4 or newer so the decoder honors this model's 20 ms output stride. [Sherpa ZIPA runtime notes](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/offline-ctc/icefall/zipa.html)

```sh
python3 -m pip install -e '.[zipa]'
python3 -m pitch_accent analyze japanese.wav --prompt 'すみません注文もいいですか？' --zipa-dir models/zipa
python3 -m pitch_accent analyze japanese.wav --zipa-dir models/zipa
python3 -m pitch_accent serve --zipa-dir models/zipa
```

This path uses the intended kana to generate expected Japanese phone sequences with eSpeak NG and aligns ZIPA's decoded IPA and timestamps through monotone sequence matching. It accounts for decomposed affricates, palatalized stops, moraic nasal allophones, separately emitted geminate closures, and sustained vowels. Unmatched mora keep their labels and have empty time intervals. Takes with little phone overlap stop before pitch feedback. The analysis keeps the original phone tokens and reports their timestamps in the original recording. F0 measurement still uses the recording directly.

With the prompt and reading blank, ZIPA can propose kana directly. The decoder looks for a complete sequence of supported Japanese mora in the normalized IPA. It uses eSpeak's kana pronunciations for common syllables and a small set of loanword forms, with contextual handling for moraic nasals, consonant closures, and vowel length. It retains the phone timestamps for each decoded mora and says to supply the reading when parts of the trace cannot be mapped. [Japanese special mora](https://academic.oup.com/book/7220/chapter-abstract/151877169)

The open result is a phonetic reading. A long vowel can appear as ー, and homophones share a reading. The decoder assumes Japanese speech and has limited coverage of dialect variants, omitted vowels and phone substitutions. Use the intended prompt when practicing lexical targets, or compare the open reading against the Japanese kana CTC model. The IPA-to-kana step was verified on controlled phone sequences, including affricates and both consonant and vowel length marks. ZIPA inference on `japanese.wav` still needs the downloaded checkpoint.


## Check a local checkpoint

Run the verifier on a WAV with a known reading after placing the model files on disk.

```sh
python3 -m pitch_accent.verify_model japanese.wav --prompt 'すみません注文もいいですか？' --zipa-dir models/zipa
python3 -m pitch_accent.verify_model japanese.wav --prompt 'すみません注文もいいですか？' --model-dir models/kana
```

The JSON report separates known-reading alignment and open recognition. It includes mora with timing and measured pitch, any alignment warnings, and the raw kana edit count for the open result. For example, ちゅー and ちゅう contribute a spelling edit even if both point to the same pronunciation. The command exits with status 1 if either path cannot produce usable alignment and pitch. A passing status confirms the local inference path ran on this recording. Use the [benchmark](benchmarking.md) for recognition and alignment accuracy across labeled recordings.

The verifier ran on the supplied WAV with a controlled ONNX graph. It reported both modes on valid logits, reported open recognition separately when a short prompted reading was contradicted, and returned specific errors for graphs with incompatible input and output tensors.
