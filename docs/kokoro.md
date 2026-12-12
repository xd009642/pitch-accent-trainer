# Kokoro Speech experiments

Use the default prompted mode for practice with a new voice. The local model can guess kana or force an alignment when given a reading. Its recognition results on read Japanese transferred poorly to the supplied learner recording. A wrong reading can put plausible pitch values over the wrong mora.

## The local model

The trained file is `models/mora.npz` in this workspace. The project ignores `models/`, so a separate checkout needs its own checkpoint. Inference uses NumPy and FFmpeg. A kana reading bypasses MeCab. Training is optional.

```sh
python3 -m pitch_accent serve --mora-model models/mora.npz
python3 -m pitch_accent analyze japanese.wav --mora-model models/mora.npz --prompt 'すみません注文もいいですか？'
python3 -m pitch_accent analyze japanese.wav --mora-model models/mora.npz
```

On the practice page, choose **Clear prompt to recognize speech**, record, then check the guessed kana. **Edit the recognized reading** copies it into the override. Correct it and select **Analyze again**. With the model active, the override controls the alignment while the displayed guess remains independent of the prompt.

The classifier emits one label per mora, including single tokens for contracted sounds such as ちゅ. It uses ー for the second half of a long vowel. The acoustic network takes 48 normalized log-mel bands every 10 ms and produces scores every 20 ms. Five residual convolutional blocks follow the stride-two input convolution. The exported weights include the effects of batch normalization. A pruned CTC search keeps eight paths and combines acoustic scores with a smoothed three-mora language model. A separate Viterbi pass aligns the chosen mora. Neighboring emissions divide the gap between them, with a 90 ms expansion limit on each side so long silences stay unassigned.

When a reading is supplied, the app checks how much acoustic score the forced path loses relative to the frame winners. A loss above 3.5 per mora suppresses coaching. This catches omitted or extra words even when some requested sounds match. In open recognition, the app checks the mean of each decoded token's highest acoustic probability over its assigned frames. Below 0.70 it shows the guess and raw pitch with a correction prompt. Both thresholds are heuristics. Neither measures the probability that a transcript is correct.

## Prepare and train

The input directory contains `metadata.csv` with pipe-separated ID, text and phone transcription, plus `wavs/<id>.flac`. The importer uses the phone field, so it avoids silently substituting a text analyzer's reading. It preserves ん, っ, vowel length, and contracted sounds. Word boundaries and punctuation do not add mora. The metadata can be wrong and has no timing, speaker IDs or realized accent labels.

```sh
corpus="$HOME/data/audio/kokoro-speech-v1_3-xlarge-flac"
mkdir -p models/kokoro
for split in train dev test; do
  python3 -m pitch_accent.prepare_kokoro "$corpus" --split "$split" > "models/kokoro/$split.jsonl"
done
```

The importer shuffles each split with seed 42. The book split holds out *Caucasus no Hagetaka* for development and *Gongitsune* for testing. The other 12 books supply training data. From 44,788 rows, 43,617 train, 129 development and 174 test recordings were eligible. The importer excluded 834 readings over 48 mora, 32 with invalid っ placement and two malformed phone sequences. The test set had no exact reading overlap with any training transcript. Two development readings repeated. Book separation does not establish speaker separation.

To retrain, install the system libsndfile shared library and PyTorch. The project has a `train` extra for PyTorch. The example uses a different output name to preserve the measured checkpoint.

```sh
OMP_NUM_THREADS=1 python3 -m pitch_accent.train_kokoro \
  models/kokoro/train.jsonl models/kokoro/dev.jsonl models/kokoro/retrained.npz \
  --limit 12000 --epochs 12 --threads 5
```

The audio limit applies to the acoustic model. All 43,617 training transcripts supply the language model. Use the complete training manifest to reproduce that distribution. The acoustic training set contained 345,691 mora over 15.56 hours of mono 22.05 kHz audio. Training uses speed and mel-axis perturbations, batches of 32 sorted by duration, AdamW and a cosine learning-rate schedule. The best development checkpoint is selected by greedy mora error. The final decoder uses the language model in addition to that checkpoint. The CPU run took about 342 seconds for 12 epochs including validation, excluding feature preparation, language counts and export. The best greedy development error was 10.44% at epoch 12. The training run used precomputed local features. A separate 40-clip run checked the standalone trainer and export from the manifests.

The retained 3,547,921-byte checkpoint has SHA-256 `244bd56eca62f98c5f2cb258a41f4cac2ea817b3066b2719fe4417eb5dc5ec55`. The model and corpus stayed on this machine. Check the original corpus terms before distributing weights or data.

See [native speech results](native-benchmark.md) for reproduction commands and the limits of these measurements.

See [listening review](label-review.md) to review dictionary suggestions for the training books and [JSUT transfer](jsut.md) to add a second corpus to acoustic training.
