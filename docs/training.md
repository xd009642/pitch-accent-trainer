# Corpus preparation and training options

A [Kokoro speech recognizer](kokoro.md) was trained and [benchmarked locally](native-benchmark.md) on CPU. Compare it with pretrained models before scaling up. Error diagnosis requires three distinct references. Use kana to check recognition, mora times to check alignment, and independent prosodic labels or reviewed audio to check pitch feedback. The supplied recording is useful as a repeatable smoke test with an intended transcript and a real recording artifact. It has no gold mora boundaries or accent labels.

| Source | Use | Limit |
| --- | --- | --- |
| [JSUT BASIC5000 audio](https://sites.google.com/site/shinnosuketakamichi/publication/jsut/) and [jsut-label](https://github.com/sarulab-speech/jsut-label) | Read speech with manual phonetic/prosodic labels and kana | One speaker. The distributable timestamps are Julius estimates. |
| [JVS speaker transfer](jvs.md) | Multi-speaker recognition, automatic timing checks and weak accent pretraining | Automatic labels cannot verify a speaker’s realized accent. |
| [Japanese FLEURS and Common Voice](japanese-asr.md) | Read speech with transcript-derived readings and optional speaker metadata | The Common Voice releases here are test-only. Only the FLEURS training split is a training candidate. |
| [Corpus of Spontaneous Japanese, Core](https://clrd.ninjal.ac.jp/csj/en/data-index.html) | Phrase boundaries, segment times and X-JToBI labels from spontaneous speech | Access and license terms apply. Map X-JToBI to the app's task with examples before training. |
| Consented native and learner practice recordings | Minimal pairs with particles, clipped onsets, devoicing and realistic repetitions | Acquire and annotate separately. Intended and realized pitch need separate labels. |

The [joint training run](joint-training.md) starts from random acoustic weights and trains on Kokoro, JSUT, JVS and Japanese FLEURS together. It includes a low-priority CPU recipe and comparisons against the earlier transfer checkpoints. The [speed augmentation experiment](speed-augmentation.md) tests three-way speed perturbation and separate pitch and tempo changes during further fine-tuning.

The [automated model search](autoresearch.md) compares wider and deeper networks, learning rates and dropout using development data from the four training corpora.

## Preparation

The [local benchmark](benchmarking.md) includes a JSUT importer and compares recognition, timing, and accent outcomes. It can also fit pitch prosody over reviewed mora boundaries to isolate the cost of alignment errors.

1. Pair audio and labels by corpus utterance ID. Record the corpus version, speaker, variety, annotation provenance and right to reuse. Keep the original media apart from any processed corpus.
2. Retain original timestamps as seconds. JSUT HTS labels use 100 ns units. Group phoneme intervals by phrase and mora position, checking for resets, silences, っ, ん and adjacent vowels. Preserve earlier/later phase markers for phrase-final tones and treat automatic alignments as weak timing labels.
3. Store a manifest row per utterance with `id`, `audio`, `speaker`, `variety`, `reading`, and ordered `mora` objects containing `kana`, `start`, `end`, and optional `voiced`. Keep phrase spans, lexical targets, and perceived accent or drop in separate fields. Store missing labels as null.
4. Split by speaker and repeated prompt. A single-speaker JSUT split is useful for checking label conversion and comparing model behavior on read speech. Use JVS and separately collected recordings to measure transfer across speakers. Keep the supplied personal recording local.
5. Measure kana and mora error rates, median and 90th-percentile boundary errors on manually reviewed timings, voicing/F0 error, and drop-location agreement conditioned on correct alignment. Report the fraction of takes where feedback abstains. Compare tone-pattern coverage and errors across speakers, registers, accent shapes and carrier phrases.

The first annotation batch should include short Tokyo minimal pairs such as 雨が/飴が, both flat and final-accent words with particles, and several readings containing っ, ん, or a prolonged vowel. Save one independently checked dev/test set with natural and learner renditions before tuning thresholds.

## Compute

Local CPU is sufficient for feature extraction, the current inference pipeline, acoustic baseline experiments and a small model for drop detection on reviewed F0 features. A frozen encoder with a trainable head is a reasonable next step if plain F0 feedback fails after alignment improves. CPU timing for training a full speech encoder is a separate experiment and currently unmeasured.

For end-to-end neural alignment or a prosody head, run a short profiling job on one cloud GPU before selecting a larger instance. [Hugging Face Jobs](https://huggingface.co/docs/hub/jobs-quickstart) supports bounded jobs with hardware flavors and timeouts. The published rates at review time were $0.40/hour for T4 small and $0.80/hour for one L4. A 30-minute L4 smoke test would be $0.40 in compute at that rate. Confirm licensing and the run budget before using hosted compute. No corpus was downloaded and no cloud job was started. [Hugging Face pricing](https://huggingface.co/docs/hub/en/jobs-pricing)
