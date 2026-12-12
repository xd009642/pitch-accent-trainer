# Japanese ASR downloads

The local collection adds [Japanese FLEURS](https://huggingface.co/datasets/google/fleurs/tree/main/data/ja_jp) and the [Common Voice 25 Japanese test set](https://huggingface.co/datasets/FluidInference/cv-corpus-25.0-ja). Both pair real speech with written transcripts. Neither provides verified mora timing or realized lexical accent. Keep a distinction between the publisher's split and the shorter subset usable by the practice app.

The [FLEURS training experiment](fleurs-transfer.md) describes the longer training import, the pitch comparison and the new personal checkpoint.

## Download and verify

The following commands select the revisions used for this run. From a terminal with Hub access, rerun a download against its existing directory to resume. Keep the quotes around the FLEURS filter. The complete multilingual repository is much larger.

```sh
cd ~/data/audio
hf download google/fleurs --repo-type dataset \
  --revision 70bb2e84b976b7e960aa89f1c648e09c59f894dd \
  --include 'data/ja_jp/*' --local-dir fleurs-ja
hf download FluidInference/cv-corpus-25.0-ja --repo-type dataset \
  --revision 365b7654cd582e20e8000921ef7b0e32caa1906a \
  --local-dir cv25-ja
```

For offline verification, the local Hugging Face CLI stores a tree under each download's `.cache/huggingface/trees/`. For each selected path, compare its size and its SHA-256 with the corresponding LFS entry. Regular Git blobs use SHA-1 over the Git blob header and file contents. The upstream Python loader in the Common Voice download is unnecessary. The importer reads the JSONL records directly.

## Prepare evaluation manifests

Run from the project root with MeCab and UTF-8 IPADIC installed. The `corpus` extra includes Mutagen for MP3 durations. Each output directory must be new. The downloads remain unchanged.

```sh
python3 -m pitch_accent.prepare_asr fleurs ~/data/audio/fleurs-ja models/asr/fleurs
python3 -m pitch_accent.prepare_asr cv25 ~/data/audio/cv25-ja models/asr/cv25
OMP_NUM_THREADS=1 python3 -m pitch_accent.evaluate models/asr/fleurs/test.jsonl \
  --mora-model models/jvs/mora.npz --recognize --limit 10
```

The importer preserves the written text. It derives a candidate reading from IPADIC, mapping standalone を to the model's お token. The reading is an estimate, especially for names and numbers. It excludes unresolved readings, vocabulary mismatches, clips over 15 seconds and readings over 48 mora. It doesn't truncate speech to fit the reference. The shorter subset is suitable for the existing JSONL evaluator. The current Kokoro training loader assumes specific corpus sample rates and split rules, so don't pass the new files as Kokoro training data.

### FLEURS

The Japanese directory contains three WAV archives and three TSVs, 1,962,580,372 bytes. We verified all six hashes. Every WAV matched one transcription by filename and the annotated sample count. Every signal was finite and nonzero. The files are mono 16 kHz float WAV. The same sentence ID can occur in multiple recordings. It cannot identify a speaker. The [FLEURS dataset card](https://huggingface.co/datasets/google/fleurs) describes separate training and evaluation speakers.

| Split | Recordings | Hours | Female / male tags | Retained for app | Retained hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Train | 2,292 | 7.42 | 1,925 / 367 | 459 | 1.02 |
| Development | 266 | 0.94 | 30 / 236 | 61 | 0.16 |
| Test | 650 | 2.36 | 79 / 571 | 114 | 0.30 |

The retained WAVs are beside their manifests under `models/asr/fleurs/`. The training recordings skew toward female tags, while development and test skew toward male tags. Comparing the medians of voiced F0 per retained recording, training is about 198 Hz and test about 124 Hz. These are clip statistics. They cannot establish speaker balance.

The JVS recognizer made 2,141 edits over 4,377 reference mora on the 113 retained test clips that passed speech detection. One additional test clip failed that check. The diagnostic in `models/asr/fleurs-profile.jsonl` uses direct, unprompted decoding with no 48-mora cap on predictions. It measures agreement with estimated readings. The data are new to this recognizer and span different recording conditions.

### Common Voice

Use `~/data/audio/cv25-ja/` for the four Japanese test partitions. All four belong to the same test split. The importer keeps a pseudonymous contributor key and the supplied age band and gender fields. Missing information stays missing. The generated JSONL refers to the original MP3s by absolute path. Moving the source directory requires regenerating the manifest.

The older [Japanese Common Voice 8 test set](https://huggingface.co/datasets/japanese-asr/ja_asr.common_voice_8_0) was already present in `~/data/audio/ja_asr.common_voice_8_0/`. Its Parquet file has 4,483 audio/transcript pairs with no contributor or demographic columns. It shares **1,216 identical MP3s** with the newer release. Compare SHA-256 of the actual Parquet audio bytes against the new file hashes before pooling the sets. The clip IDs also match for those duplicates. Local evidence is in `models/asr/cv8-audit.jsonl` and `models/asr/cv25-audit.jsonl`.

All 9,028 downloaded files passed hash checks. The 9,019 distinct MP3s total 11.80 hours, including 7,803 recordings (9.98 hours) absent from the older test set by byte comparison. The importer retained 7,650 clips (8.78 hours) before deduplication. It excluded 13 by duration, 1,088 by mora count, 194 for unresolved readings and 74 for vocabulary. The app's speech detector is a separate check. It rejected 113 of the duration-eligible recordings.

The 2,302 contributor IDs include 1,033 with a reported age band and 671 with a nonempty gender response, including opt-outs. Two IDs have inconsistent gender responses. With at least one measurable clip and a consistent tag, the median of contributor F0 medians is 123.4 Hz for 328 male/masculine IDs and 217.0 Hz for 321 female/feminine IDs. The [learner median](speaker-comparison.md) of 111 Hz falls within the middle 80% of the former group (100.8–191.9 Hz). Age and gender come only from contributor responses.

### Comparison near 111 Hz

The local file `models/asr/cv25/nearby-test.jsonl` is a subset of `test.jsonl`. To reconstruct the selection, join the clip audit to the original test partitions by filename stem. Group the median voiced F0 of each clip by contributor, including clips without a usable text reading. Of 1,522 IDs with at least three measurements, 387 had a median between 101 and 121 Hz inclusive. From the imported clips for those IDs, discard Common Voice 8 matches and speech detection failures, and require the clip median to be in the same interval. Take the clip nearest 111 Hz per contributor, breaking ties by clip ID.

This leaves 310 clips from distinct contributors. The median F0 is 110.9 Hz. The median rate is 8.01 mora/s versus 4.35 for the learner. Age is missing on 149 clips and gender on 255. This sample matches pitch only. Prompt length, rate, recording conditions and errors in the automatic readings all affect the comparison.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -m pitch_accent.evaluate \
  models/asr/cv25/nearby-test.jsonl --mora-model models/jvs/mora.npz \
  --recognize > models/asr/cv25-nearby-results.json
```

The JVS recognizer scored 309 clips with 3,243 edits over 5,860 reference mora (55.3%). One prediction exceeded the 48-mora app limit. This measures unprompted recognition against estimated readings. Neither the error rate nor the 216 alignment warnings measure pitch accent accuracy.

## Further sources

[ReazonSpeech](https://huggingface.co/datasets/reazon-research/reazonspeech) provides broadcast speech and a small subset, with account terms to review before accessing the files. [Griffith University's Japanese prosody collection](https://researchdata.edu.au/audio-recordings-polite-japanese-dataset/1465116) lists 18 native speakers and 11 learners with annotations for selected recordings. This could support a learner comparison. Neither source was downloaded here.
