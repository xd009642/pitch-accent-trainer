# What japanese.wav can tell us

The supplied prompt is すみません、注文もいいですか？ All times refer to the original 5.294 s, 44.1 kHz mono PCM recording. The [pitch plot](sample-contour.svg) shows the whole take. Use the time axis for close inspection because the [JVS recognizer](jvs.md#recognition-results) flagged the forced mora alignment.

## Recording quality

All 1,190 samples at the 16-bit limits fall between 0.046 and 0.177 s. Speech starts around 1.02 s and peaks at −10.3 dBFS. The two speech windows (1.02–2.16 s and 2.57–4.08 s) measure about −22 and −23 dBFS RMS. Quiet windows (2.27–2.50 s and 4.25–5.25 s) measure roughly −44 dBFS RMS. That gives useful separation for pitch tracking. The quiet intervals only approximate the background during speech.

Removing the first 0.50 s in memory left the mora edit count unchanged for each of the four local recognizers. The Kokoro + JVS model still needed 13 edits against the 15-mora prompt. The startup artifact is worth trimming for playback, but it doesn't explain the recognition failure.

## Practice cue

There is a clear pause of about 0.4 s after すみません. The most striking pitch movement occurs around 注文も. At 2.84 s and 3.14 s, 50 ms waveform windows give fundamental frequencies of about 185 and 91 Hz by autocorrelation. Spectral peaks near 186/368/561 Hz and 92/183/276 Hz support the fall. Its exact position relative to the mora boundaries is uncertain.

UniDic 2.1.2 lists 注文 as accent 0. For a neutral Tokyo-style [heiban drill](https://jakusento.com/primer), try ちゅ・う・も・ん・も, low–high–high–high–high. Keep the second beat of the long vowel and give ん its own beat. Allow a gentle decline. Compare the direction of movement with JSUT BASIC5000_2301 at 0.25–0.92 s, where the speaker says ご注文を. The measurable pitches on ちゅ, も and を are approximately 244, 267 and 255 Hz. The prefix, particle and sentence context differ, so this is only an illustration.

The connected question can carry emphasis and phrase intonation. The acoustic evidence alone cannot establish a lexical accent error or how well a listener understands the take.

## Evaluation use

Keep the original as a known difficult example for testing speech onset, pause handling and whether the app withholds unreliable feedback. For personalization, collect several takes per prompt and reserve a fresh recording session for evaluation before tuning. Known prompts support recognition checks without requiring the learner to label their own accent.
