# Pitch Accent Trainer

This repo uses some different models and approaches in order to derive an expected pitch-accent
curve for a sentence and then assess your audio against it. I've done some finetuning of models
to try and get better mora segmentation and pitch accent should be a combination of F0 estimation
of the audio plus a model to try and predict. [mecari](https://github.com/google/mecari) is used
for pitch accent curves when the readings it gives for the sentence is correct.

Part of my direction I'm going to be focusing on improving accuracy on short utterances and
investigating ways to coach better pitch accent when speaking Japanese. I'll also be looking
at Mean Opinion Scoring (MOS) testing of the models analysis of utterances to try and gauge it's
agreement with native speakers.

This is licensed under GPL-3 due to usage of [espeak NG](https://github.com/espeak-ng/espeak-ng).
