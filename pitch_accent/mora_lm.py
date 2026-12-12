"""Incremental LSTM language scores for the experimental mora recognizer."""

from functools import lru_cache

import numpy as np


class LanguageModel:
    """Evaluate the two trained LSTM layers on a batch of surviving prefixes."""

    def __init__(self, state):
        self.embedding = state["embedding.weight"]
        self.layers = []
        for i in range(2):
            weights = np.concatenate(
                [state[f"rnn.weight_{k}_l{i}"] for k in ("ih", "hh")], axis=1
            )
            bias = state[f"rnn.bias_ih_l{i}"] + state[f"rnn.bias_hh_l{i}"]
            self.layers.append((weights.T.copy(), bias))
        self.projection = state["head.weight"].T.copy()
        self.bias = state["head.bias"]
        self.zero = np.zeros((2, 2, self.projection.shape[0]), dtype=np.float32)

    def step(self, tokens, state):
        x = self.embedding[tokens]
        output = np.empty_like(state)
        for i, (weights, bias) in enumerate(self.layers):
            prev, cell = state[:, i, 0], state[:, i, 1]
            affine = np.concatenate([x, prev], axis=1) @ weights + bias
            ingate, forget, candidate, outgate = np.split(affine, 4, axis=1)
            c = cell / (1 + np.exp(-forget)) + np.tanh(candidate) / (
                1 + np.exp(-ingate)
            )
            x = np.tanh(c) / (1 + np.exp(-outgate))
            output[:, i, 0] = x
            output[:, i, 1] = c
        logits = x @ self.projection + self.bias
        logits -= logits.max(axis=1, keepdims=True)
        return logits - np.log(np.exp(logits).sum(axis=1, keepdims=True)), output


@lru_cache(maxsize=2)
def load_language(path):
    with np.load(path) as archive:
        return LanguageModel(archive)


class PrefixScores:
    """Share recurrent states across CTC paths within one utterance."""

    def __init__(self, model, trigram):
        self.model = model
        self.trigram = trigram
        self.states = {}
        self.scores = {}

    def extend(self, paths):
        unseen = list(dict.fromkeys(p for p, _ in paths if p not in self.states))
        if not unseen:
            return
        # Zero delimits sentences during LM training. Acoustic blanks never
        # advance the language state, even across a long pause.
        new = [p[-1] if p else 0 for p in unseen]
        prev = np.stack([self.states[p[:-1]] if p else self.model.zero for p in unseen])
        probs, context = self.model.step(new, prev)
        for prefix, lm, state in zip(unseen, probs, context, strict=True):
            prior = self.trigram[((0, 0) + prefix)[-2:]]
            self.scores[prefix] = 0.5 * lm + 0.25 * prior + 3.0
            self.states[prefix] = state
