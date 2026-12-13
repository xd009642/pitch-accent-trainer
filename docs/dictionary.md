# Dictionary targets

UniDic can supply both the reading and the Tokyo-style H/L practice target. Use UniDic 2.1.2, packaged as `unidic-lite`. Point MeCab at that package's dictionary directory. [UniDic Python package and fields](https://github.com/polm/unidic-py), [unidic-lite](https://pypi.org/project/unidic-lite/)

```sh
python3 -m pip install unidic-lite
pitch_dic="$(python3 -c 'import unidic_lite; print(unidic_lite.DICDIR)')"
python3 -m pitch_accent serve --dictionary-dir "$pitch_dic"
```

A copy was already in the local uv cache during development. On this machine that directory can be supplied to `--dictionary-dir` directly while the cache entry exists.

```text
/home/xd009642/.cache/uv/archive-v0/-eDEUbJuE-zx6XmOZYsAM/unidic_lite/dicdir
```

UniDic targets are derived for an isolated dictionary word or a noun immediately followed by が. The accent position gives the mora after which pitch drops. A final-accent word and a flat word share the same internal shape when a particle is omitted.

| Prompt | Mora | Target |
| --- | --- | --- |
| 箸が | は・し・が | HLL |
| 橋が | は・し・が | LHL |
| 端が | は・し・が | LHH |

The targets above were extracted with real UniDic 2.1.2 and cross-checked against the Tokyo contrasts described in [Japanese pitch accent](https://en.wikipedia.org/wiki/Japanese_pitch_accent). A reading override that differs from UniDic disables its target. When multiple accent positions produce different shapes, the page shows the alternatives so you can enter the desired target. Plain hiragana spellings such as はし can represent multiple words, so use the intended kanji to request a dictionary target.

## Sentence targets

The preview, pitch tones and recording analysis use the same selection rules. The prompt supplies the text. For an unprompted take, the ReazonSpeech transcript can supply it after recognition.

1. A manually entered H/L pattern wins. The user’s reading controls alignment.
2. A unique compatible UniDic word or noun + が target takes precedence over sentence predictions. When UniDic lists several compatible patterns, automatic selection is restricted to those patterns.
3. [Mecari](https://github.com/google/mecari) supplies the spoken reading, accent phrases and pitch drops for sentences. Long vowels can have equivalent spellings, such as いい and いー. When the existing reading is equivalent, the app preserves the spelling used for alignment.
4. [Open JTalk](https://pypi.org/project/pyopenjtalk-plus/) supplies a fallback when Mecari is unavailable or disagrees with an explicit reading. If neither prediction fits the aligned mora, check the kana or enter a pattern manually.

The label above the guide identifies the predictor. For a Mecari guide the app checks Open JTalk's reading and compares patterns on identical phrase spans. A changed break counts as a difference even when all H/L labels match. An incompatible reading prompts a kana check. If Open JTalk has no estimate, the app omits this comparison. The check has no weight in the pronunciation score.

Pitch comparisons skip phrase boundaries, long pauses and recognized contractions. The guide plays the estimated pattern at a steady tempo without modeling sentence intonation. See [the paired benchmark](mecari.md) for evaluation against JSUT labels and recorded speech.
