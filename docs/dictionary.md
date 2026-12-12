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

The practice environment uses [pyopenjtalk-plus](https://pypi.org/project/pyopenjtalk-plus/) to group words and particles into accent phrases and predict each phrase’s accent position. It uses the supplied prompt or, if blank, the ReazonSpeech transcript. A manually entered pattern takes priority, followed by a unique compatible UniDic target. When UniDic gives several patterns, Open JTalk can select one of those contours. The other options remain available.

The app checks the phrase readings against the aligned mora, allowing equivalent spellings such as long vowel marks. A mismatch leaves the sentence without an automatic target. Check names, homophones and unusual readings. Pitch comparisons skip phrase boundaries, long pauses and recognized contractions. The guide plays the estimated pattern at a steady tempo without modeling sentence intonation.

On 424 JSUT clips the frontend produced 424 plans, of which 368 agreed with the reference reading. Of 1,617 phrases with matching boundaries, 1,401 agreed on H/L. Only 77 of the 368 matched throughout. These are comparisons with corpus labels, so treat the proposed phrasing and melody as editable estimates.
