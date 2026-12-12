"""Lexical practice targets from UniDic pronunciation and accent entries."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from threading import Lock

from .reference import command, split_mora, to_hiragana


_frontend_lock = Lock()


def accent_pattern(mora_count, downstep):
    if downstep == 1:
        return "H" + "L" * (mora_count - 1)
    high_count = downstep - 1 if downstep else mora_count - 1
    return "L" + "H" * high_count + "L" * (mora_count - high_count - 1)


def unidic_sentences(text, dictionary_dir):
    """Preserve punctuation and sentence boundaries for corpus callers."""
    data = command(
        [
            "mecab",
            "-r",
            "/dev/null",
            "-d",
            str(dictionary_dir),
            "-O",
            "",
            "-F",
            r"%m\t%f[9]\t%f[0]\t%f[5]\t%f[23]\n",
            "-U",
            r"%m\t\t\t\t\n",
            "-E",
            r"EOS\n",
        ],
        text.encode(),
    )
    tokens = []
    for row in data.decode().splitlines():
        if row == "EOS":
            yield tokens
            tokens = []
            continue
        surface, reading, pos, inflection, accent = row.split("\t")
        tokens.append((surface, reading or surface, pos, inflection, accent))


def unidic_prompt(prompt, dictionary_dir):
    tokens = [
        token
        for sentence in unidic_sentences(prompt, dictionary_dir)
        for token in sentence
        if token[2] not in {"記号", "補助記号", "空白"}
    ]
    reading = " ".join(to_hiragana(token[1]) for token in tokens)
    if not tokens:
        return reading, [], False
    word, pronunciation, pos, inflection, accent = tokens[0]
    particle = (
        len(tokens) == 2
        and pos == "名詞"
        and tokens[1][0] == "が"
        and tokens[1][2] == "助詞"
    )
    if not (len(tokens) == 1 or particle) or (
        inflection and not inflection.startswith("終止形")
    ):
        return reading, [], False
    if not accent or not all(value.isdecimal() for value in accent.split(",")):
        return reading, [], False
    # A kana-only spelling can be a homophone, e.g. あめ, whose selected
    # UniDic lexeme would supply an arbitrary target.
    if to_hiragana(word) == word and all(
        "ぁ" <= ch <= "ゖ" or ch == "ー" for ch in word
    ):
        return reading, [], False
    count = len(split_mora(pronunciation))
    length = count + int(particle)
    patterns = dict.fromkeys(
        accent_pattern(length, int(drop))
        for drop in accent.split(",")
        if 0 <= int(drop) <= count
    )
    return reading, list(patterns), particle


@lru_cache(maxsize=1)
def has_frontend():
    # The plus distribution bundles its dictionary. Other distributions
    # sharing this import name can initiate a download on first use.
    try:
        version("pyopenjtalk-plus")
    except PackageNotFoundError:
        return False
    return True


@lru_cache(maxsize=32)
def accent_phrases(text):
    """Return (surface, mora, pattern) tuples from a contextual NJD analysis."""
    if not text.strip() or not has_frontend():
        return ()
    import pyopenjtalk

    if len(text) > 200 or "\x00" in text:
        raise ValueError("Use a short Japanese prompt.")
    # The first node of a chain already carries the *combined* accent.
    with _frontend_lock:
        nodes = pyopenjtalk.run_frontend(text)
    phrases = []
    boundary = True
    for node in nodes:
        if node["mora_size"] == 0:
            boundary = True
            continue
        pron = (
            to_hiragana(node["pron"].replace("’", ""))
            .replace("を", "お")
            .replace("づ", "ず")
        )
        if boundary or node["chain_flag"] != 1:
            phrases.append([node["string"], pron, node["acc"], node["mora_size"]])
        else:
            phrases[-1][0] += node["string"]
            phrases[-1][1] += pron
            phrases[-1][3] += node["mora_size"]
        boundary = False
    result = []
    for surface, pron, drop, n in phrases:
        try:
            units = tuple(split_mora(pron))
        except ValueError:
            return ()
        if len(units) != n or not 0 <= drop <= n:
            return ()
        result.append((surface, units, accent_pattern(n, drop)))
    return tuple(result)
