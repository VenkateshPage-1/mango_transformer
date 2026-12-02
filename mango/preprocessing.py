"""
preprocessing.py - the OLD way of preparing text (your course's Section 3),
so you can see what it does and why Transformers mostly skip it.

    normalize()   Unicode normalization (NFC, NFD, NFKC, NFKD)
    stem()        chop endings by rules (a small part of the Porter stemmer)
    lemmatize()   look up the dictionary form (needs to know noun/verb)
    remove_stopwords()
"""

import unicodedata

STOPWORDS = {"a", "an", "the", "is", "are", "was", "of", "to", "in", "on", "and", "what"}


def normalize(text, form="NFKC"):
    return unicodedata.normalize(form, text)


def code_points(text):
    return " ".join(f"U+{ord(c):04X}" for c in text)


def _has_vowel(s):
    return any(c in "aeiou" for c in s)


def stem(word):
    """A small piece of the Porter stemmer (steps 1a and 1b). Rules only - no dictionary."""
    w = word.lower()
    # step 1a: plurals
    if w.endswith("sses"):
        w = w[:-2]
    elif w.endswith("ies"):
        w = w[:-2]
    elif w.endswith("ss"):
        pass
    elif w.endswith("s"):
        w = w[:-1]
    # step 1b: -eed, -ed, -ing
    if w.endswith("eed"):
        if len(w) > 4:
            w = w[:-1]
    else:
        for suf in ("ed", "ing"):
            if w.endswith(suf) and _has_vowel(w[:-len(suf)]):
                w = w[:-len(suf)]
                if w.endswith(("at", "bl", "iz")):
                    w += "e"
                elif len(w) > 2 and w[-1] == w[-2] and w[-1] not in "lsz":
                    w = w[:-1]
                break
    return w


# A tiny lemma dictionary. Real lemmatizers (spaCy, NLTK WordNet) have large ones.
_LEMMAS = {
    ("mice", "noun"): "mouse", ("was", "verb"): "be", ("is", "verb"): "be",
    ("are", "verb"): "be", ("better", "adj"): "good", ("ran", "verb"): "run",
    ("running", "verb"): "run", ("studies", "verb"): "study", ("studies", "noun"): "study",
    ("mangoes", "noun"): "mango", ("meeting", "noun"): "meeting", ("meeting", "verb"): "meet",
    ("loved", "verb"): "love", ("loves", "verb"): "love", ("loving", "verb"): "love",
}


def lemmatize(word, pos="noun"):
    return _LEMMAS.get((word.lower(), pos), word.lower())


def remove_stopwords(words):
    return [w for w in words if w.lower() not in STOPWORDS]
