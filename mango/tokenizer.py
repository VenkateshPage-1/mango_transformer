"""
tokenizer.py - cutting text into pieces and giving each piece its roll number.

Three tokenizers live here, from simple to realistic:

1. split_words(text)      cut at spaces and punctuation (what the story uses)
2. PieceTokenizer         greedy longest-piece matching, like BERT's WordPiece:
                          "mangolicious" -> "mango" + "lic" + "ious"
3. learn_bpe(...)         a tiny Byte-Pair-Encoding learner: it DISCOVERS the
                          pieces by repeatedly gluing the most common pair of
                          neighbours together (how GPT-style tokenizers are made)
"""

import re
from collections import Counter


def split_words(text):
    """'What is the color of mango?' -> ['What', 'is', 'the', 'color', 'of', 'mango', '?']"""
    return re.findall(r"\[[a-zA-Z]+\]|\w+|[^\w\s]", text)


class PieceTokenizer:
    """Greedy longest-piece matching.

    For each word: take the longest piece from the list that the word starts
    with, cut it off, repeat with what is left. A piece that continues a word
    is shown with '##' in front (BERT's convention), so you can see where
    words were cut. Single letters are always in the list, so no word is ever
    'unknown' - at worst it is spelled out letter by letter.
    """

    def __init__(self, pieces):
        # pieces: dict piece -> roll number
        self.pieces = dict(pieces)
        for ch in "abcdefghijklmnopqrstuvwxyz":
            self.pieces.setdefault(ch, 900 + ord(ch))
            self.pieces.setdefault("##" + ch, 1900 + ord(ch))

    def split_word(self, word):
        out = []
        rest = word
        first = True
        while rest:
            for end in range(len(rest), 0, -1):
                cand = rest[:end] if first else "##" + rest[:end]
                if cand in self.pieces:
                    out.append(cand)
                    rest = rest[end:]
                    first = False
                    break
            else:  # should never happen because single letters exist
                out.append("[unknown]")
                break
        return out

    def tokenize(self, text):
        pieces = []
        for w in split_words(text):
            if w in self.pieces:
                pieces.append(w)
            else:
                pieces.extend(self.split_word(w.lower()))
        return pieces

    def roll_numbers(self, pieces):
        return [self.pieces.get(p, -1) for p in pieces]


def learn_bpe(corpus_words, n_merges=10):
    """Tiny Byte-Pair Encoding.

    Start with every word spelled as single letters (+ an end-of-word mark).
    Repeat n_merges times:
        count every pair of neighbouring pieces in the corpus
        glue the most frequent pair into one new piece
    Returns the list of merges and the final spelling of each word.
    """
    words = Counter(corpus_words)
    spelled = {w: list(w) + ["</w>"] for w in words}
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for w, count in words.items():
            sym = spelled[w]
            for a, b in zip(sym, sym[1:]):
                pairs[(a, b)] += count
        if not pairs:
            break
        (a, b), freq = pairs.most_common(1)[0]
        merges.append((a, b, freq))
        for w in words:
            sym = spelled[w]
            new = []
            i = 0
            while i < len(sym):
                if i + 1 < len(sym) and sym[i] == a and sym[i + 1] == b:
                    new.append(a + b)
                    i += 2
                else:
                    new.append(sym[i])
                    i += 1
            spelled[w] = new
    return merges, spelled


class WordVocab:
    """A simple word-level vocabulary for the trained models (Part B).
    Every distinct word gets the next roll number, special pieces first."""

    SPECIALS = ["[pad]", "[start]", "[stop]", "[MASK]"]

    def __init__(self, sentences):
        words = []
        for s in sentences:
            for w in split_words(s):
                if w not in words and w not in self.SPECIALS:
                    words.append(w)
        self.itos = list(self.SPECIALS) + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, text):
        return [self.stoi[w] for w in split_words(text)]

    def decode(self, ids):
        return [self.itos[i] for i in ids]
