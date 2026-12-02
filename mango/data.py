"""
data.py - the tiny "textbook" the Part B models learn from.

25 things and their colours, asked in 4 different ways. The models have never
seen any language before: everything they know about mangoes comes from here.
"""

import numpy as np

from .tokenizer import WordVocab, split_words

COLOURS = {
    "mango": "yellow", "banana": "yellow", "lemon": "yellow", "corn": "yellow",
    "apple": "red", "cherry": "red", "tomato": "red", "strawberry": "red",
    "grape": "purple", "plum": "purple", "eggplant": "purple",
    "sky": "blue", "ocean": "blue", "blueberry": "blue",
    "grass": "green", "leaf": "green", "lime": "green", "cucumber": "green",
    "tangerine": "orange", "carrot": "orange", "pumpkin": "orange",
    "coal": "black", "crow": "black",
    "snow": "white", "milk": "white",
}

QUESTIONS = [
    "What is the color of {x} ?",
    "What color is {x} ?",
    "What is the colour of the {x} ?",
    "Which color is the {x} ?",
]

FILL_INS = [
    "the color of {x} is [MASK] .",
    "{x} is [MASK] .",
    "[MASK] is the color of the {x} .",
    "a {x} is usually [MASK] .",
]

MANGO_QUESTION = "What is the color of mango ?"
MANGO_FILL_IN = "the color of mango is [MASK] ."


def all_sentences():
    out = []
    for x, c in COLOURS.items():
        for q in QUESTIONS:
            out.append(q.format(x=x) + f" {c} [stop]")
        for f in FILL_INS:
            out.append(f.format(x=x).replace("[MASK]", c))
            out.append(f.format(x=x))
    out.append("[start]")
    return out


VOCAB = WordVocab(all_sentences())


def _pad(seqs, pad_id=0):
    T = max(len(s) for s in seqs)
    ids = np.full((len(seqs), T), pad_id, dtype=int)
    valid = np.zeros((len(seqs), T), dtype=bool)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = s
        valid[i, :len(s)] = True
    return ids, valid


HELD_OUT = {("mango", 0)}   # the model never sees our exact question during training


def gpt_batch(held_out=HELD_OUT):
    """inputs: question + answer (minus the last piece); targets: shifted by one.
    Only the answer positions are graded (weight 1): 'colour' and '[stop]'.
    held_out: (thing, template number) pairs left out of training."""
    seqs, n_question = [], []
    for x, c in COLOURS.items():
        for qi, q in enumerate(QUESTIONS):
            if (x, qi) in held_out:
                continue
            question = VOCAB.encode(q.format(x=x))
            seqs.append(question + VOCAB.encode(f"{c} [stop]"))
            n_question.append(len(question))
    ids, valid = _pad(seqs)
    inputs, targets = ids[:, :-1], ids[:, 1:]
    weights = np.zeros(targets.shape)
    for i, nq in enumerate(n_question):
        weights[i, nq - 1] = 1.0   # predict the colour right after '?'
        weights[i, nq] = 1.0       # then predict [stop]
    return inputs, targets, weights


def bert_batch(held_out=HELD_OUT):
    """Sentences with one [MASK]; only the [MASK] position is graded."""
    seqs, tgts = [], []
    mask_id = VOCAB.stoi["[MASK]"]
    for x, c in COLOURS.items():
        for fi, f in enumerate(FILL_INS):
            if (x, fi) in held_out:
                continue
            s = VOCAB.encode(f.format(x=x))
            seqs.append(s)
            t = [0] * len(s)
            t[s.index(mask_id)] = VOCAB.stoi[c]
            tgts.append(t)
    ids, valid = _pad(seqs)
    targets, _ = _pad(tgts)
    weights = (ids == mask_id).astype(float)
    return ids, valid, targets, weights


def encdec_batch(held_out=HELD_OUT):
    """source = question; decoder input = [start] colour; decoder target = colour [stop]."""
    srcs, tins, touts = [], [], []
    for x, c in COLOURS.items():
        for qi, q in enumerate(QUESTIONS):
            if (x, qi) in held_out:
                continue
            srcs.append(VOCAB.encode(q.format(x=x)))
            tins.append(VOCAB.encode(f"[start] {c}"))
            touts.append(VOCAB.encode(f"{c} [stop]"))
    src, src_valid = _pad(srcs)
    tgt_in, _ = _pad(tins)
    tgt_out, _ = _pad(touts)
    weights = np.ones(tgt_out.shape)
    return src, src_valid, tgt_in, tgt_out, weights


def words_of(text):
    return split_words(text)
