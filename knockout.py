"""
knockout.py - switch OFF one box of the trained GPT and watch what breaks.

To learn what a part of a machine does, take it out and see what stops working.
(Researchers call this an "ablation study".) Here the machine is our tiny GPT
from chapter 19, exactly as in one_page_gpt.py, but every box has an off switch.

    python knockout.py                          every knockout, one line each (mango question)
    python knockout.py no-mask                  one knockout, with details
    python knockout.py no-mask "What color is lime ?"
    python knockout.py --list                   what each knockout does
    python knockout.py --all-things             every knockout x all 25 things: how many still right?
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from one_page_gpt import layer_norm, load, seat_lists, softmax  # noqa: E402

KNOCKOUTS = {
    "none":           "nothing switched off: the normal model",
    "no-seats":       "do not add seat lists (the model is not told the word order)",
    "no-mask":        "no 'no peeking' mask: every word may also look at LATER words",
    "no-scale":       "do not divide match scores by sqrt(dk)",
    "flat-attention": "every word listens EQUALLY to all words it may see (no search lists, no labels)",
    "no-attention":   "skip both attention boxes (words never look at each other)",
    "no-ff":          "skip both feed-forward boxes (no detectors, no messages)",
    "no-add":         "drop the 'Add' (residual): keep only the box's output, forget the input",
    "no-norm":        "drop the 'Norm' (LayerNorm): numbers are not calmed down",
    "L1H1":           "silence layer 1, head 1",
    "L1H2":           "silence layer 1, head 2",
    "L2H1":           "silence layer 2, head 1",
    "L2H2":           "silence layer 2, head 2",
    "no-layer-1":     "skip layer 1 completely",
    "no-layer-2":     "skip layer 2 completely",
}


# ------------------------------------------------ the one-page GPT, with switches
def attention(x, W, n_heads, layer, off, keep=None):
    T, d = x.shape
    dk = d // n_heads
    Q, K, V = x @ W["Wq"], x @ W["Wk"], x @ W["Wv"]
    no_peeking = np.zeros((T, T)) if off == "no-mask" else np.triu(np.full((T, T), -1e9), k=1)
    heads = []
    for h in range(n_heads):
        s = slice(h * dk, (h + 1) * dk)
        scores = Q[:, s] @ K[:, s].T
        if off != "no-scale":
            scores = scores / np.sqrt(dk)
        if off == "flat-attention":
            scores = np.zeros_like(scores)
        A = softmax(scores + no_peeking)
        if keep is not None:
            keep[f"L{layer}H{h + 1}"] = A
        out = A @ V[:, s]
        if off == f"L{layer}H{h + 1}":
            out = np.zeros_like(out)                 # this head says nothing
        heads.append(out)
    return np.concatenate(heads, axis=-1) @ W["Wo"] + W["bo"]


def feed_forward(x, W):
    return np.maximum(0, x @ W["W1"] + W["b1"]) @ W["W2"] + W["b2"]


def add_and_norm(x, box_out, gamma, beta, off):
    y = box_out if off == "no-add" else x + box_out
    return y if off == "no-norm" else layer_norm(y, gamma, beta)


def decoder_layer(x, W, n_heads, layer, off, keep=None):
    if off == f"no-layer-{layer}":
        return x
    if off != "no-attention":
        x = add_and_norm(x, attention(x, W, n_heads, layer, off, keep), W["g1"], W["be1"], off)
    if off != "no-ff":
        x = add_and_norm(x, feed_forward(x, W), W["g2"], W["be2"], off)
    return x


def gpt(roll_numbers, M, off="none", keep=None):
    x = M["book"][roll_numbers]
    if off != "no-seats":
        x = x + seat_lists(len(roll_numbers), x.shape[1])
    for layer, W in enumerate(M["layers"], start=1):
        x = decoder_layer(x, W, M["n_heads"], layer, off, keep)
    logits = x[-1] @ M["out_W"] + M["out_b"]
    return softmax(logits)


def answer(question, M, vocab, off="none", max_rounds=4):
    rolls = [vocab.stoi[w] for w in question.split()]
    words = []
    for _ in range(max_rounds):
        pick = int(np.argmax(gpt(np.array(rolls), M, off)))
        rolls.append(pick)
        words.append(vocab.itos[pick])
        if words[-1] == "[stop]":
            break
    return words


# ----------------------------------------------------------------- reports
def one_line(question, M, vocab, off):
    rolls = np.array([vocab.stoi[w] for w in question.split()])
    p = gpt(rolls, M, off)
    top = np.argsort(-p)[:3]
    words = answer(question, M, vocab, off)
    return p, words, ", ".join(f"{vocab.itos[i]} {100 * p[i]:.1f}%" for i in top)


def table(question, M, vocab):
    from mango import data
    right = data.COLOURS.get(question.split()[-2], None)
    print(f"Question: {question}" + (f"   (right answer: {right})" if right else ""))
    print(f"  {'switched off':15} {'answer':22} {'top 3 chances for the first word'}")
    for off in KNOCKOUTS:
        _, words, top3 = one_line(question, M, vocab, off)
        ok = "" if right is None else ("  ok" if words[:2] == [right, "[stop]"] else "  BROKEN")
        print(f"  {off:15} {' '.join(words):22} {top3}{ok}")


def details(off, question, M, vocab):
    words_in = question.split()
    print(f"Switched off: {off} - {KNOCKOUTS[off]}")
    print(f"Question    : {question}")
    keep = {}
    gpt(np.array([vocab.stoi[w] for w in words_in]), M, off, keep)
    for name, A in keep.items():
        a = A[-1]
        top = np.argsort(-a)[:2]
        silenced = "  (silenced: its output is thrown away)" if name == off else ""
        print(f"  {name}: last word looks at " + ", ".join(f"'{words_in[i]}' {100 * a[i]:.0f}%" for i in top)
              + silenced)
    if not keep:
        print("  (no attention box ran)")
    _, words, top3 = one_line(question, M, vocab, off)
    _, normal, _ = one_line(question, M, vocab, "none")
    print(f"  first-word chances: {top3}")
    print(f"  answer            : {' '.join(words)}     (normal model: {' '.join(normal)})")


def all_things(M, vocab):
    """For every knockout: on how many of the questions (every thing x every way of asking)
    is the first word still the right colour?"""
    from mango import data
    total = len(data.COLOURS) * len(data.QUESTIONS)
    print(f"How many of the {total} questions ({len(data.COLOURS)} things x {len(data.QUESTIONS)} "
          "ways of asking) still get the right colour?")
    for off in KNOCKOUTS:
        good = 0
        for thing, colour in data.COLOURS.items():
            for q in data.QUESTIONS:
                rolls = np.array(data.VOCAB.encode(q.format(x=thing)))
                good += vocab.itos[int(np.argmax(gpt(rolls, M, off)))] == colour
        print(f"  {off:15} {good:3} / {total}  {'#' * round(25 * good / total)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    M, vocab = load()
    if "--list" in args:
        for k, v in KNOCKOUTS.items():
            print(f"  {k:15} {v}")
        sys.exit()
    if "--all-things" in args:
        all_things(M, vocab)
        sys.exit()
    offs = [a for a in args if a in KNOCKOUTS]
    texts = [a for a in args if a not in KNOCKOUTS]
    question = texts[0] if texts else "What is the color of mango ?"
    unknown = [w for w in question.split() if w not in vocab.stoi]
    if unknown:
        sys.exit(f"Unknown words {unknown}. Put spaces around '?', and use words from: {' '.join(vocab.itos)}")
    if offs:
        details(offs[0], question, M, vocab)
    else:
        table(question, M, vocab)
