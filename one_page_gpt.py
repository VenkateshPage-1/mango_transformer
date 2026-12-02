"""
one_page_gpt.py - the WHOLE GPT-style Transformer on one page, in plain NumPy.

No classes, no tricks, no autograd: just the boxes of the Miro diagram (right
tower, without cross attention), in order. It uses the numbers our tiny GPT
learned in chapter 19 and answers the mango question.

    python one_page_gpt.py
    python one_page_gpt.py "What color is lime ?"

Read it top to bottom. Every line is one box you already know.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


# ------------------------------------------------------------------ helpers
def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))          # scores -> percentages
    return e / e.sum(axis=-1, keepdims=True)


def layer_norm(x, gamma, beta, eps=1e-5):
    mean = x.mean(axis=-1, keepdims=True)                  # each word's average
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)   # each word's spread
    return (x - mean) / np.sqrt(var + eps) * gamma + beta  # calm numbers, then rescale


def seat_lists(T, d):
    """The 2017 recipe: number 2i = sin(seat / 10000^(2i/d)), number 2i+1 = cos(...)."""
    P = np.zeros((T, d))
    for seat in range(T):
        for k in range(d):
            angle = seat / 10000 ** (2 * (k // 2) / d)
            P[seat, k] = np.sin(angle) if k % 2 == 0 else np.cos(angle)
    return P


# ------------------------------------------------------------- one layer
def attention(x, W, n_heads):
    T, d = x.shape
    dk = d // n_heads
    Q, K, V = x @ W["Wq"], x @ W["Wk"], x @ W["Wv"]        # search lists, labels, contents
    no_peeking = np.triu(np.full((T, T), -1e9), k=1)       # -inf above the diagonal
    heads = []
    for h in range(n_heads):                               # every head does stages 1-4
        s = slice(h * dk, (h + 1) * dk)
        scores = Q[:, s] @ K[:, s].T / np.sqrt(dk)         # match scores, scaled
        A = softmax(scores + no_peeking)                   # attention %
        heads.append(A @ V[:, s])                          # take information
    concat = np.concatenate(heads, axis=-1)                # join the heads side by side
    return concat @ W["Wo"] + W["bo"]                      # mix them (Linear)


def feed_forward(x, W):
    detectors = np.maximum(0, x @ W["W1"] + W["b1"])       # detectors, ReLU
    return detectors @ W["W2"] + W["b2"]                   # messages


def decoder_layer(x, W, n_heads):
    x = layer_norm(x + attention(x, W, n_heads), W["g1"], W["be1"])    # Add & Norm
    x = layer_norm(x + feed_forward(x, W), W["g2"], W["be2"])          # Add & Norm
    return x


# ----------------------------------------------------------- the whole model
def gpt(roll_numbers, M):
    x = M["book"][roll_numbers]                            # records book -> meaning lists
    x = x + seat_lists(len(roll_numbers), x.shape[1])      # + seat lists
    for W in M["layers"]:                                  # N layers
        x = decoder_layer(x, W, M["n_heads"])
    logits = x[-1] @ M["out_W"] + M["out_b"]               # LAST word scores every piece
    return softmax(logits)                                 # chances


def answer(question, M, vocab, max_rounds=5):
    rolls = [vocab.stoi[w] for w in question.split()]      # cut into pieces, roll numbers
    words = []
    for _ in range(max_rounds):                            # the loop: one word per round
        chances = gpt(np.array(rolls), M)
        pick = int(np.argmax(chances))                     # temperature 0: take the top
        rolls.append(pick)
        words.append(vocab.itos[pick])
        if words[-1] == "[stop]":
            break
    return words, chances


# ------------------------------------------------- load the learned numbers
def load():
    from mango import data, trained
    model, _, _, _ = trained.gpt()
    layers = []
    for b in model.blocks:
        a, f = b.att, b.ff
        layers.append({"Wq": a.Wq.W.data, "Wk": a.Wk.W.data, "Wv": a.Wv.W.data,
                       "Wo": a.Wo.W.data, "bo": a.Wo.b.data,
                       "g1": b.ln1.gamma.data, "be1": b.ln1.beta.data,
                       "W1": f.l1.W.data, "b1": f.l1.b.data, "W2": f.l2.W.data, "b2": f.l2.b.data,
                       "g2": b.ln3.gamma.data, "be2": b.ln3.beta.data})
    M = {"book": model.emb.W.data, "layers": layers, "n_heads": model.cfg["n_heads"],
         "out_W": model.head.W.data, "out_b": model.head.b.data}
    return M, data.VOCAB


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "What is the color of mango ?"
    M, vocab = load()
    unknown = [w for w in question.split() if w not in vocab.stoi]
    if unknown:
        sys.exit(f"Unknown words {unknown}. Put spaces around '?', and use words from: {' '.join(vocab.itos)}")
    words, _ = answer(question, M, vocab)
    first = gpt(np.array([vocab.stoi[w] for w in question.split()]), M)
    top = np.argsort(-first)[:3]
    print(question)
    print("  chances for the first word: " + ", ".join(f"{vocab.itos[i]} {100 * first[i]:.1f}%" for i in top))
    print("  answer: " + " ".join(words))
