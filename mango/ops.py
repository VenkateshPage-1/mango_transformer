"""
ops.py - the Transformer's building blocks written as plain NumPy functions.

Nothing here learns anything. Each function takes numbers in and gives numbers
out, and many of them return a dictionary with EVERY in-between matrix so the
chapters can print them.

Shapes used everywhere:
    T = number of words (pieces) in the sentence
    d = length of a meaning list (5 in the story, 16 in the trained model)
    X has shape (T, d): one row per word, one column per feature.
"""

import math

import numpy as np

NEG_INF = -1e9   # "minus infinity" used for masks (a real -inf can create NaN)


# ----------------------------------------------------------------------------
# Softmax and friends
# ----------------------------------------------------------------------------

def softmax(x, axis=-1):
    """Turn scores into percentages that add up to 1.

    Step 1: subtract the biggest score (makes the maths safe, changes nothing)
    Step 2: e^(score)   -> every number becomes positive
    Step 3: divide by the total
    """
    x = np.asarray(x, dtype=float)
    shifted = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(shifted)
    return e / np.sum(e, axis=axis, keepdims=True)


def simple_shares(scores):
    """The method we used in the chat: share = score / total.

    It only works when every score is zero or positive, and it gives nothing
    at all when every score is zero. Real models use softmax instead.
    """
    scores = np.asarray(scores, dtype=float)
    if np.any(scores < 0):
        raise ValueError("simple shares need scores that are >= 0 (softmax does not)")
    total = scores.sum(axis=-1, keepdims=True)
    safe = np.where(total == 0, 1.0, total)
    return np.where(total == 0, 0.0, scores / safe)


def temperature_softmax(logits, temperature):
    """Divide the scores by the temperature, then softmax.
    temperature 0 means "always take the top word" (argmax)."""
    logits = np.asarray(logits, dtype=float)
    if temperature == 0:
        p = np.zeros_like(logits)
        p[np.argmax(logits)] = 1.0
        return p
    return softmax(logits / temperature)


def top_k_filter(probs, k):
    """Keep only the k most likely pieces, then share 100% between them."""
    probs = np.asarray(probs, dtype=float)
    keep = np.argsort(-probs)[:k]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def top_p_filter(probs, p):
    """Keep the most likely pieces until their chances add up to p (nucleus)."""
    probs = np.asarray(probs, dtype=float)
    order = np.argsort(-probs)
    cum = np.cumsum(probs[order])
    n_keep = int(np.searchsorted(cum, p) + 1)
    keep = order[:n_keep]
    out = np.zeros_like(probs)
    out[keep] = probs[keep]
    return out / out.sum()


def lucky_draw(probs, rng):
    """Pick one index at random, with the given chances (the 'bag of balls')."""
    return int(rng.choice(len(probs), p=np.asarray(probs, dtype=float)))


# ----------------------------------------------------------------------------
# Masks
# ----------------------------------------------------------------------------

def causal_mask(T):
    """T x T matrix: 0 where a word may look, NEG_INF where it may not.
    Row = the word that is looking, column = the word it looks at.
    A word may only look at itself and the words BEFORE it (no peeking ahead)."""
    m = np.zeros((T, T))
    m[np.triu_indices(T, k=1)] = NEG_INF
    return m


def padding_mask(T, valid_len):
    """Hide the [pad] pieces at the end of a short sentence."""
    m = np.zeros((T, T))
    m[:, valid_len:] = NEG_INF
    return m


# ----------------------------------------------------------------------------
# Positions (seat numbers)
# ----------------------------------------------------------------------------

def sinusoidal_positions(n_positions, d, start=0):
    """The 2017 paper's recipe. Row p is the seat list for seat (start + p).

        number 2i   = sin(seat / 10000^(2i/d))
        number 2i+1 = cos(seat / 10000^(2i/d))

    For d = 4 this is exactly the recipe from our chat:
        [sin(seat), cos(seat), sin(seat/100), cos(seat/100)]
    For d = 5 (the story) the 5th number uses the next, even slower hand.
    """
    P = np.zeros((n_positions, d))
    for p in range(n_positions):
        seat = p + start
        for k in range(d):
            i = k // 2
            angle = seat / (10000 ** (2 * i / d))
            P[p, k] = math.sin(angle) if k % 2 == 0 else math.cos(angle)
    return P


def chat_seat_list(seat):
    """The 4-number recipe exactly as written on the Miro deep-dive board."""
    return np.array([math.sin(seat), math.cos(seat), math.sin(seat / 100), math.cos(seat / 100)])


def rope_rotate(x, position, base=10000.0):
    """Rotation (RoPE): instead of ADDING a seat list, TURN each pair of numbers
    by an angle that depends on the seat. x has an even length."""
    x = np.asarray(x, dtype=float)
    d = x.shape[-1]
    out = x.copy()
    for i in range(d // 2):
        theta = position / (base ** (2 * i / d))
        c, s = math.cos(theta), math.sin(theta)
        a, b = x[..., 2 * i], x[..., 2 * i + 1]
        out[..., 2 * i] = a * c - b * s
        out[..., 2 * i + 1] = a * s + b * c
    return out


def alibi_bias(T, slope=0.5):
    """ALiBi: no seat lists at all. When matching, subtract slope x distance,
    so far-away words get a small penalty. Combined with the causal mask."""
    b = np.zeros((T, T))
    for q in range(T):
        for k in range(T):
            b[q, k] = -slope * (q - k) if k <= q else NEG_INF
    return b


# ----------------------------------------------------------------------------
# Attention
# ----------------------------------------------------------------------------

def attention(Xq, Xkv, Wq, Wk, Wv, mask=None, share="softmax", scale=True,
              round_taken=False):
    """One attention head, with every in-between matrix returned.

    Xq   : the words that are asking (they make the search lists)
    Xkv  : the words being looked at (they make labels and contents)
           self-attention: Xq and Xkv are the same sentence
           cross-attention: Xq = answer words, Xkv = question words (encoder)
    share: "softmax" (real models) or "chat" (score / total, as in our chat)
    """
    Q = Xq @ Wq            # search lists   (stage 1)
    K = Xkv @ Wk           # labels
    V = Xkv @ Wv           # contents
    scores = Q @ K.T       # match scores   (stage 2)
    d_k = Q.shape[-1]
    scaled = scores / math.sqrt(d_k) if scale else scores.copy()
    masked = scaled + mask if mask is not None else scaled.copy()
    if share == "chat":
        A = simple_shares(np.where(masked < -1e8, 0.0, masked))
    else:
        A = softmax(masked, axis=-1)                       # attention % (stage 3)
    taken = A @ V                                          # take information (stage 4)
    out = np.round(taken) if round_taken else taken
    return {"Q": Q, "K": K, "V": V, "scores": scores, "scaled": scaled,
            "masked": masked, "A": A, "taken": taken, "out": out, "d_k": d_k}


def multi_head(Xq, Xkv, heads, Wo, bo=None, mask=None, share="softmax", scale=True):
    """Several heads at once. heads = list of (Wq, Wk, Wv).
    Their outputs are joined side by side (concat) and mixed by Wo (linear)."""
    traces = [attention(Xq, Xkv, Wq, Wk, Wv, mask=mask, share=share, scale=scale)
              for (Wq, Wk, Wv) in heads]
    concat = np.concatenate([t["out"] for t in traces], axis=-1)
    out = concat @ Wo
    if bo is not None:
        out = out + bo
    return {"heads": traces, "concat": concat, "out": out}


# ----------------------------------------------------------------------------
# Add & Norm, Feed forward
# ----------------------------------------------------------------------------

def layer_norm(x, gamma=None, beta=None, eps=1e-5):
    """Keep every word's list in a normal range:
    subtract its average, divide by its spread, then rescale with gamma/beta."""
    x = np.asarray(x, dtype=float)
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    std = np.sqrt(var + eps)
    normalized = (x - mean) / std
    out = normalized
    if gamma is not None:
        out = out * gamma
    if beta is not None:
        out = out + beta
    return {"mean": mean, "var": var, "std": std, "normalized": normalized, "out": out}


def relu(x):
    """Keep positives, turn negatives into 0 ("did this detector fire?")."""
    return np.maximum(0.0, x)


def feed_forward(x, W1, b1, W2, b2):
    """Detectors -> keep only positive -> messages."""
    pre = x @ W1 + b1          # each detector's raw result
    hidden = relu(pre)         # detectors that did not fire become 0
    out = hidden @ W2 + b2     # fired detectors write their messages
    return {"pre": pre, "hidden": hidden, "out": out}
