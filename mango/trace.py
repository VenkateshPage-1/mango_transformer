"""
trace.py - run a TRAINED model with plain NumPy and keep every in-between
matrix, so the chapters can print the whole journey of one sentence.

It does exactly the same maths as nn.py (tests check that the final scores
are identical), but step by step, one head at a time, nothing hidden.
"""

import math

import numpy as np

from . import ops


def _lin(lin, x):
    y = x @ lin.W.data
    return y + lin.b.data if lin.b is not None else y


def _ln(ln, x):
    return ops.layer_norm(x, ln.gamma.data, ln.beta.data, ln.eps)


def mha(m, xq, xkv, mask):
    Q, K, V = _lin(m.Wq, xq), _lin(m.Wk, xkv), _lin(m.Wv, xkv)
    heads = []
    for h in range(m.h):
        sl = slice(h * m.dk, (h + 1) * m.dk)
        q, k, v = Q[:, sl], K[:, sl], V[:, sl]
        scores = q @ k.T
        scaled = scores / math.sqrt(m.dk)
        masked = scaled + mask if mask is not None else scaled
        A = ops.softmax(masked, axis=-1)
        heads.append({"Q": q, "K": k, "V": v, "scores": scores, "scaled": scaled,
                      "masked": masked, "A": A, "taken": A @ v})
    concat = np.concatenate([hd["taken"] for hd in heads], axis=-1)
    return {"Q": Q, "K": K, "V": V, "heads": heads, "concat": concat, "out": _lin(m.Wo, concat)}


def ff(f, x):
    pre = _lin(f.l1, x)
    hidden = ops.relu(pre)
    return {"pre": pre, "hidden": hidden, "out": _lin(f.l2, hidden)}


def encoder_block(blk, x, mask):
    att = mha(blk.att, x, x, mask)
    add1 = x + att["out"]
    ln1 = _ln(blk.ln1, add1)
    f = ff(blk.ff, ln1["out"])
    add2 = ln1["out"] + f["out"]
    ln2 = _ln(blk.ln2, add2)
    return {"in": x, "att": att, "add1": add1, "ln1": ln1, "ff": f, "add2": add2, "ln2": ln2,
            "out": ln2["out"]}


def decoder_block(blk, x, self_mask, enc=None, cross_mask=None):
    att = mha(blk.att, x, x, self_mask)
    add1 = x + att["out"]
    ln1 = _ln(blk.ln1, add1)
    y = ln1["out"]
    tr = {"in": x, "att": att, "add1": add1, "ln1": ln1}
    if blk.cross is not None:
        cr = mha(blk.cross, y, enc, cross_mask)
        add2 = y + cr["out"]
        ln2 = _ln(blk.ln2, add2)
        tr.update({"cross": cr, "add2": add2, "ln2": ln2})
        y = ln2["out"]
    f = ff(blk.ff, y)
    add3 = y + f["out"]
    ln3 = _ln(blk.ln3, add3)
    tr.update({"ff": f, "add3": add3, "ln3": ln3, "out": ln3["out"]})
    return tr


def gpt(model, ids):
    ids = np.asarray(ids)
    T = len(ids)
    emb = model.emb.W.data[ids]
    P = model.pos[:T]
    x = emb + P
    mask = ops.causal_mask(T)
    layers = []
    for blk in model.blocks:
        tr = decoder_block(blk, x, mask)
        layers.append(tr)
        x = tr["out"]
    logits = _lin(model.head, x)
    return {"ids": ids, "emb": emb, "P": P, "x0": emb + P, "layers": layers, "final": x,
            "logits": logits, "probs": ops.softmax(logits[-1])}


def gpt_cached_step(model, token_id, position, cache):
    """Run ONE new piece through the GPT, re-using the saved K and V rows of the
    earlier pieces (the KV cache). cache: list (one per layer) of dicts with 'K' and 'V'.
    Returns the logits for the next piece and the number of rows computed."""
    x = model.emb.W.data[token_id] + model.pos[position]
    x = x[None, :]
    for li, blk in enumerate(model.blocks):
        m = blk.att
        q, k, v = _lin(m.Wq, x), _lin(m.Wk, x), _lin(m.Wv, x)
        c = cache[li]
        c["K"] = k if c.get("K") is None else np.vstack([c["K"], k])
        c["V"] = v if c.get("V") is None else np.vstack([c["V"], v])
        outs = []
        for h in range(m.h):
            sl = slice(h * m.dk, (h + 1) * m.dk)
            s = q[:, sl] @ c["K"][:, sl].T / math.sqrt(m.dk)
            outs.append(ops.softmax(s, axis=-1) @ c["V"][:, sl])
        att_out = _lin(m.Wo, np.concatenate(outs, axis=-1))
        y = _ln(blk.ln1, x + att_out)["out"]
        x = _ln(blk.ln3, y + ff(blk.ff, y)["out"])["out"]
    return _lin(model.head, x)[0]


def bert(model, ids):
    ids = np.asarray(ids)
    T = len(ids)
    emb = model.emb.W.data[ids]
    P = model.pos[:T]
    x = emb + P
    layers = []
    for blk in model.blocks:
        tr = encoder_block(blk, x, None)
        layers.append(tr)
        x = tr["out"]
    logits = _lin(model.head, x)
    return {"ids": ids, "emb": emb, "P": P, "x0": emb + P, "layers": layers, "final": x, "logits": logits}


def encdec(model, src, tgt):
    src, tgt = np.asarray(src), np.asarray(tgt)
    S, T = len(src), len(tgt)
    x = model.src_emb.W.data[src] + model.pos[:S]
    enc_layers = []
    for blk in model.enc:
        tr = encoder_block(blk, x, None)
        enc_layers.append(tr)
        x = tr["out"]
    enc = x
    y = model.tgt_emb.W.data[tgt] + model.pos[:T]
    dec_layers = []
    for blk in model.dec:
        tr = decoder_block(blk, y, ops.causal_mask(T), enc, None)
        dec_layers.append(tr)
        y = tr["out"]
    logits = _lin(model.head, y)
    return {"src": src, "tgt": tgt, "enc_layers": enc_layers, "enc": enc, "dec_layers": dec_layers,
            "final": y, "logits": logits, "probs": ops.softmax(logits[-1])}
