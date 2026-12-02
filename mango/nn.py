"""
nn.py - real (tiny) Transformers that LEARN their tables.

These are the same boxes as on the Miro board, built from Tensor operations
so that training can nudge every number:

    Embedding          the records book
    positions          sin/cos seat lists (fixed, not learned)
    MultiHeadAttention Linear(Q), Linear(K), Linear(V) -> scores -> softmax -> mix -> concat -> Linear
    LayerNorm          the "norm" in Add & Norm
    FeedForward        detectors -> ReLU -> messages
    EncoderBlock       attention (both directions) + Add&Norm + feed forward + Add&Norm
    DecoderBlock       masked attention + Add&Norm (+ cross attention + Add&Norm) + feed forward + Add&Norm

    TinyGPT            decoder only      (writes: next word)
    TinyBERT           encoder only      (fills in [MASK])
    TinyEncDec         encoder + decoder (the full 2017 diagram)
"""

import math

import numpy as np

from .autograd import Tensor, cross_entropy, embedding
from .ops import NEG_INF, sinusoidal_positions


def _param(rng, shape, scale):
    return Tensor(rng.standard_normal(shape) * scale, requires_grad=True)


class Module:
    """Anything with learnable numbers. params() lists them in a fixed order."""

    def params(self):
        out = []
        for name in sorted(vars(self)):
            v = getattr(self, name)
            if isinstance(v, Tensor) and v.requires_grad:
                out.append(v)
            elif isinstance(v, Module):
                out.extend(v.params())
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, Module):
                        out.extend(item.params())
        return out

    def n_numbers(self):
        return int(sum(p.data.size for p in self.params()))

    def get_state(self):
        return [p.data.copy() for p in self.params()]

    def set_state(self, arrays):
        for p, a in zip(self.params(), arrays):
            p.data = np.array(a, dtype=np.float64)


class Linear(Module):
    def __init__(self, rng, d_in, d_out, bias=True):
        self.W = _param(rng, (d_in, d_out), 1.0 / math.sqrt(d_in))
        self.b = Tensor(np.zeros(d_out), requires_grad=True) if bias else None

    def __call__(self, x):
        y = x @ self.W
        return y + self.b if self.b is not None else y


class Embedding(Module):
    def __init__(self, rng, vocab_size, d):
        self.W = _param(rng, (vocab_size, d), 1.0)

    def __call__(self, ids):
        return embedding(self.W, ids)


class LayerNorm(Module):
    def __init__(self, d, eps=1e-5):
        self.gamma = Tensor(np.ones(d), requires_grad=True)
        self.beta = Tensor(np.zeros(d), requires_grad=True)
        self.eps = eps

    def __call__(self, x):
        mean = x.mean(axis=-1, keepdims=True)
        xc = x - mean
        var = (xc * xc).mean(axis=-1, keepdims=True)
        return xc * (var + self.eps) ** -0.5 * self.gamma + self.beta


class MultiHeadAttention(Module):
    def __init__(self, rng, d, n_heads):
        assert d % n_heads == 0
        self.d, self.h, self.dk = d, n_heads, d // n_heads
        self.Wq = Linear(rng, d, d, bias=False)   # search lists
        self.Wk = Linear(rng, d, d, bias=False)   # labels
        self.Wv = Linear(rng, d, d, bias=False)   # contents
        self.Wo = Linear(rng, d, d, bias=True)    # mix the heads back together
        self.last_A = None

    def _split(self, x):  # (B, T, d) -> (B, heads, T, dk)
        B, T, _ = x.shape
        return x.reshape(B, T, self.h, self.dk).transpose(0, 2, 1, 3)

    def __call__(self, xq, xkv, mask):
        q = self._split(self.Wq(xq))
        k = self._split(self.Wk(xkv))
        v = self._split(self.Wv(xkv))
        scores = q @ k.transpose(0, 1, 3, 2) / math.sqrt(self.dk)
        if mask is not None:
            scores = scores + Tensor(mask)
        A = scores.softmax(axis=-1)
        self.last_A = A.data
        out = A @ v                                  # (B, heads, Tq, dk)
        B, _, Tq, _ = out.shape
        out = out.transpose(0, 2, 1, 3).reshape(B, Tq, self.d)   # concat the heads
        return self.Wo(out)


class FeedForward(Module):
    def __init__(self, rng, d, d_ff):
        self.l1 = Linear(rng, d, d_ff)     # detectors
        self.l2 = Linear(rng, d_ff, d)     # messages

    def __call__(self, x):
        return self.l2(self.l1(x).relu())


class EncoderBlock(Module):
    def __init__(self, rng, d, n_heads, d_ff):
        self.att = MultiHeadAttention(rng, d, n_heads)
        self.ln1 = LayerNorm(d)
        self.ff = FeedForward(rng, d, d_ff)
        self.ln2 = LayerNorm(d)

    def __call__(self, x, mask):
        x = self.ln1(x + self.att(x, x, mask))     # Add & Norm
        return self.ln2(x + self.ff(x))           # Add & Norm


class DecoderBlock(Module):
    def __init__(self, rng, d, n_heads, d_ff, cross=False):
        self.att = MultiHeadAttention(rng, d, n_heads)
        self.ln1 = LayerNorm(d)
        self.cross = MultiHeadAttention(rng, d, n_heads) if cross else None
        self.ln2 = LayerNorm(d) if cross else None
        self.ff = FeedForward(rng, d, d_ff)
        self.ln3 = LayerNorm(d)

    def __call__(self, x, self_mask, enc=None, cross_mask=None):
        x = self.ln1(x + self.att(x, x, self_mask))
        if self.cross is not None:
            x = self.ln2(x + self.cross(x, enc, cross_mask))
        return self.ln3(x + self.ff(x))


# ----------------------------------------------------------------------------
# Masks for a batch (B sentences padded to the same length T)
# ----------------------------------------------------------------------------

def causal_batch_mask(B, T):
    m = np.zeros((T, T))
    m[np.triu_indices(T, k=1)] = NEG_INF
    return np.broadcast_to(m, (B, 1, T, T)).copy()


def key_padding_mask(valid, Tq):
    """valid: (B, Tk) True for real pieces. Hides [pad] pieces from every query."""
    B, Tk = valid.shape
    m = np.where(valid, 0.0, NEG_INF)[:, None, None, :]
    return np.broadcast_to(m, (B, 1, Tq, Tk)).copy()


# ----------------------------------------------------------------------------
# The three model types
# ----------------------------------------------------------------------------

class TinyGPT(Module):
    """Decoder only: question + answer so far -> next word."""

    def __init__(self, vocab_size, d=16, n_heads=2, d_ff=32, n_layers=2, max_len=32, seed=0):
        rng = np.random.default_rng(seed)
        self.cfg = dict(vocab_size=vocab_size, d=d, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers)
        self.emb = Embedding(rng, vocab_size, d)
        self.pos = sinusoidal_positions(max_len, d)
        self.blocks = [DecoderBlock(rng, d, n_heads, d_ff) for _ in range(n_layers)]
        self.head = Linear(rng, d, vocab_size)

    def __call__(self, ids):
        B, T = ids.shape
        x = self.emb(ids) + Tensor(self.pos[:T])
        mask = causal_batch_mask(B, T)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(x)                       # logits (B, T, V)


class TinyBERT(Module):
    """Encoder only: sentence with [MASK] -> fill in the hidden word."""

    def __init__(self, vocab_size, d=16, n_heads=2, d_ff=32, n_layers=2, max_len=32, seed=0):
        rng = np.random.default_rng(seed)
        self.cfg = dict(vocab_size=vocab_size, d=d, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers)
        self.emb = Embedding(rng, vocab_size, d)
        self.pos = sinusoidal_positions(max_len, d)
        self.blocks = [EncoderBlock(rng, d, n_heads, d_ff) for _ in range(n_layers)]
        self.head = Linear(rng, d, vocab_size)    # the MLM head

    def __call__(self, ids, valid):
        B, T = ids.shape
        x = self.emb(ids) + Tensor(self.pos[:T])
        mask = key_padding_mask(valid, T)
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(x)


class TinyEncDec(Module):
    """The full 2017 design: encoder reads the question, decoder writes the answer."""

    def __init__(self, vocab_size, d=16, n_heads=2, d_ff=32, n_layers=2, max_len=32, seed=0):
        rng = np.random.default_rng(seed)
        self.cfg = dict(vocab_size=vocab_size, d=d, n_heads=n_heads, d_ff=d_ff, n_layers=n_layers)
        self.src_emb = Embedding(rng, vocab_size, d)
        self.tgt_emb = Embedding(rng, vocab_size, d)
        self.pos = sinusoidal_positions(max_len, d)
        self.enc = [EncoderBlock(rng, d, n_heads, d_ff) for _ in range(n_layers)]
        self.dec = [DecoderBlock(rng, d, n_heads, d_ff, cross=True) for _ in range(n_layers)]
        self.head = Linear(rng, d, vocab_size)

    def encode(self, src, src_valid):
        B, S = src.shape
        x = self.src_emb(src) + Tensor(self.pos[:S])
        mask = key_padding_mask(src_valid, S)
        for blk in self.enc:
            x = blk(x, mask)
        return x

    def __call__(self, src, src_valid, tgt):
        enc = self.encode(src, src_valid)
        B, T = tgt.shape
        y = self.tgt_emb(tgt) + Tensor(self.pos[:T])
        self_mask = causal_batch_mask(B, T)
        cross_mask = key_padding_mask(src_valid, T)
        for blk in self.dec:
            y = blk(y, self_mask, enc, cross_mask)
        return self.head(y)


# ----------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------

class Adam:
    """Moves every number a little against its gradient (with momentum)."""

    def __init__(self, params, lr=0.01, betas=(0.9, 0.999), eps=1e-8):
        self.params, self.lr, self.b1, self.b2, self.eps = params, lr, betas[0], betas[1], eps
        self.m = [np.zeros_like(p.data) for p in params]
        self.v = [np.zeros_like(p.data) for p in params]
        self.t = 0

    def zero_grad(self):
        for p in self.params:
            p.grad = None

    def step(self):
        self.t += 1
        for i, p in enumerate(self.params):
            if p.grad is None:
                continue
            g = p.grad
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p.data = p.data - self.lr * mh / (np.sqrt(vh) + self.eps)


def flat_loss(logits, targets, weights):
    B, T, V = logits.shape
    return cross_entropy(logits.reshape(B * T, V), targets.reshape(-1), weights.reshape(-1))
