"""
Checks every backward rule against brute force: nudge one number by a tiny
amount, see how much the loss moves, and compare with what backward() said.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mango import nn  # noqa: E402
from mango.autograd import Tensor, cross_entropy, embedding  # noqa: E402


def numeric_grad(f, x, idx, h=1e-6):
    old = x.data[idx]
    x.data[idx] = old + h
    up = f()
    x.data[idx] = old - h
    down = f()
    x.data[idx] = old
    return (up - down) / (2 * h)


def check_op(name, build, inputs, rng, n_checks=6):
    def f():
        return float(build().data.sum() if build().data.ndim else build().data)
    for t in inputs:
        t.grad = None
    out = build()
    loss = out.sum() if out.data.ndim else out
    loss.backward()
    worst = 0.0
    for t in inputs:
        for _ in range(n_checks):
            idx = tuple(rng.integers(0, s) for s in t.data.shape)
            num = numeric_grad(f, t, idx)
            ana = t.grad[idx]
            worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
    ok = worst < 1e-4
    print(f"  {'ok ' if ok else 'BAD'} {name:<14} worst relative error {worst:.2e}")
    return ok


def run():
    rng = np.random.default_rng(0)
    T = lambda *s: Tensor(rng.standard_normal(s), requires_grad=True)  # noqa: E731
    a, b, c = T(3, 4), T(4, 5), T(3, 4)
    w3, x3 = T(4, 5), T(2, 3, 4)
    ids = rng.integers(0, 6, size=(2, 3))
    E = T(6, 4)
    L = T(5, 7)
    tg = rng.integers(0, 7, size=5)
    wt = np.array([1, 0, 1, 1, 0], dtype=float)
    pos = Tensor(np.abs(rng.standard_normal((3, 4))) + 0.5, requires_grad=True)
    results = [
        check_op("add", lambda: a + c, [a, c], rng),
        check_op("mul", lambda: a * c, [a, c], rng),
        check_op("matmul", lambda: a @ b, [a, b], rng),
        check_op("batch matmul", lambda: x3 @ w3, [x3, w3], rng),
        check_op("pow", lambda: pos ** -0.5, [pos], rng),
        check_op("sum/mean", lambda: (a.sum(axis=1, keepdims=True) * a.mean(axis=0)), [a], rng),
        check_op("transpose", lambda: (x3.transpose(0, 2, 1) * 2.0).reshape(2, 12), [x3], rng),
        check_op("exp/log", lambda: (pos.exp() + 1.0).log(), [pos], rng),
        check_op("relu", lambda: a.relu() * c, [a, c], rng),
        check_op("softmax", lambda: a.softmax(axis=-1) * c, [a, c], rng),
        check_op("embedding", lambda: embedding(E, ids) * 1.5, [E], rng),
        check_op("cross_entropy", lambda: cross_entropy(L, tg, wt), [L], rng),
    ]

    # whole models
    V = 9
    gpt = nn.TinyGPT(V, d=4, n_heads=2, d_ff=6, n_layers=1, seed=1)
    ids = rng.integers(1, V, size=(2, 5))
    tg2 = rng.integers(1, V, size=(2, 5))
    w2 = np.ones((2, 5))
    results.append(check_op("TinyGPT", lambda: nn.flat_loss(gpt(ids), tg2, w2), gpt.params(), rng, n_checks=2))
    bert = nn.TinyBERT(V, d=4, n_heads=2, d_ff=6, n_layers=1, seed=2)
    valid = np.array([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=bool)
    results.append(check_op("TinyBERT", lambda: nn.flat_loss(bert(ids, valid), tg2, w2), bert.params(), rng, n_checks=2))
    ed = nn.TinyEncDec(V, d=4, n_heads=2, d_ff=6, n_layers=1, seed=3)
    results.append(check_op("TinyEncDec", lambda: nn.flat_loss(ed(ids, valid, ids[:, :3]), tg2[:, :3], w2[:, :3]),
                            ed.params(), rng, n_checks=2))
    return all(results)


if __name__ == "__main__":
    ok = run()
    print("all gradient checks passed" if ok else "SOME GRADIENT CHECKS FAILED")
    sys.exit(0 if ok else 1)
