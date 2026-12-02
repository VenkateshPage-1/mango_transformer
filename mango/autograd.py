"""
autograd.py - a tiny engine that works out how to NUDGE every number (training).

In the chat: "the tables start as random numbers, and every time the model
guesses wrong, every number is nudged a little". This file is the nudging.

A Tensor is a block of numbers that remembers how it was made. After we
compute the loss (how wrong the guess was), loss.backward() walks back
through every step and fills in .grad for every number: "if this number goes
up a little, does the loss go up or down, and by how much?" The optimizer
then moves every number a little in the direction that lowers the loss.

Only the operations a Transformer needs are here (about 20). Each one has a
forward rule (the maths) and a backward rule (how a small change flows back).
tests/test_autograd.py checks every backward rule against brute-force nudging.
"""

import numpy as np


def _unbroadcast(g, shape):
    """If a small block was stretched to a big shape (broadcasting), add the
    gradients back up so they fit the small block again."""
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for i, s in enumerate(shape):
        if s == 1 and g.shape[i] != 1:
            g = g.sum(axis=i, keepdims=True)
    return g


class Tensor:
    def __init__(self, data, requires_grad=False, parents=(), op=""):
        self.data = np.asarray(data, dtype=np.float64)
        self.requires_grad = requires_grad
        self.grad = None
        self._parents = parents
        self._backward = None
        self.op = op

    # -- helpers -------------------------------------------------------------
    @property
    def shape(self):
        return self.data.shape

    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op='{self.op}')"

    @staticmethod
    def wrap(x):
        return x if isinstance(x, Tensor) else Tensor(x)

    def _acc(self, g):
        if not self.requires_grad:
            return
        g = _unbroadcast(g, self.data.shape)
        self.grad = g.copy() if self.grad is None else self.grad + g

    def _child(self, data, parents, op):
        return Tensor(data, requires_grad=any(p.requires_grad for p in parents), parents=parents, op=op)

    # -- arithmetic ----------------------------------------------------------
    def __add__(self, other):
        other = Tensor.wrap(other)
        out = self._child(self.data + other.data, (self, other), "add")

        def back():
            self._acc(out.grad)
            other._acc(out.grad)
        out._backward = back
        return out

    __radd__ = __add__

    def __neg__(self):
        out = self._child(-self.data, (self,), "neg")

        def back():
            self._acc(-out.grad)
        out._backward = back
        return out

    def __sub__(self, other):
        return self + (-Tensor.wrap(other))

    def __rsub__(self, other):
        return Tensor.wrap(other) + (-self)

    def __mul__(self, other):
        other = Tensor.wrap(other)
        out = self._child(self.data * other.data, (self, other), "mul")

        def back():
            self._acc(out.grad * other.data)
            other._acc(out.grad * self.data)
        out._backward = back
        return out

    __rmul__ = __mul__

    def __pow__(self, p):
        assert isinstance(p, (int, float))
        out = self._child(self.data ** p, (self,), "pow")

        def back():
            self._acc(out.grad * p * self.data ** (p - 1))
        out._backward = back
        return out

    def __truediv__(self, other):
        if isinstance(other, (int, float)):
            return self * (1.0 / other)
        return self * Tensor.wrap(other) ** -1

    def __matmul__(self, other):
        other = Tensor.wrap(other)
        out = self._child(self.data @ other.data, (self, other), "matmul")

        def back():
            g = out.grad
            self._acc(g @ np.swapaxes(other.data, -1, -2))
            other._acc(np.swapaxes(self.data, -1, -2) @ g)
        out._backward = back
        return out

    # -- reductions and shapes ----------------------------------------------
    def sum(self, axis=None, keepdims=False):
        out = self._child(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def back():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis)
            self._acc(np.broadcast_to(g, self.data.shape))
        out._backward = back
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) / float(n)

    def reshape(self, *shape):
        out = self._child(self.data.reshape(*shape), (self,), "reshape")

        def back():
            self._acc(out.grad.reshape(self.data.shape))
        out._backward = back
        return out

    def transpose(self, *axes):
        out = self._child(self.data.transpose(*axes), (self,), "transpose")
        inverse = np.argsort(axes)

        def back():
            self._acc(out.grad.transpose(*inverse))
        out._backward = back
        return out

    # -- element-wise functions ---------------------------------------------
    def exp(self):
        e = np.exp(self.data)
        out = self._child(e, (self,), "exp")

        def back():
            self._acc(out.grad * e)
        out._backward = back
        return out

    def log(self):
        out = self._child(np.log(self.data), (self,), "log")

        def back():
            self._acc(out.grad / self.data)
        out._backward = back
        return out

    def relu(self):
        out = self._child(np.maximum(0.0, self.data), (self,), "relu")

        def back():
            self._acc(out.grad * (self.data > 0))
        out._backward = back
        return out

    def softmax(self, axis=-1):
        x = self.data - self.data.max(axis=axis, keepdims=True)
        e = np.exp(x)
        y = e / e.sum(axis=axis, keepdims=True)
        out = self._child(y, (self,), "softmax")

        def back():
            g = out.grad
            self._acc(y * (g - (g * y).sum(axis=axis, keepdims=True)))
        out._backward = back
        return out

    # -- training ------------------------------------------------------------
    def backward(self):
        """Fill in .grad for every Tensor that led to this one (usually the loss)."""
        order, seen, stack = [], set(), [(self, False)]
        while stack:
            node, done = stack.pop()
            if done:
                order.append(node)
                continue
            if id(node) in seen:
                continue
            seen.add(id(node))
            stack.append((node, True))
            for p in node._parents:
                if id(p) not in seen:
                    stack.append((p, False))
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            if node._backward is not None and node.grad is not None:
                node._backward()


def embedding(weight, ids):
    """Look up rows of the records book. ids: integer array of any shape."""
    ids = np.asarray(ids)
    out = Tensor(weight.data[ids], requires_grad=weight.requires_grad, parents=(weight,), op="embedding")

    def back():
        g = np.zeros_like(weight.data)
        np.add.at(g, ids, out.grad)
        weight._acc(g)
    out._backward = back
    return out


def cross_entropy(logits, targets, weights):
    """How wrong were the guesses?  -log(chance given to the right answer),
    averaged over the positions whose weight is 1 (we only grade the answers).

    logits : Tensor (N, V)    targets: int array (N,)    weights: array (N,) of 0/1
    """
    targets = np.asarray(targets)
    w = np.asarray(weights, dtype=float)
    x = logits.data - logits.data.max(axis=1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(axis=1, keepdims=True)
    n = max(w.sum(), 1.0)
    picked = p[np.arange(len(targets)), targets]
    loss = float(-(w * np.log(picked + 1e-12)).sum() / n)
    out = Tensor(loss, requires_grad=logits.requires_grad, parents=(logits,), op="cross_entropy")

    def back():
        g = p.copy()
        g[np.arange(len(targets)), targets] -= 1.0
        logits._acc(out.grad * g * w[:, None] / n)
    out._backward = back
    return out
