"""
story_training.py - let TRAINING make the story's tables, instead of me.

Two of your questions from the chat:

    "Who creates the [1, 1, 0, 0] search list?"
    "How did you get [2, 10, 0, 0]?"

In the story I made those tables by hand. Here the story model runs with the
REAL attention recipe (scaled softmax) and one table starts as random numbers.
Training then nudges only that table until the model answers correctly:

    after '?'      -> 'yellow'
    after 'yellow' -> '[stop]'

Experiment 1: only the Query table W_Q learns           (5 x 5 = 25 numbers)
Experiment 2: only the detectors and messages learn     (5x2 + 2 + 2x5 = 22 numbers)

Everything else stays exactly as in story.py.
"""

import math

import numpy as np

from . import nn, ops, story
from .autograd import Tensor, cross_entropy
from .tokenizer import split_words

# The sentence the model reads: the question plus the answer word.
WORDS = split_words(story.QUESTION) + ["yellow"]
Q_POS = WORDS.index("?")          # position 6: after '?' the answer must be 'yellow'
Y_POS = len(WORDS) - 1            # position 7: after 'yellow' the model must stop


def _setup():
    _, X = story.lookup(WORDS)                      # 8 x 5 meaning lists
    T = len(WORDS)
    targets = np.zeros(T, dtype=int)
    targets[Q_POS] = story.WORDS.index("yellow")
    targets[Y_POS] = story.WORDS.index("[stop]")
    weights = np.zeros(T)
    weights[Q_POS] = 1.0                            # only these two guesses are graded
    weights[Y_POS] = 1.0
    return X, targets, weights, ops.causal_mask(T)


def forward(W_Q, W1, B1, W2, B2):
    """The story model with REAL attention (scaled softmax), written with Tensors
    so that training can find the gradient of every number.
    Any of the arguments may be a Tensor (learning) or a NumPy array (fixed)."""
    X, _, _, mask = _setup()
    W_Q, W1, B1, W2, B2 = (Tensor.wrap(t) for t in (W_Q, W1, B1, W2, B2))
    x = Tensor(X)
    d = X.shape[1]
    Q = x @ W_Q                                     # search lists
    K = x                                           # labels  (identity table, as in the story)
    V = x                                           # contents (identity table)
    scores = Q @ K.transpose(1, 0) / math.sqrt(d) + Tensor(mask)
    A = scores.softmax(axis=-1)                     # real attention %
    new = x + A @ V                                 # add
    hidden = (new @ W1 + B1).relu()                 # detectors -> ReLU
    poster = new + hidden @ W2 + B2                 # messages, add again
    logits = poster @ Tensor(story.E).transpose(1, 0)   # score every page of the records book
    return {"Q": Q, "A": A, "new": new, "hidden": hidden, "poster": poster, "logits": logits}


def _snapshot(step, out, loss, grad_row=None):
    pq = ops.softmax(out["logits"].data[Q_POS])
    py = ops.softmax(out["logits"].data[Y_POS])
    return {
        "step": step,
        "loss": float(loss.data),
        "search_q": out["Q"].data[Q_POS].copy(),
        "att_q": out["A"].data[Q_POS].copy(),
        "hidden_q": out["hidden"].data[Q_POS].copy(),
        "hidden_y": out["hidden"].data[Y_POS].copy(),
        "poster_q": out["poster"].data[Q_POS].copy(),
        "probs_q": pq,
        "probs_y": py,
        "pick_q": story.WORDS[int(np.argmax(pq))],
        "pick_y": story.WORDS[int(np.argmax(py))],
        "grad_row": None if grad_row is None else grad_row.copy(),
    }


def _train(learn, fixed, steps, lr, keep):
    """learn: dict name -> Tensor (requires_grad); fixed: dict name -> array."""
    _, targets, weights, _ = _setup()
    opt = nn.Adam(list(learn.values()), lr=lr)
    history = []
    for step in range(steps + 1):
        opt.zero_grad()
        tables = {**fixed, **learn}
        out = forward(tables["W_Q"], tables["W1"], tables["B1"], tables["W2"], tables["B2"])
        loss = cross_entropy(out["logits"], targets, weights)
        loss.backward()
        grad_row = learn["W_Q"].grad[2] if "W_Q" in learn and learn["W_Q"].grad is not None else None
        if step in keep:
            history.append(_snapshot(step, out, loss, grad_row))
        if step == steps:
            break
        opt.step()
    return history


KEEP = (0, 1, 2, 5, 10, 20, 50, 100, 200, 400)


def train_query_table(seed=0, steps=400, lr=0.02, keep=KEEP):
    """Experiment 1: random W_Q, everything else hand-made. Returns (start W_Q, final W_Q, history)."""
    rng = np.random.default_rng(seed)
    start = rng.standard_normal((5, 5)) * 0.3
    W_Q = Tensor(start.copy(), requires_grad=True)
    fixed = {"W1": story.W1, "B1": story.B1, "W2": story.W2, "B2": story.B2}
    history = _train({"W_Q": W_Q}, fixed, steps, lr, keep)
    return start, W_Q.data.copy(), history


def train_feed_forward(seed=0, steps=400, lr=0.05, keep=KEEP):
    """Experiment 2: hand-made W_Q (with real softmax - the case that answered 'mango'
    in chapter 17), random detectors and messages. Returns (start tables, final tables, history)."""
    rng = np.random.default_rng(seed)
    start = {"W1": rng.standard_normal((5, 2)) * 0.3,
             "B1": np.zeros(2),
             "W2": rng.standard_normal((2, 5)) * 0.3}
    learn = {k: Tensor(v.copy(), requires_grad=True) for k, v in start.items()}
    fixed = {"W_Q": story.W_Q, "B2": np.zeros(5)}
    history = _train(learn, fixed, steps, lr, keep)
    final = {k: t.data.copy() for k, t in learn.items()}
    return start, final, history
