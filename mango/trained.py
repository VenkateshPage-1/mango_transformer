"""
trained.py - train the three Part B models (or load them if already trained).

Trained numbers are saved in the models/ folder, so the second run is instant.
Delete that folder, or run `python run_all.py --retrain`, to watch them learn again.
"""

import os
import time

import numpy as np

from . import data, nn, ops

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(HERE, "models")

SETTINGS = dict(d=16, n_heads=2, d_ff=32, n_layers=2, seed=0)
STEPS = 300
LR = 0.01


def _mango_chance_gpt(model):
    ids = np.array([data.VOCAB.encode(data.MANGO_QUESTION)])
    p = ops.softmax(model(ids).data[0, -1])
    return float(p[data.VOCAB.stoi["yellow"]])


def _mango_chance_bert(model):
    s = data.VOCAB.encode(data.MANGO_FILL_IN)
    ids = np.array([s])
    logits = model(ids, np.ones_like(ids, dtype=bool)).data[0]
    p = ops.softmax(logits[s.index(data.VOCAB.stoi["[MASK]"])])
    return float(p[data.VOCAB.stoi["yellow"]])


def _mango_chance_encdec(model):
    src = np.array([data.VOCAB.encode(data.MANGO_QUESTION)])
    tgt = np.array([[data.VOCAB.stoi["[start]"]]])
    p = ops.softmax(model(src, np.ones_like(src, dtype=bool), tgt).data[0, -1])
    return float(p[data.VOCAB.stoi["yellow"]])


def _train(model, forward_loss, chance_fn, steps=STEPS, lr=LR, log_every=10):
    opt = nn.Adam(model.params(), lr=lr)
    history = []
    t0 = time.time()
    for step in range(steps + 1):
        opt.zero_grad()
        loss, acc = forward_loss()
        if step % log_every == 0:
            history.append((step, float(loss.data), acc, chance_fn(model)))
        if step == steps:
            break
        loss.backward()
        opt.step()
    return np.array(history), time.time() - t0


def _cached(name, build, train_fn, retrain):
    os.makedirs(MODEL_DIR, exist_ok=True)
    path = os.path.join(MODEL_DIR, f"{name}.npz")
    model = build()
    if os.path.exists(path) and not retrain:
        z = np.load(path, allow_pickle=False)
        model.set_state([z[f"p{i}"] for i in range(len(model.params()))])
        return model, z["history"], float(z["seconds"]), True
    history, seconds = train_fn(model)
    _RETRAINED.add(name)
    np.savez(path, history=history, seconds=seconds,
             **{f"p{i}": a for i, a in enumerate(model.get_state())})
    return model, history, seconds, False


_RETRAINED = set()   # models already trained again in this run


def _retrain(name):
    """MANGO_RETRAIN=1 (set by run_all.py --retrain): train each model again ONCE in this run;
    later chapters then load the freshly saved numbers instead of training a second time."""
    return os.environ.get("MANGO_RETRAIN") == "1" and name not in _RETRAINED


def gpt(retrain=None):
    V = len(data.VOCAB)
    inp, tgt, w = data.gpt_batch()

    def train_fn(model):
        def fl():
            logits = model(inp)
            acc = float(((logits.data.argmax(-1) == tgt) * w).sum() / w.sum())
            return nn.flat_loss(logits, tgt, w), acc
        return _train(model, fl, _mango_chance_gpt)

    return _cached("gpt", lambda: nn.TinyGPT(V, **SETTINGS), train_fn,
                   _retrain("gpt") if retrain is None else retrain)


def bert(retrain=None):
    V = len(data.VOCAB)
    ids, valid, tgt, w = data.bert_batch()

    def train_fn(model):
        def fl():
            logits = model(ids, valid)
            acc = float(((logits.data.argmax(-1) == tgt) * w).sum() / w.sum())
            return nn.flat_loss(logits, tgt, w), acc
        return _train(model, fl, _mango_chance_bert)

    return _cached("bert", lambda: nn.TinyBERT(V, **SETTINGS), train_fn,
                   _retrain("bert") if retrain is None else retrain)


def encdec(retrain=None):
    V = len(data.VOCAB)
    src, sv, tin, tout, w = data.encdec_batch()

    def train_fn(model):
        def fl():
            logits = model(src, sv, tin)
            acc = float(((logits.data.argmax(-1) == tout) * w).sum() / w.sum())
            return nn.flat_loss(logits, tout, w), acc
        return _train(model, fl, _mango_chance_encdec)

    return _cached("encdec", lambda: nn.TinyEncDec(V, **SETTINGS), train_fn,
                   _retrain("encdec") if retrain is None else retrain)
