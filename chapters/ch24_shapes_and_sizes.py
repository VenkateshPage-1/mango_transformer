"""Chapter 24 - Shapes and sizes: every matrix in one pass, and counting the numbers by hand."""

import numpy as np

from mango import data, show, trained

NUMBER = 24
TITLE = "Shapes and sizes: every matrix, and how many numbers"


def _gpt2_small():
    """GPT-2 small, counted from its published sizes (d=768, 12 heads, 12 layers,
    feed forward 3072, 50,257 pieces, 1,024 seats, records book reused as output table)."""
    d, layers, d_ff, V, ctx = 768, 12, 3072, 50257, 1024
    parts = {
        "records book (V x d)": V * d,
        "seat lists (learned, 1024 x d)": ctx * d,
        "attention: Q,K,V tables + biases": layers * (d * 3 * d + 3 * d),
        "attention: W_O + bias": layers * (d * d + d),
        "feed forward: detectors + messages": layers * (d * d_ff + d_ff + d_ff * d + d),
        "norms (gamma + beta)": layers * 2 * (2 * d) + 2 * d,
        "output table": 0,
    }
    return parts


def run():
    show.chapter(NUMBER, TITLE, "From our tiny GPT to GPT-2 small: the same boxes, bigger matrices")
    model, _, _, _ = trained.gpt()
    cfg = model.cfg
    d, h, d_ff, V, L = cfg["d"], cfg["n_heads"], cfg["d_ff"], cfg["vocab_size"], cfg["n_layers"]
    dk = d // h
    T = len(data.words_of(data.MANGO_QUESTION))

    show.step("1. Follow the shapes through one pass of 'What is the color of mango ?'")
    show.say(f"T = {T} pieces, d = {d} numbers per meaning list, {h} heads of {dk} numbers, "
             f"{d_ff} detectors per layer, {V} pieces in the records book. 'a x b' means a rows "
             "and b columns. Matrix multiplication (a x b) @ (b x c) gives (a x c): the inside "
             "numbers must match and disappear.")
    rows = [
        ("roll numbers", f"{T}", "one number per piece"),
        ("records book E", f"{V} x {d}", "one page per piece"),
        ("meaning lists X = E[rolls]", f"{T} x {d}", "one row per piece"),
        ("seat lists P", f"{T} x {d}", "added: X + P"),
        ("W_q, W_k, W_v", f"{d} x {d}  (each)", "learned tables"),
        ("Q, K, V = X @ W", f"{T} x {d}  (each)", f"({T} x {d}) @ ({d} x {d})"),
        ("split into heads", f"{h} x ({T} x {dk})", f"{d} = {h} heads x {dk} numbers"),
        ("scores = q @ k.T", f"{T} x {T}  per head", f"({T} x {dk}) @ ({dk} x {T}): word x word"),
        ("mask, softmax -> A", f"{T} x {T}  per head", "every row adds up to 100%"),
        ("taken = A @ v", f"{T} x {dk}  per head", f"({T} x {T}) @ ({T} x {dk})"),
        ("concat", f"{T} x {d}", f"{h} x {dk} side by side"),
        ("W_O (+ bias)", f"{d} x {d}  (+ {d})", "mix the heads"),
        ("Add & Norm", f"{T} x {d}", f"gamma, beta: {d} each"),
        ("detectors W1 (+ b1)", f"{d} x {d_ff}  (+ {d_ff})", f"({T} x {d}) @ ({d} x {d_ff}) = {T} x {d_ff}"),
        ("ReLU", f"{T} x {d_ff}", "negatives -> 0"),
        ("messages W2 (+ b2)", f"{d_ff} x {d}  (+ {d})", f"back to {T} x {d}"),
        ("Add & Norm", f"{T} x {d}", f"end of layer 1; layer 2 repeats it"),
        ("output table (+ bias)", f"{d} x {V}  (+ {V})", "score every piece"),
        ("logits", f"{T} x {V}", "only the LAST row is used to pick"),
        ("chances (softmax)", f"{V}", "adds up to 100%"),
    ]
    show.calc(f"{'box':28} {'shape':22} note", "-" * 86,
              *[f"{a:28} {b:22} {c}" for a, b, c in rows])
    show.check(model.emb.W.data.shape == (V, d) and model.head.W.data.shape == (d, V),
               "the shapes above are the real shapes in the trained model")

    show.step("2. Count the numbers by hand")
    per_layer = {
        "Q, K, V tables (3 x d x d)": 3 * d * d,
        "W_O + bias (d x d + d)": d * d + d,
        "norm 1 (gamma + beta)": 2 * d,
        "detectors + thresholds (d x d_ff + d_ff)": d * d_ff + d_ff,
        "messages + bias (d_ff x d + d)": d_ff * d + d,
        "norm 2 (gamma + beta)": 2 * d,
    }
    layer_total = sum(per_layer.values())
    total = V * d + L * layer_total + d * V + V
    show.calc(*[f"{k:44} = {v:6,}" for k, v in per_layer.items()],
              f"{'one layer':44} = {layer_total:6,}",
              f"{'records book (V x d)':44} = {V * d:6,}",
              f"{'output table + bias (d x V + V)':44} = {d * V + V:6,}",
              f"{'total = book + ' + str(L) + ' layers + output':44} = {total:6,}")
    show.check(total == model.n_numbers(), f"hand count {total:,} = the model's real count {model.n_numbers():,}")

    show.step("3. The same boxes in GPT-2 small (2019)")
    parts = _gpt2_small()
    big_total = sum(parts.values())
    show.calc("d = 768, 12 heads of 64, 12 layers, 3,072 detectors per layer, 50,257 pieces, 1,024 seats",
              *[f"{k:40} = {v:12,}" for k, v in parts.items() if v],
              "output table                             = reuses the records book (weight tying)",
              f"{'total':40} = {big_total:12,}")
    show.check(abs(big_total - 124_439_808) == 0, "about 124 million numbers - the known size of GPT-2 small")

    show.step("4. Where do the numbers live?")
    att = parts["attention: Q,K,V tables + biases"] + parts["attention: W_O + bias"]
    ff = parts["feed forward: detectors + messages"]
    emb = parts["records book (V x d)"] + parts["seat lists (learned, 1024 x d)"]
    show.bars(["records book + seats", "attention tables", "feed forward", "norms"],
              [emb / big_total, att / big_total, ff / big_total, parts["norms (gamma + beta)"] / big_total],
              title="GPT-2 small: share of all numbers")
    show.say("Almost half of GPT-2 small's numbers are feed-forward detectors and messages - "
             "twice as many as the attention tables. Researchers think much of what a model "
             "'knows' (like 'mangoes are yellow') is stored in these detector-message pairs.")

    show.step("5. Memory: the KV cache and the attention matrix")
    tiny_kv = 2 * L * d
    big_kv = 2 * 12 * 768
    show.calc(f"KV cache, tiny GPT : 2 (K and V) x {L} layers x {d} numbers = {tiny_kv} numbers per piece",
              f"KV cache, GPT-2 sm.: 2 x 12 x 768 = {big_kv:,} numbers per piece "
              f"= {big_kv * 4 / 1024:.0f} KB (4 bytes each)",
              f"   for 1,024 pieces : {big_kv * 4 * 1024 / 1024 ** 2:.0f} MB",
              f"attention matrix   : T x T per head per layer - {T} x {T} = {T * T} for our question,",
              "                     1,024 x 1,024 = 1,048,576 for a long GPT-2 text (doubling T makes it 4x)")
    show.note("This is why long conversations are expensive: the KV cache grows with every "
              "piece, and attention compares every piece with every earlier piece.", "real")
