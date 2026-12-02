"""Chapter 6 - Turn match scores into attention percentages (simple shares, softmax, scaling)."""

import math

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 6
TITLE = "Attention % (softmax and the scaling by square root of d)"


def run():
    show.chapter(NUMBER, TITLE, "Stage 3 of attention - course lesson 33 (scaled dot-product attention)")
    words = split_words(story.QUESTION)
    _, X = story.lookup(words)
    s = (X @ story.W_Q)[6] @ (X @ story.W_K).T

    show.step("A. The chat's method: share = score / total")
    shares = ops.simple_shares(s)
    show.calc("total = 0 + 0 + 0 + 10 + 0 + 15 + 0 = 25",
              "color: 10 / 25 = 0.40",
              "mango: 15 / 25 = 0.60")
    show.bars(words, shares, title="? listens to... (simple shares)")
    show.check(np.allclose(shares, [0, 0, 0, 0.4, 0, 0.6, 0]), "40% color, 60% mango, as in the chat")

    show.step("B. The real method: softmax")
    show.say("Softmax: e^(score) for every score, then divide by the total. It works with "
             "zero and negative scores, and it makes bigger scores win more clearly.")
    e = np.exp(s - s.max())
    show.calc(*[f"e^({v:>4.0f} - 15) = {x:.6f}" for v, x in zip(s, e)],
              f"total = {e.sum():.6f}")
    p_raw = ops.softmax(s)
    show.bars(words, p_raw, title="softmax(scores) without scaling")

    show.step("C. Scaled: divide by the square root of d first")
    d_k = 5
    p_scaled = ops.softmax(s / math.sqrt(d_k))
    show.calc(f"d_k = {d_k} numbers per search list,  sqrt(d_k) = {math.sqrt(d_k):.3f}",
              f"scaled scores = {show.lst(s / math.sqrt(d_k))}")
    show.bars(words, p_scaled, title="softmax(scores / sqrt(d)) - what the 2017 paper does")
    show.matrix(np.stack([shares, p_raw, p_scaled]), rows=["chat: score/total", "softmax", "scaled softmax"],
                cols=words, decimals=3, title="Three ways to turn the same scores into %")

    show.step("Why scale? Long lists make huge scores")
    rng = np.random.default_rng(0)
    lines = []
    for d in [4, 64, 512]:
        q, k = rng.standard_normal((2000, d)), rng.standard_normal((2000, d))
        dots = (q * k).sum(1)
        lines.append(f"d = {d:>3}: typical size of a score = {dots.std():6.2f}   after / sqrt(d): {(dots / math.sqrt(d)).std():.2f}")
    show.calc(*lines)
    big = ops.softmax(np.array([22.6, 11.3, 0.0]))
    show.calc(f"softmax([22.6, 11.3, 0]) = {show.lst(big, 5)}   <- one word grabs ~100%, learning stalls",
              f"softmax([1.0, 0.5, 0.0]) = {show.lst(ops.softmax(np.array([1.0, 0.5, 0.0])), 3)}   <- after scaling: a healthy mix")

    show.step("Why the chat method cannot be used for real")
    S = (X @ story.W_Q) @ (X @ story.W_K).T
    show.calc(f"row 'of' scores = {show.lst(S[4], 0)}  -> total 0 -> division by zero!",
              f"softmax of row 'of' = {show.lst(ops.softmax(S[4]), 3)}  -> equal shares, no problem",
              "learned scores can be negative: -2 / total makes a negative 'share' - meaningless.")

    show.step("The full attention matrix (scaled softmax + 'no peeking ahead' mask)")
    M = ops.causal_mask(7)
    A = ops.softmax(S / math.sqrt(d_k) + M)
    show.matrix(A, rows=[f"{w} looks" for w in words], cols=words, decimals=2,
                title="Every row adds up to 1 (100%). The zeros top-right are future words, masked out.",
                highlight_rows=[6])
    show.check(np.allclose(A.sum(1), 1.0), "every row adds up to 100%")
    show.note("Chapters 7-13 continue with the chat's 40% / 60% so you can check every number by hand. "
              "Chapter 17 shows what happens to our hand-made tables with real softmax.", "chat")
