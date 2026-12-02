"""Chapter 14 - The KV cache: don't redo the old words every round."""

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 14
TITLE = "The KV cache"


def run():
    show.chapter(NUMBER, TITLE, "Why 700 rounds still take only seconds")
    words = split_words(story.QUESTION) + ["yellow"]
    _, X = story.lookup(words)

    show.say("In round 2 the old words have not changed, so their labels (K) and contents (V) "
             "have not changed either. Save them after round 1 and, in round 2, only compute "
             "Q, K and V for the NEW word.")

    show.step("Without a cache: recompute everything for all 8 words")
    full = ops.attention(X, X, story.W_Q, story.W_K, story.W_V, mask=ops.causal_mask(8), share="chat")
    row_full = full["taken"][-1]

    show.step("With a cache: 7 old K and V rows saved, 1 new row computed")
    K_cache = X[:7] @ story.W_K
    V_cache = X[:7] @ story.W_V
    x_new = X[7]
    q, k, v = x_new @ story.W_Q, x_new @ story.W_K, x_new @ story.W_V
    K = np.vstack([K_cache, k])
    V = np.vstack([V_cache, v])
    scores = K @ q
    A = ops.simple_shares(scores)
    row_cached = A @ V
    show.matrix(K, rows=[f"{w} (cached)" for w in words[:7]] + ["yellow (new)"], cols=story.FEATURES,
                decimals=0, title="K: 7 rows from the cache + 1 new row")
    show.calc(f"yellow's search list q = {show.lst(q)}",
              f"scores = K @ q = {show.lst(scores)}",
              f"taken with cache    = {show.lst(row_cached)}",
              f"taken without cache = {show.lst(row_full)}")
    show.check(np.allclose(row_cached, row_full), "same result with and without the cache")

    show.step("How much work is saved?")
    d, T = 5, 8
    without = 3 * T * d * d + T * T * d * 2
    with_cache = 3 * d * d + T * d * 2
    show.calc(f"multiplications without cache (8 words): about {without}",
              f"multiplications with cache    (1 word) : about {with_cache}",
              f"saved: {100 * (1 - with_cache / without):.0f}%  - and it grows with every round")
    show.note("The cache costs memory: every layer keeps K and V for every piece so far. That's a "
              "big part of why long conversations need lots of GPU memory.", "real")
