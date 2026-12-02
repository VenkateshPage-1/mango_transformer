"""Chapter 16 - Other position recipes: learned seat lists, RoPE (rotation), ALiBi (distance penalty)."""

import numpy as np

from mango import ops, show

NUMBER = 16
TITLE = "Other seat-number recipes: learned, RoPE, ALiBi"


def run():
    show.chapter(NUMBER, TITLE, "The 'Recipes in other models' panel of the Step 3 deep dive")

    show.step("1. Learned seat lists (BERT, GPT-2)")
    rng = np.random.default_rng(3)
    learned = rng.standard_normal((6, 4)) * 0.1
    show.matrix(learned, rows=[f"seat {i + 1}" for i in range(6)], cols=["n1", "n2", "n3", "n4"],
                title="A second records book: one page per seat (random now, learned in training)")
    show.say("Simple and flexible, but a book with 512 pages has no page 513: BERT cannot read "
             "beyond 512 pieces.")

    show.step("2. Rotation (RoPE: Llama, Qwen, Mistral)")
    show.say("Nothing is added. The search list and the label are TURNED like clock hands by an "
             "angle that depends on the seat. When two turned lists are matched, only the "
             "DIFFERENCE in their turns matters - so the score depends on how far apart the words "
             "are, not on their exact seats.")
    q = np.array([1.0, 0.5, 0.2, 0.8])
    k = np.array([0.6, 0.9, 0.4, 0.1])
    pairs = [(5, 3), (10, 8), (50, 48), (5, 1)]
    lines = []
    scores = []
    for qs, ks in pairs:
        s = ops.rope_rotate(q, qs) @ ops.rope_rotate(k, ks)
        scores.append(s)
        lines.append(f"search list at seat {qs:>2}, label at seat {ks:>2} (distance {qs - ks}): score = {s:.4f}")
    show.calc(f"q = {show.lst(q, 1)},  k = {show.lst(k, 1)},  plain score q.k = {q @ k:.4f}", *lines)
    show.check(np.allclose(scores[0], scores[1]) and np.allclose(scores[1], scores[2]),
               "same distance (2) -> same score, wherever the words sit")
    show.check(not np.allclose(scores[0], scores[3]), "different distance (4) -> different score")

    show.step("3. Distance penalty (ALiBi: BLOOM, MPT)")
    B = ops.alibi_bias(6, slope=0.5)
    show.matrix(B, rows=[f"seat {i + 1} looks" for i in range(6)], cols=[f"seat {i + 1}" for i in range(6)],
                decimals=1, title="Added to the scores: -0.5 per seat of distance (and -inf for the future)")
    scores = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    show.bars([f"seat {i + 1}" for i in range(6)], ops.softmax(scores + B[5]),
              title="Seat 6 looking at six equally good matches: nearer words win")
    show.note("The latest closed models (including Claude) don't publish their exact method. All of "
              "these solve the same problem: keep the word order.", "chat")
