"""Chapter 5 - Match every search list against every label (dot products)."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 5
TITLE = "Match scores (dot product, Q x K)"


def run():
    show.chapter(NUMBER, TITLE, "Stage 2 of attention - course lessons 29-30 (alignment with dot product)")
    words = split_words(story.QUESTION)
    _, X = story.lookup(words)
    Q, K = X @ story.W_Q, X @ story.W_K

    show.step("One match score, by hand")
    show.calc("? search list [1, 1, 0, 0, 0]   vs   mango label [9, 6, 0, 10, 0]",
              "multiply the same positions, then add:",
              "1x9 + 1x6 + 0x0 + 0x10 + 0x0 = 9 + 6 = 15")

    show.step("?'s score against every word")
    s = Q[6] @ K.T
    show.calc(*[f"? . {w:>5} = {show.lst(Q[6], 0)} . {show.lst(K[i], 0)} = {s[i]:.0f}"
                for i, w in enumerate(words)])
    show.check(np.allclose(s, [0, 0, 0, 10, 0, 15, 0]), "scores: color 10, mango 15, others 0 (as in the chat)")

    show.step("All scores at once: Q @ K-transposed")
    S = Q @ K.T
    show.matrix(S, rows=[f"{w} looks" for w in words], cols=words,
                title="Score matrix: row = the word that is searching, column = the word being matched",
                highlight_rows=[6], highlight_cells=[(6, 3), (6, 5)])
    show.say("Row '?' is our row. Each row is a different word asking its own question. "
             "Row 'of' is all zeros: its search list is empty, it is not looking for anything.")
    show.note("'Alignment' in your course = how well two words line up = this score. In translation "
              "it lines up 'apples' with 'सेब'.", "real")
