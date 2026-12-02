"""Chapter 8 - Several heads at once, then concat and linear."""

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 8
TITLE = "Multi-head attention (concat + linear)"


def run():
    show.chapter(NUMBER, TITLE, "Course lesson 33 + your slide with Linear / Attention / Concat / Linear")
    words = split_words(story.QUESTION)
    _, X = story.lookup(words)
    mask = ops.causal_mask(7)

    show.say("One head = stages 1-4 once. Multi-head = several heads at the same time, each "
             "with its OWN Query table, so each searches for something different.")

    show.step("Head 1: 'who is about food or colour?' (the table from chapter 4)")
    h1 = ops.attention(X, X, story.W_Q, story.W_K, story.W_V, mask=mask, share="chat")
    show.bars(words, h1["A"][6], title="Head 1: ? listens to")
    show.calc(f"head 1 gives ? : {show.lst(h1['taken'][6])}")

    show.step("Head 2: 'who are the question words?'")
    show.matrix(story.W_Q2, rows=[f"if about {f}" for f in story.FEATURES],
                cols=[f"search {f}" for f in story.FEATURES], decimals=3,
                title="W_Q2: only question words search, and only for other question words")
    h2 = ops.attention(X, X, story.W_Q2, story.W_K, story.W_V, mask=mask, share="chat")
    show.calc(f"? search list (head 2) = {show.lst((X @ story.W_Q2)[6])}",
              f"scores = {show.lst(h2['scores'][6], 0)}   total = {h2['scores'][6].sum():.0f}")
    show.bars(words, h2["A"][6], title="Head 2: ? listens to")
    show.calc(f"head 2 gives ? : {show.lst(h2['taken'][6])}")
    show.note("In the chat I used [0, 0, 10, 0] as a stand-in for head 2. The real result of this "
              "table is [0, 0.43, 8.30, 0.09]: mostly 'this is a question'.", "chat")

    show.step("Concat: join the heads side by side")
    concat = np.concatenate([h1["taken"], h2["taken"]], axis=1)
    cols = [f"h1 {f}" for f in story.FEATURES] + [f"h2 {f}" for f in story.FEATURES]
    show.matrix(concat[6:7], rows=["?"], cols=cols, title="? after concat: 10 numbers")

    show.step("Linear (W_O): mix the 10 numbers back down to 5")
    Wo_story = np.vstack([np.eye(5), np.zeros((5, 5))])
    Wo_mix = np.vstack([0.9 * np.eye(5), 0.1 * np.eye(5)])
    show.matrix(Wo_mix, rows=cols, cols=story.FEATURES, decimals=1,
                title="A mixing W_O: 90% of head 1 + 10% of head 2")
    show.calc(f"with the mixing W_O : {show.lst(concat[6] @ Wo_mix)}",
              f"with a 'head 1 only' W_O : {show.lst(concat[6] @ Wo_story)}")
    show.say("The story continues with 'head 1 only', so the numbers stay the chat's. A real "
             "model learns W_O and blends what every head found.")
    mh = ops.multi_head(X, X, [(story.W_Q, story.W_K, story.W_V), (story.W_Q2, story.W_K, story.W_V)],
                        Wo_story, mask=mask, share="chat")
    show.check(np.allclose(mh["out"][6], h1["taken"][6]), "multi-head with 'head 1 only' W_O = head 1's result")
    show.note("The original paper used 8 heads of 64 numbers each (8 x 64 = 512). GPT-3 uses 96 heads.", "real")
