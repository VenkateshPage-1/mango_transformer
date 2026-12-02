"""Chapter 10 - Feed forward: detectors fire, messages are written."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 10
TITLE = "Feed forward (detectors, ReLU, messages)"


def run():
    show.chapter(NUMBER, TITLE, "Stage 6 - 'decide what the answer looks like' (Miro steps 6 and 16)")
    words = split_words(story.QUESTION)
    tr = story.layer(words, share="chat", round_taken=True)
    x = tr["new"][6]

    show.say("Attention lets words share information. Feed forward lets each word THINK on its "
             "own: a set of detectors checks its list, and every detector that fires writes "
             "its message. Each word goes through the same detectors separately.")

    show.step("Table 1: the detectors (W1 and thresholds b1)")
    show.matrix(story.W1, rows=story.FEATURES, cols=story.DETECTORS, decimals=2,
                title="W1: how much each feature counts for each detector")
    show.calc(f"thresholds b1 = {show.lst(story.B1, 1)}")

    show.step("A. Each detector checks ?'s list [5, 8, 9, 7, 0]")
    pre = tr["ff"]["pre"][6]
    show.calc("det1: 5x0 + 8x0.1 + 9x0.1 + 7x0 + 0x0 - 0.7 = 0.8 + 0.9 - 0.7 = " + f"{pre[0]:.2f}",
              "det2: 5x0 + 8x0.1 + 9x(-0.1) + 7x0 + 0x0 - 0.5 = 0.8 - 0.9 - 0.5 = " + f"{pre[1]:.2f}")

    show.step("B. Keep only positive results (ReLU): did the detector fire?")
    hidden = tr["ff"]["hidden"][6]
    show.calc(f"det1 = max(0, {pre[0]:.2f}) = {hidden[0]:.2f}   fired",
              f"det2 = max(0, {pre[1]:.2f}) = {hidden[1]:.2f}   did not fire")

    show.step("Table 2: the messages (W2)")
    show.matrix(story.W2, rows=story.DETECTORS, cols=story.FEATURES, decimals=0,
                title="W2: what each detector writes when it fires")

    show.step("C. Fired detectors write their messages")
    changes = tr["ff"]["out"][6]
    show.calc(f"changes = 1.0 x {show.lst(story.W2[0], 0)} + 0 x {show.lst(story.W2[1], 0)} = {show.lst(changes, 0)}")

    show.step("D. Add the changes (the next 'Add and norm' box)")
    poster = tr["last_poster"]
    show.matrix(np.stack([x, changes, poster]), rows=["? before", "+ changes", "= wanted poster"],
                cols=story.FEATURES, decimals=0)
    show.check(np.allclose(poster[:4], [2, 10, 0, 0]), "wanted poster = [2, 10, 0, 0]: 'a colour word, a little linked to food'")
    show.say("Nobody wrote the rule 'a question about colour needs a colour word' as a sentence. "
             "It lives in these two tables: a detector plus its message works like a learned rule.")
    show.note("Real models have thousands of detectors per layer (the 2017 paper: 2,048; GPT-3: "
              "49,152), and many fire a little at the same time.", "real")
