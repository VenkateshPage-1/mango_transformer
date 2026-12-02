"""Chapter 4 - Every word makes a search list (Q), a label (K) and a content list (V)."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 4
TITLE = "Search list, label, content (Query, Key, Value)"


def run():
    show.chapter(NUMBER, TITLE, "Stage 1 of attention - the three 'Linear' boxes under Attention")
    words = split_words(story.QUESTION)
    _, X = story.lookup(words)

    show.say("Each word makes three lists from its meaning list, using three tables learned in "
             "training:\n\n"
             "Query (search list): what am I looking for?\n"
             "Key (label): what do I contain? Other words' searches are matched against it.\n"
             "Value (content): what do I give if someone pays attention to me?")
    show.note("YouTube analogy: Query = what you type, Keys = video titles, Values = the videos you watch.", "chat")

    show.step("The Query table W_Q (made by hand here, learned in a real model)")
    show.matrix(story.W_Q, rows=[f"if about {f}" for f in story.FEATURES],
                cols=[f"search {f}" for f in story.FEATURES], decimals=3,
                title="W_Q: 'if my list has this topic, search for that topic'")

    show.step("How '?' gets its search list [1, 1, 0, 0]")
    q = X[6]
    show.calc("? meaning list = [0, 0, 9, 0, 0]  (food 0, colour 0, question 9, object 0, stop 0)",
              "rule: multiply each number by its row of W_Q, then add the rows",
              "  0 x food row     = [0, 0, 0, 0, 0]",
              "  0 x colour row   = [0, 0, 0, 0, 0]",
              "  9 x question row = 9 x [0.111, 0.111, 0, 0, 0] = [1, 1, 0, 0, 0]",
              "  0 x object row   = [0, 0, 0, 0, 0]",
              f"  ? search list    = {show.lst(q @ story.W_Q)}")
    show.check(np.allclose(q @ story.W_Q, [1, 1, 0, 0, 0]), "?'s search list is [1, 1, 0, 0]: 'who is about food or colour?'")

    show.step("The same table gives every word its own search list")
    Q = X @ story.W_Q
    show.matrix(Q, rows=words, cols=[f"search {f}" for f in story.FEATURES],
                title="Q = X @ W_Q (one search list per word)", highlight_rows=[6])
    show.check(np.allclose(Q[5], [0.6, 1.9, 0, 0.6, 0]), "mango searches [0.6, 1.9, 0, 0.6]: mostly for colour")

    show.step("Labels and contents")
    show.say("To keep the chat's numbers, the Key and Value tables are 'identity' tables: the label "
             "and the content of each word are simply its meaning list.")
    show.matrix(story.W_K, rows=story.FEATURES, cols=story.FEATURES, decimals=0, title="W_K = W_V = identity")
    show.matrix(X @ story.W_K, rows=words, cols=story.FEATURES, decimals=0, title="K = X @ W_K (labels)")
    show.note("In a real model W_K and W_V are full learned tables, so label and content differ from "
              "the meaning list. Part B shows real learned Q, K and V.", "real")
