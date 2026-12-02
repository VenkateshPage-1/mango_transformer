"""Chapter 2 - Open the records book: roll numbers become meaning lists (embeddings)."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 2
TITLE = "Open the records book (embedding)"


def run():
    show.chapter(NUMBER, TITLE, "Miro note 2 - 'Input embedding: open the records book'")
    show.say("The records book is one big table. Row = page = roll number. Each page holds a "
             "meaning list: numbers that describe the word. In our story the list has 5 numbers: "
             "food, colour, question, object, stop.")
    show.note("In the chat the lists had 4 numbers. The 5th number, 'stop', is 0 for every chat "
              "word, so it changes none of the chat's maths. It only helps the model stop after "
              "writing 'yellow' (chapter 13).", "chat")

    show.step("The whole records book (11 pages)")
    show.matrix(story.E, rows=[f"{w} ({story.ROLL[w]})" for w in story.WORDS], cols=story.FEATURES,
                decimals=0, title="Records book E: one row per word, one column per feature")

    show.step("Swapping: each roll number is replaced by its page")
    words = split_words(story.QUESTION)
    rolls, X = story.lookup(words)
    show.calc(*[f"{w:>6}  roll {r:>4}  ->  page {r:>4}  ->  {show.lst(X[i], 0)}"
                for i, (w, r) in enumerate(zip(words, rolls))])
    show.matrix(X, rows=words, cols=story.FEATURES, decimals=0,
                title="X: the question as meaning lists (7 words x 5 numbers)", highlight_rows=[5])
    show.check(np.allclose(X[5], [9, 6, 0, 10, 0]), "mango's meaning list is [9, 6, 0, 10] (+ stop 0), as in the chat")
    show.note("A real records book is learned in training and has hundreds or thousands of "
              "columns per word with no names (GPT-2 small: 768 numbers per piece).", "real")

    show.step("Calculating with meaning: similar words have similar lists")
    show.say("Multiply-and-add two lists (a 'dot product'). Similar directions give big numbers.")
    names = ["yellow", "green", "blue", "mango", "What"]
    S = np.array([[story.PAGE[story.ROLL[a]] @ story.PAGE[story.ROLL[b]] for b in names] for a in names])
    show.matrix(S, rows=names, cols=names, decimals=0, title="Dot products between pages")
    show.say("yellow-green = 103 (very alike: both colours), yellow-What = 0 (nothing in common).")

    show.step("king - man + woman = queen (the 2-number example from our chat)")
    kq = {"king": np.array([9, 9]), "queen": np.array([9, 1]), "man": np.array([1, 9]), "woman": np.array([1, 1])}
    result = kq["king"] - kq["man"] + kq["woman"]
    show.calc("features: [royal, male]",
              "king [9, 9] - man [1, 9] = [8, 0]   (the 'male' part removed, 'royal' left)",
              f"[8, 0] + woman [1, 1] = {show.lst(result, 0)}",
              f"closest word: {min(kq, key=lambda k: np.linalg.norm(kq[k] - result))}")
