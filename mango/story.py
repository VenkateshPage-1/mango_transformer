"""
story.py - the hand-made "mango" Transformer from our chat.

Every number in this file was chosen by hand so that you can follow the
maths with a calculator, and so that it reproduces the numbers we used in the
chat and on the Miro board:

    ?'s search list  = [1, 1, 0, 0]          (chat: "who here is about food or colour?")
    match scores     = color 10, mango 15
    attention %      = color 40%, mango 60%  (chat method: score / total)
    taken            = [5.4, 7.6, 0.4, 6.8]  -> rounded [5, 8, 0, 7]
    new ?            = [5, 8, 9, 7]
    wanted poster    = [2, 10, 0, 0]
    logits           = yellow 106, green 102, blue 100, mango 78
    answer           = yellow, then [stop]

One addition compared with the chat: meaning lists here have a 5th number,
"stop". It is 0 for every word we used in the chat (so none of the chat
numbers change - a 0 adds nothing to a multiply-and-add). It only exists so
the model can decide to stop after writing "yellow".
"""

import numpy as np

from . import ops

FEATURES = ["food", "colour", "question", "object", "stop"]
CHAT_FEATURES = FEATURES[:4]

# The records book: (word, roll number, meaning list)
# Roll numbers are the made-up page numbers we used in the chat.
BOOK = [
    ("What",   2061, [0, 0, 10, 0, 0]),
    ("is",      374, [0, 0, 3, 0, 0]),
    ("the",     279, [0, 0, 0, 1, 0]),
    ("color",  1933, [0, 10, 1, 2, 0]),
    ("of",      315, [0, 0, 0, 0, 0]),
    ("mango",  4973, [9, 6, 0, 10, 0]),
    ("?",        30, [0, 0, 9, 0, 0]),
    ("yellow", 8821, [3, 10, 0, 0, 0]),
    ("green",  6237, [1, 10, 0, 0, 0]),
    ("blue",   3712, [0, 10, 0, 0, 0]),
    ("[stop]",    2, [0, 0, 0, 0, 10]),
]

WORDS = [w for w, _, _ in BOOK]
ROLL = {w: r for w, r, _ in BOOK}                    # word -> roll number
WORD_OF_ROLL = {r: w for w, r, _ in BOOK}            # roll number -> word
PAGE = {r: np.array(v, dtype=float) for _, r, v in BOOK}   # roll number -> meaning list
E = np.array([v for _, _, v in BOOK], dtype=float)  # the whole book as a matrix (11 x 5)

QUESTION = "What is the color of mango?"

# ----------------------------------------------------------------------------
# The learned tables (made by hand here; a real model learns them in training)
# ----------------------------------------------------------------------------

# Query table: row = "if my meaning list has this topic", column = "search for this topic"
W_Q = np.array([
    #  food   colour question object stop
    [0.0,   0.1,   0.0,    0.0,   0.0],   # food words search a little for colour
    [0.1,   0.0,   0.0,    0.1,   0.0],   # colour words search for food and objects
    [1 / 9, 1 / 9, 0.0,    0.0,   0.0],   # question words search for food and colour
    [0.0,   0.1,   0.0,    0.0,   0.0],   # objects search a little for colour
    [0.0,   0.0,   0.0,    0.0,   0.0],   # stop: searches for nothing
])
W_K = np.eye(5)   # label   = the meaning list itself (kept simple, as in the chat)
W_V = np.eye(5)   # content = the meaning list itself

# A second head that looks for question words (used in the multi-head chapter)
W_Q2 = np.zeros((5, 5))
W_Q2[2, 2] = 1 / 9

# Feed forward: 2 detectors, each with a message
W1 = np.array([
    # det1  det2
    [0.0,  0.0],    # food
    [0.1,  0.1],    # colour
    [0.1, -0.1],    # question
    [0.0,  0.0],    # object
    [0.0,  0.0],    # stop
])
B1 = np.array([-0.7, -0.5])          # thresholds (written as negative numbers)
W2 = np.array([
    # food colour question object stop
    [-3.0,  2.0, -9.0, -7.0,  0.0],  # det1 "question about colour": the answer must be a colour
    [0.0, -25.0,  0.0,  0.0, 20.0],  # det2 "I am a colour word": time to stop
])
B2 = np.zeros(5)

DETECTORS = ["det1: question about colour?", "det2: am I a colour word?"]


def lookup(words):
    """Step 1-2: words -> roll numbers -> pages of the records book (T x 5)."""
    rolls = [ROLL[w] for w in words]
    X = np.stack([PAGE[r] for r in rolls])
    return rolls, X


def logits_for(poster):
    """Compare the wanted poster with EVERY page of the records book."""
    return E @ poster


def layer(words, share="chat", round_taken=False, use_positions=False, heads=None):
    """Run the hand-made one-layer Transformer and return every in-between number.

    The decision is made at the LAST word (the blank comes right after it).
    """
    rolls, X = lookup(words)
    T = len(words)
    P = ops.sinusoidal_positions(T, 5, start=1) if use_positions else np.zeros((T, 5))
    Xp = X + P
    mask = ops.causal_mask(T)
    att = ops.attention(Xp, Xp, W_Q, W_K, W_V, mask=mask, share=share, scale=True,
                        round_taken=round_taken)
    taken = att["out"]
    new = Xp + taken                                   # add (residual)
    ff = ops.feed_forward(new, W1, B1, W2, B2)
    poster = new + ff["out"]                           # add again
    last_poster = poster[-1]
    logits = logits_for(last_poster)
    probs = ops.softmax(logits)
    return {"words": list(words), "rolls": rolls, "X": X, "P": P, "Xp": Xp, "att": att,
            "taken": taken, "new": new, "ff": ff, "poster": poster,
            "last_poster": last_poster, "logits": logits, "probs": probs,
            "pick": WORDS[int(np.argmax(logits))]}


def generate(question_words, share="chat", max_rounds=5):
    """The loop: pick a word, add it to the sentence, run again, until [stop]."""
    words = list(question_words)
    rounds = []
    for r in range(max_rounds):
        # the chat rounded "taken" in round 1 only; later rounds use exact numbers
        tr = layer(words, share=share, round_taken=(r == 0))
        rounds.append(tr)
        words.append(tr["pick"])
        if tr["pick"] == "[stop]":
            break
    return words, rounds
