"""Chapter 3 - Seat numbers (positional encoding)."""

import math

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 3
TITLE = "Add seat numbers (positional encoding)"


def run():
    show.chapter(NUMBER, TITLE, "Miro note 3 + the 'Step 3 deep dive' board")
    words = split_words(story.QUESTION)

    show.step("What is a seat?")
    show.matrix([list(range(1, 8))], rows=["seat"], cols=words, decimals=0,
                title="A seat is just a word's position in the sentence")

    show.step("The seat list recipe (4 numbers, exactly as in the chat)")
    show.calc("1st number = sin(seat)        <- fast hand",
              "2nd number = cos(seat)        <- fast hand",
              "3rd number = sin(seat / 100)  <- slow hand",
              "4th number = cos(seat / 100)  <- slow hand")
    seats = [1, 4, 6]
    L = np.stack([ops.chat_seat_list(s) for s in seats])
    show.matrix(L, rows=[f"seat {s} ({words[s - 1]})" for s in seats],
                cols=["sin(s)", "cos(s)", "sin(s/100)", "cos(s/100)"], title="Seat lists")
    show.calc(f"seat 6: sin(6) = {math.sin(6):.4f}, cos(6) = {math.cos(6):.4f}, "
              f"sin(0.06) = {math.sin(0.06):.4f}, cos(0.06) = {math.cos(0.06):.4f}")
    show.check(np.allclose(np.round(L[2], 2), [-0.28, 0.96, 0.06, 1.00]),
               "seat 6 = [-0.28, 0.96, 0.06, 1.00], as on the Miro board")

    show.step("Adding the seat list to mango, number by number")
    mango = story.PAGE[story.ROLL["mango"]][:4]
    new = mango + L[2]
    show.matrix(np.stack([mango, L[2], new]), rows=["mango", "+ seat 6", "= new list"],
                cols=story.CHAT_FEATURES)
    show.check(np.allclose(np.round(new, 2), [8.72, 6.96, 0.06, 11.00]),
               "mango + seat 6 = [8.72, 6.96, 0.06, 11.00]")
    show.say("The seat numbers are small (between -1 and +1), so the list still clearly means "
             "mango, but now it carries an 'I am in seat 6' fingerprint.")

    show.step("The clock: a fast hand and a slow hand")
    rows = [1, 2, 6, 7, 45, 100]
    C = np.stack([ops.chat_seat_list(s) for s in rows])
    show.matrix(C, rows=[f"seat {s}" for s in rows],
                cols=["fast sin", "fast cos", "slow sin", "slow cos"], title="Fast hand vs slow hand")
    show.say("Seats 6 and 7: the fast hand moves a lot (-0.28 -> 0.66). Seats 1 and 45: the fast "
             "hands are almost the same (0.84, 0.54 vs 0.85, 0.53) because the fast hand goes "
             "round every 6.28 seats - but the slow hands differ (0.01, 1.00 vs 0.43, 0.90).")
    show.check(np.allclose(C[0, :2], C[4, :2], atol=0.02) and not np.allclose(C[0, 2:], C[4, 2:], atol=0.1),
               "seat 1 and seat 45: same fast hand, different slow hand")

    show.step("A 100-word question: the 6th word still gets the same seat list")
    long_P = np.stack([ops.chat_seat_list(s) for s in range(1, 101)])
    show.calc(f"7-word question,   seat 6  : {show.lst(L[2])}",
              f"100-word question, seat 6  : {show.lst(long_P[5])}",
              f"100-word question, seat 100: {show.lst(long_P[99])}")
    show.check(np.allclose(long_P[5], L[2]), "seat 6 does not depend on the sentence length")

    show.step("Why seats are needed: shuffle the words")
    shuffled = ["mango", "of", "color", "the", "is", "What", "?"]
    _, X1 = story.lookup(words)
    _, X2 = story.lookup(shuffled)
    P = ops.sinusoidal_positions(7, 5, start=1)
    show.matrix(P, rows=[f"seat {i + 1}" for i in range(7)], cols=[f"n{k + 1}" for k in range(5)],
                title="Seat lists for 5-number meaning lists (the general recipe, d = 5)")

    def last_out(X):
        return ops.attention(X, X, story.W_Q, story.W_K, story.W_V)["out"][-1]

    a, b = last_out(X1), last_out(X2)
    c, d = last_out(X1 + P), last_out(X2 + P)
    show.calc(f"original sentence : {' '.join(words)}",
              f"shuffled sentence : {' '.join(shuffled)}",
              "",
              "what '?' takes from attention, WITHOUT seats:",
              f"   original {show.lst(a)}",
              f"   shuffled {show.lst(b)}",
              "what '?' takes from attention, WITH seats:",
              f"   original {show.lst(c)}",
              f"   shuffled {show.lst(d)}")
    show.check(np.allclose(a, b), "without seats, the shuffled sentence looks exactly the same to '?'")
    show.check(not np.allclose(c, d), "with seats, the two sentences are different")
    show.note("To keep the numbers readable, chapters 4-14 follow the chat and leave the seats "
              "out. The trained model in Part B uses them for real.", "chat")
