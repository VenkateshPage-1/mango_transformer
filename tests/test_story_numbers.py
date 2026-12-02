"""Checks that the story model reproduces every number we used in the chat and on the Miro board."""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mango import ops, story  # noqa: E402
from mango.tokenizer import split_words  # noqa: E402


def run():
    checks = []

    def ok(cond, msg):
        checks.append(bool(cond))
        print(f"  {'ok ' if cond else 'BAD'} {msg}")

    words = split_words(story.QUESTION)
    ok(words == ["What", "is", "the", "color", "of", "mango", "?"], "pieces")
    ok([story.ROLL[w] for w in words] == [2061, 374, 279, 1933, 315, 4973, 30], "roll numbers")
    tr = story.layer(words, share="chat", round_taken=True)
    att = tr["att"]
    ok(np.allclose(att["Q"][-1][:4], [1, 1, 0, 0]), "? search list [1, 1, 0, 0]")
    ok(np.allclose(att["scores"][-1], [0, 0, 0, 10, 0, 15, 0]), "scores color 10, mango 15")
    ok(np.allclose(att["A"][-1], [0, 0, 0, 0.4, 0, 0.6, 0]), "shares 40% / 60%")
    ok(np.allclose(att["taken"][-1][:4], [5.4, 7.6, 0.4, 6.8]), "taken [5.4, 7.6, 0.4, 6.8]")
    ok(np.allclose(tr["new"][-1][:4], [5, 8, 9, 7]), "new ? [5, 8, 9, 7]")
    ok(np.allclose(tr["ff"]["pre"][-1], [1.0, -0.6]), "detectors 1.0 and -0.6")
    ok(np.allclose(tr["last_poster"][:4], [2, 10, 0, 0]), "poster [2, 10, 0, 0]")
    L = dict(zip(story.WORDS, tr["logits"]))
    ok(np.allclose([L["yellow"], L["green"], L["blue"], L["mango"]], [106, 102, 100, 78]), "logits 106/102/100/78")
    ok(round(100 * tr["probs"][story.WORDS.index("yellow")]) == 98, "yellow ~98%")
    final, _ = story.generate(words)
    ok(final[-2:] == ["yellow", "[stop]"], "loop: yellow then [stop]")
    s6 = ops.chat_seat_list(6)
    ok(np.allclose(np.round(s6, 2), [-0.28, 0.96, 0.06, 1.00]), "seat 6 list")
    ok(np.allclose(np.round(ops.chat_seat_list(100), 2), [-0.51, 0.86, 0.84, 0.54]), "seat 100 list")
    ok(np.allclose(np.round(story.PAGE[4973][:4] + s6, 2), [8.72, 6.96, 0.06, 11.00]), "mango + seat 6")
    ok(np.allclose(ops.sinusoidal_positions(7, 4, start=1)[5], s6), "general recipe with d=4 = chat recipe")
    p = ops.softmax(np.array([106.0, 102, 100, 78, 0]))
    ok(np.allclose(np.round(100 * p, 1), [98.0, 1.8, 0.2, 0.0, 0.0]), "softmax 98 / 1.8 / 0.2")
    p2 = ops.softmax(np.array([106.0, 102, 100]) / 2)
    ok(np.allclose(np.round(100 * p2), [84, 11, 4]), "temperature 2: 84 / 11 / 4")
    ok(abs(story.W_Q[2, 0] * 9 - 1) < 1e-12 and math.isclose(story.W_Q[2, 1] * 9, 1.0), "W_Q question row x 9 = 1")
    return all(checks)


if __name__ == "__main__":
    good = run()
    print("story numbers match the chat" if good else "SOME STORY NUMBERS DO NOT MATCH")
    sys.exit(0 if good else 1)
