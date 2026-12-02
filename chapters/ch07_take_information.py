"""Chapter 7 - Take information: mix the contents (V) by the attention %."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 7
TITLE = "Take information (attention % x Value)"


def run():
    show.chapter(NUMBER, TITLE, "Stage 4 of attention")
    words = split_words(story.QUESTION)
    tr = story.layer(words, share="chat", round_taken=False)
    att = tr["att"]
    V = att["V"]

    show.step("? takes 40% of color's content and 60% of mango's content")
    t40 = 0.4 * V[3]
    t60 = 0.6 * V[5]
    show.matrix(np.stack([t40, t60, t40 + t60]),
                rows=["40% of color", "60% of mango", "= taken"], cols=story.FEATURES,
                title="Mixing the contents")
    show.calc("40% of color [0, 10, 1, 2] = [0, 4, 0.4, 0.8]",
              "60% of mango [9, 6, 0, 10] = [5.4, 3.6, 0, 6]",
              "add them                  = [5.4, 7.6, 0.4, 6.8]",
              "rounded (as in the chat)  = [5, 8, 0, 7]")
    show.check(np.allclose(att["taken"][-1][:4], [5.4, 7.6, 0.4, 6.8]), "taken = [5.4, 7.6, 0.4, 6.8]")

    show.step("For every word at once: A @ V")
    show.matrix(att["A"], rows=words, cols=words, title="A (attention %, chat method, no peeking ahead)",
                highlight_rows=[6])
    show.matrix(att["taken"], rows=words, cols=story.FEATURES,
                title="taken = A @ V : what each word borrowed", highlight_rows=[6])
    show.say("Row 'color' can only look at What, is, the and itself: 'no peeking ahead' hides "
             "the words after it, so it cannot see mango. Only the LAST word, '?', can see the "
             "whole question - which is why a GPT-style model makes its answer at the last word. "
             "(In BERT, with no mask, 'color' would find mango: see chapter 15.) Rows What, is, "
             "the and of borrowed nothing: no word before them matches their search (or they "
             "search for nothing), and with the chat method zero matches give nothing.")
    show.note("Without attention, '?' would know nothing about mango. This one multiplication is "
              "where the sentence's words share their meaning.", "chat")
