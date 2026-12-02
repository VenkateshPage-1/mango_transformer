"""Chapter 11 - Score every word in the records book (the Linear layer -> logits)."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 11
TITLE = "Score every word: the Linear layer and logits"


def run():
    show.chapter(NUMBER, TITLE, "Stage 7 - Miro step 18 'Linear: score every word in the records book'")
    words = split_words(story.QUESTION)
    tr = story.layer(words, share="chat", round_taken=True)
    poster = tr["last_poster"]

    show.say("The wanted poster is compared with EVERY page of the records book, using the "
             "same multiply-and-add match test. One score per word in the book. These raw "
             "scores are called logits.")
    show.step("One logit by hand")
    show.calc("poster [2, 10, 0, 0, 0] vs yellow [3, 10, 0, 0, 0]",
              "2x3 + 10x10 + 0x0 + 0x0 + 0x0 = 6 + 100 = 106")

    show.step("All logits at once: logits = E @ poster")
    lines = [f"{w:>7}: {show.lst(story.E[i], 0)} . {show.lst(poster, 0)} = {tr['logits'][i]:6.1f}"
             for i, w in enumerate(story.WORDS)]
    show.calc(*lines)
    order = np.argsort(-tr["logits"])
    show.matrix(tr["logits"][order][None, :], rows=["logit"], cols=[story.WORDS[i] for i in order],
                decimals=1, title="Logits, biggest first")
    L = dict(zip(story.WORDS, tr["logits"]))
    show.check(np.allclose([L["yellow"], L["green"], L["blue"], L["mango"], L["What"]], [106, 102, 100, 78, 0]),
               "logits: yellow 106, green 102, blue 100, mango 78, What 0 (as in the chat)")
    show.say("'color' also scores 100: its meaning list is colour-heavy too. Our tiny 5-number "
             "lists cannot tell 'a colour' from 'the word colour'. With hundreds of numbers, real "
             "models can.")
    show.note("Using the records book itself to score the answer is called 'weight tying' "
              "(GPT-2 does this). Other models use a separate output table of the same size.", "real")
    show.note("Real models score every piece they know: about 30,000 for BERT, 50,257 for GPT-2, "
              "every round.", "real")
