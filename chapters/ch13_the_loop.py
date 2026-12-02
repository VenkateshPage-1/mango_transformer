"""Chapter 13 - The loop: add the picked word, run again, until [stop]."""

import numpy as np

from mango import show, story
from mango.tokenizer import split_words

NUMBER = 13
TITLE = "The loop: one word per round until [stop]"


def run():
    show.chapter(NUMBER, TITLE, "Miro note 21 + the dashed 'next round' arrow")
    words = split_words(story.QUESTION)
    final, rounds = story.generate(words)

    show.say("One pass through the model gives ONE word. To write more, the model adds that "
             "word to the sentence and runs again. This is called autoregressive generation.")
    for r, tr in enumerate(rounds, start=1):
        show.step(f"Round {r}: last word = '{tr['words'][-1]}'")
        show.calc(f"sentence so far : {' '.join(tr['words'])}",
                  f"last word attends: " + ", ".join(f"{w} {100 * a:.0f}%" for w, a in zip(tr["words"], tr["att"]["A"][-1]) if a > 0.005),
                  f"after attention : {show.lst(tr['new'][-1])}",
                  f"detectors       : det1 {tr['ff']['hidden'][-1][0]:.2f}, det2 {tr['ff']['hidden'][-1][1]:.2f}",
                  f"wanted poster   : {show.lst(tr['last_poster'])}")
        order = np.argsort(-tr["logits"])[:4]
        show.bars([story.WORDS[i] for i in order], tr["probs"][order], title=f"Round {r} output probabilities")
        show.calc(f"picked: '{tr['pick']}'")

    show.step("Why round 2 says [stop]")
    tr2 = rounds[1]
    show.say("In round 2 the last word is 'yellow'. Its detector 2 ('am I a colour word?') "
             f"fires ({tr2['ff']['hidden'][-1][1]:.2f}) and writes its message [0, -25, 0, 0, +20]: "
             "less colour, much more 'stop'. The poster now matches the [stop] page best.")
    show.check(final == words + ["yellow", "[stop]"], "final sentence: ... mango ? yellow [stop]")
    show.calc(f"answer shown to you: {' '.join(w for w in final[len(words):] if w != '[stop]')}")
    show.note("A 500-word answer takes about 650-700 rounds (pieces, not words). Each round is one "
              "full trip up the tower. That's why replies appear word by word.", "chat")
