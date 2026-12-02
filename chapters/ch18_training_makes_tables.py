"""Chapter 18 - Watch training make the story's tables: the search list and the detectors."""

import numpy as np

from mango import ops, show, story
from mango import story_training as st

NUMBER = 18
TITLE = "Watch training make the tables: the search list and the detectors"

FEAT = story.FEATURES
SEARCH = [f"search {f}" for f in FEAT]


def _attention_row(att):
    return {w: a for w, a in zip(st.WORDS, att)}


def _experiment_1():
    show.step("Experiment 1: only the Query table learns (25 numbers)")
    show.say("Everything is exactly the story model from chapters 4-13, with two changes: "
             "attention uses the REAL recipe (scores / square root of d, then softmax), and the "
             "Query table W_Q starts as random numbers. Nothing else may change. Training has to "
             "find a W_Q that makes the model say 'yellow' after '?', and '[stop]' after 'yellow'.")
    start, final, hist = st.train_query_table(seed=0)
    h0, hN = hist[0], hist[-1]

    show.matrix(start, rows=[f"if about {f}" for f in FEAT], cols=SEARCH, decimals=2,
                title="W_Q at step 0: random numbers")
    show.say("'?' has the meaning list [0, 0, 9, 0, 0]: only its 'question' number is not zero. "
             "So ?'s search list is simply 9 x the 'question' row of W_Q. That one row decides "
             "where '?' looks.")
    show.calc(f"? search list at step 0 = 9 x {show.lst(start[2])} = {show.lst(h0['search_q'])}")
    show.bars(st.WORDS, h0["att_q"], title="Step 0: '?' listens to (random W_Q)")
    order = np.argsort(-h0["probs_q"])[:3]
    show.calc("step 0 guess after '?': " + ", ".join(
        f"{story.WORDS[i]} {100 * h0['probs_q'][i]:.1f}%" for i in order) + "   <- wrong",
              f"loss = {h0['loss']:.2f}  (big, because the right answer got almost no chance)")

    show.say("backward() now says, for every number in W_Q, which way it should move. Here is the "
             "gradient of the 'question' row at step 0. A NEGATIVE gradient means 'move this number "
             "UP to lower the loss'.")
    show.matrix(h0["grad_row"], rows=["gradient"], cols=SEARCH, decimals=2,
                title="Gradient of W_Q's 'question' row at step 0")
    biggest = FEAT[int(np.argmin(h0["grad_row"]))]
    show.calc(f"biggest push: 'search {biggest}' should go UP a lot -> '?' should look for {biggest} words")

    rows, M = [], []
    for h in hist:
        rows.append(f"step {h['step']}")
        M.append([h["loss"], *h["search_q"], 100 * h["att_q"][3], 100 * h["att_q"][5],
                  100 * h["probs_q"][story.WORDS.index("yellow")]])
    show.matrix(np.array(M), rows=rows,
                cols=["loss", *[f"? {f}" for f in FEAT], "color %", "mango %", "yellow %"],
                decimals=2, title="Training progress: '?' search list, where it looks, what it answers")
    show.bars(st.WORDS, hN["att_q"], title=f"Step {hN['step']}: '?' listens to (learned W_Q)")

    changed = np.abs(final - start).max(axis=1)
    show.matrix(final, rows=[f"if about {f}" for f in FEAT], cols=SEARCH, decimals=2,
                title=f"W_Q after {hN['step']} steps", highlight_rows=[int(np.argmax(changed))])
    show.calc("how much each row changed: " + ", ".join(f"{f} {c:.2f}" for f, c in zip(FEAT, changed)))
    show.say("Only the 'question' row changed. The other rows decide the search lists of the other "
             "words, and those were already good enough: after 'yellow' the model said [stop] from "
             "the very first step, so their gradients were zero.")

    show.step("Learned vs hand-made: different numbers, same job")
    show.matrix(np.stack([[1, 1, 0, 0, 0], hN["search_q"]]), rows=["hand-made (chat)", "learned"],
                cols=SEARCH, decimals=2, title="'?' search list")
    show.say("Training did NOT find my [1, 1, 0, 0]. It found its own answer: search for colour "
             "(+1.59), and search strongly AWAY from question words (-4.96), so 'What' and '?' "
             "get almost nothing. With softmax, a big negative score is as good as 'ignore this "
             "word'. Many different tables do the job; training finds one of them.")
    show.calc(f"'?' listens: color {100 * hN['att_q'][3]:.0f}%, mango {100 * hN['att_q'][5]:.0f}%   "
              "(chat: color 40%, mango 60%)")
    order = np.argsort(-hN["probs_q"])[:3]
    show.calc("after '?'     : " + ", ".join(f"{story.WORDS[i]} {100 * hN['probs_q'][i]:.1f}%" for i in order),
              f"after 'yellow': {hN['pick_y']} {100 * hN['probs_y'].max():.1f}%")
    show.check(hN["pick_q"] == "yellow" and hN["pick_y"] == "[stop]",
               "the learned search list makes the model answer 'yellow', then '[stop]'")
    show.note("This answers your question 'who creates the [1, 1, 0, 0] search list?': nobody "
              "writes it. It starts random, and the gradient pushes it, step by step, towards a "
              "search list that gets the answer right.", "chat")


def _experiment_2():
    show.step("Experiment 2: only the detectors and messages learn (22 numbers)")
    show.say("Now the opposite. W_Q is my hand-made table again, with real softmax - the case that "
             "answered 'mango' in chapter 17. The feed-forward tables (W1, thresholds B1, messages "
             "W2) start as random numbers and are the only thing training may change.")
    start, final, hist = st.train_feed_forward(seed=0)
    h0, hN = hist[0], hist[-1]
    show.calc(f"'?' after attention (real softmax): {show.lst(st.forward(story.W_Q, start['W1'], start['B1'], start['W2'], np.zeros(5))['new'].data[st.Q_POS])}",
              f"step 0: detectors for '?' = {show.lst(h0['hidden_q'])}, poster = {show.lst(h0['poster_q'])}",
              f"step 0 guess after '?': {h0['pick_q']} ({100 * h0['probs_q'].max():.1f}%)   <- wrong")

    rows, M = [], []
    for h in hist:
        rows.append(f"step {h['step']}")
        M.append([h["loss"], *h["hidden_q"], *h["poster_q"],
                  100 * h["probs_q"][story.WORDS.index("yellow")]])
    show.matrix(np.array(M), rows=rows,
                cols=["loss", "det1", "det2", *[f"poster {f}" for f in FEAT], "yellow %"],
                decimals=1, title="Training progress: ?'s detectors, its poster, and the chance of 'yellow'")
    picks = " -> ".join(dict.fromkeys(h["pick_q"] for h in hist))
    show.say(f"The answer after '?' went {picks}. On the way it overshot: for a while the model "
             "said '[stop]' straight away, then the gradient pulled it back.")

    show.matrix(final["W1"], rows=FEAT, cols=["det1", "det2"], decimals=2,
                title="Learned detectors W1 (thresholds B1 = " + show.lst(final["B1"]) + ")")
    show.matrix(final["W2"], rows=["det1 message", "det2 message"], cols=FEAT, decimals=2,
                title="Learned messages W2")
    show.matrix(np.stack([story.W2[0], final["W2"][0] * hN["hidden_q"][0]]),
                rows=["hand-made det1 message", "learned det1 message x how hard it fired"],
                cols=FEAT, decimals=1, title="What detector 1 writes into '?'")
    show.say("Look at the pattern, not the exact numbers: both messages erase 'question' and "
             "'object' (big negative numbers) and lower 'food' a little. That is the idea behind my "
             "hand-made [2, 10, 0, 0]: 'the answer is not a question word and not a thing - keep "
             "the colour'. Training rediscovered it from random numbers.")
    show.matrix(np.stack([[2, 10, 0, 0, 0], hN["poster_q"]]), rows=["hand-made poster", "learned poster"],
                cols=FEAT, decimals=1, title="?'s wanted poster")
    show.calc(f"yellow's detectors: {show.lst(hN['hidden_y'])} -> after 'yellow' it says "
              f"{hN['pick_y']} ({100 * hN['probs_y'].max():.1f}%)")
    show.check(hN["pick_q"] == "yellow" and hN["pick_y"] == "[stop]",
               "learned detectors fix chapter 17's 'mango' mistake: 'yellow', then '[stop]'")
    show.note("This answers 'how did you get [2, 10, 0, 0]?': in the story I chose it. In a real "
              "model the detectors and messages are learned exactly like this, by thousands of "
              "small nudges.", "chat")


def run():
    show.chapter(NUMBER, TITLE, "Your questions: who creates [1, 1, 0, 0]? how did you get [2, 10, 0, 0]?")
    show.say("In the story I wrote the tables by hand. A real model never gets hand-written "
             "tables: they start random and training nudges them. Let's do that to OUR story "
             "model, one table at a time, so you can watch a table being learned.")
    show.say("The exam is one sentence: 'What is the color of mango ? yellow'. Two guesses are "
             "graded: the word after '?' must be 'yellow', and the word after 'yellow' must be "
             "'[stop]'. The loss is -log(chance of the right word), added over the two guesses.")
    _experiment_1()
    _experiment_2()
    show.note("Part B trains ALL the tables at once - records book, Q/K/V, detectors, messages, "
              "norms, output table - on 99 questions about 25 things.", "real")
