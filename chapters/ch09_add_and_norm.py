"""Chapter 9 - Add & Norm: add what was taken (residual), then keep numbers in range."""

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 9
TITLE = "Add & Norm (residual connection + layer normalization)"


def run():
    show.chapter(NUMBER, TITLE, "Stage 5 - the 'Add and norm' box above attention (Miro steps 5, 13, 15)")
    words = split_words(story.QUESTION)
    tr = story.layer(words, share="chat", round_taken=True)

    show.step("Add: ? keeps its own list and adds what it took")
    old = tr["X"][6]
    taken = tr["taken"][6]
    new = tr["new"][6]
    show.matrix(np.stack([old, taken, new]), rows=["old ?", "+ taken (rounded)", "= new ?"],
                cols=story.FEATURES, decimals=0)
    show.check(np.allclose(new[:4], [5, 8, 9, 7]), "new ? = [5, 8, 9, 7]: 'a question about the colour of a food'")
    show.say("Why ADD instead of replace? The word keeps what it already knew ('I am a question') "
             "and gains the new information. These 'skip' connections also let training reach "
             "the early layers easily.")

    show.step("Norm: keep the numbers in a normal range (layer normalization)")
    x = np.array([5.0, 8.0, 9.0, 7.0])
    ln = ops.layer_norm(x)
    show.calc("take the 4 chat numbers [5, 8, 9, 7]",
              f"average  = (5 + 8 + 9 + 7) / 4 = {ln['mean'][0]:.2f}",
              f"spread   = average of squared distances = ((-2.25)^2 + 0.75^2 + 1.75^2 + (-0.25)^2) / 4 = {ln['var'][0]:.4f}",
              f"std      = sqrt({ln['var'][0]:.4f}) = {ln['std'][0]:.4f}",
              f"normalized = (x - {ln['mean'][0]:.2f}) / {ln['std'][0]:.4f} = {show.lst(ln['normalized'], 3)}")
    gamma, beta = np.array([2.0, 2.0, 2.0, 2.0]), np.array([0.5, 0.5, 0.5, 0.5])
    ln2 = ops.layer_norm(x, gamma, beta)
    show.calc(f"then rescale with learned gamma {show.lst(gamma, 1)} and beta {show.lst(beta, 1)}:",
              f"out = normalized x gamma + beta = {show.lst(ln2['out'], 3)}")
    show.check(abs(ln["normalized"].mean()) < 1e-9 and abs(ln["normalized"].std() - 1) < 1e-3,
               "after normalizing: average 0, spread 1")
    show.say("The ORDER of the numbers is kept (colour and question stay biggest); only the size "
             "is reset. Same words, same 'shape', calmer numbers.")

    show.step("Why it matters: stack layers without Norm and the numbers explode")
    rng = np.random.default_rng(1)
    W = rng.standard_normal((4, 4)) * 0.9
    a = x.copy()
    b = x.copy()
    lines = []
    for layer in range(1, 7):
        a = a + a @ W
        b = ops.layer_norm(b + b @ W)["out"]
        lines.append(f"layer {layer}: without norm, biggest number = {np.abs(a).max():10.1f}   "
                     f"with norm = {np.abs(b).max():.2f}")
    show.calc(*lines)
    show.note("The 2017 paper adds then normalizes (post-norm, like your diagram). GPT-2 and most "
              "newer models normalize first, then add (pre-norm), which trains more stably.", "real")
    show.note("The story skips Norm from here on so the chat's numbers stay readable. The trained "
              "model in Part B uses it in every layer.", "chat")
