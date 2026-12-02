"""Chapter 17 - Why tables must be LEARNED, and how one number learns."""

import numpy as np

from mango import show, story
from mango.autograd import Tensor
from mango.tokenizer import split_words

NUMBER = 17
TITLE = "Why the tables must be learned (training, gradients, nudging)"


def run():
    show.chapter(NUMBER, TITLE, "The bridge from our hand-made story to real, trained Transformers")
    words = split_words(story.QUESTION)

    show.step("Our hand-made tables break when we switch to real softmax")
    chat = story.layer(words, share="chat", round_taken=True)
    real = story.layer(words, share="softmax")
    show.matrix(np.stack([chat["att"]["A"][-1], real["att"]["A"][-1]]), rows=["chat 40/60", "real softmax"],
                cols=words, title="What '?' listens to")
    order = np.argsort(-real["logits"])[:3]
    show.calc(f"with chat shares : poster {show.lst(chat['last_poster'])} -> picks '{chat['pick']}'",
              f"with real softmax: poster {show.lst(real['last_poster'])} -> picks '{real['pick']}'",
              "real softmax top 3: " + ", ".join(f"{story.WORDS[i]} {real['logits'][i]:.1f}" for i in order))
    show.check(real["pick"] == "mango", "hand-made tables + real softmax answer 'mango' - wrong!")
    show.say("Softmax gives mango 90% instead of 60%, so '?' takes too much 'food' and 'object' "
             "and the poster points at mango. Our hand-made numbers were tuned for the chat's "
             "simple shares. Nobody can tune millions of numbers by hand - so real models LEARN "
             "them. That's training. (Chapter 18 hands this exact problem to training and lets "
             "it repair the tables.)")

    show.step("How ONE number learns")
    show.say("Goal: the Query table's 'question' row should give '?' a food search of exactly 1. "
             "'?' has question = 9, so we need w x 9 = 1. Start from a random guess w = 0.5.")
    w = 0.5
    lr = 0.002
    lines = ["step |     w   | w x 9 | loss = (9w - 1)^2 | gradient = 2(9w - 1) x 9 | nudge = -lr x gradient"]
    for step in range(12):
        pred = 9 * w
        loss = (pred - 1) ** 2
        grad = 2 * (pred - 1) * 9
        nudge = -lr * grad
        lines.append(f"{step:4} | {w:7.4f} | {pred:5.2f} | {loss:17.4f} | {grad:24.3f} | {nudge:+.4f}")
        w += nudge
    lines.append(f"after 12 nudges w = {w:.4f}  (the answer is 1/9 = {1 / 9:.4f})")
    show.calc(*lines)
    show.say("The gradient says which way and how strongly the loss changes if w moves. Every "
             "nudge moves w a little the other way. The loss shrinks towards 0.")

    show.step("The autograd engine finds the gradient by itself")
    wt = Tensor(np.array(0.5), requires_grad=True)
    loss = (wt * 9.0 - 1.0) ** 2
    loss.backward()
    show.calc("wt = Tensor(0.5, requires_grad=True)",
              "loss = (wt * 9 - 1) ** 2",
              "loss.backward()",
              f"wt.grad = {float(wt.grad):.3f}   (same as the hand calculation: 2 x (4.5 - 1) x 9 = 63)")
    show.check(abs(float(wt.grad) - 63.0) < 1e-9, "backward() found the same gradient")
    show.say("A real model does exactly this for EVERY number at once. Our tiny GPT has 5,936 "
             "numbers (records book, Q/K/V tables, detectors, messages, norms, output table); "
             "GPT-3 has 175 billion. The loss compares the model's chances with the right "
             "answer, backward() finds every gradient, and the optimizer (Adam) nudges them all.")
    show.note("The 'loss' is -log(chance given to the right word). 98% -> 0.02, 50% -> 0.69, 1% -> 4.6. "
              "Training pushes the chance of the right word towards 100%.", "real")
