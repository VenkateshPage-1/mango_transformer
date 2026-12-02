"""Chapter 19 - Train a tiny GPT from random numbers until it answers colour questions."""

import numpy as np

from mango import data, ops, show, trained

NUMBER = 19
TITLE = "Train a tiny GPT from scratch"


def run():
    show.chapter(NUMBER, TITLE, "Part B: a real decoder-only Transformer that LEARNS its tables")
    V = len(data.VOCAB)

    show.step("The textbook it learns from")
    inp, tgt, w = data.gpt_batch()
    show.say(f"{len(data.COLOURS)} things and their colours, asked in {len(data.QUESTIONS)} different "
             f"ways = {len(data.COLOURS) * len(data.QUESTIONS)} questions. ONE question is held "
             f"back and never shown during training: '{data.MANGO_QUESTION}'. The model sees "
             "mango only in the other 3 phrasings, and sees this phrasing only with other things.")
    show.calc(*[q.format(x="banana") + " -> yellow [stop]" for q in data.QUESTIONS],
              "...",
              f"training questions: {len(inp)}   vocabulary: {V} pieces")
    show.calc("vocabulary: " + " ".join(data.VOCAB.itos))

    show.step("The model: the right tower of the Miro diagram, without cross attention")
    model, history, seconds, loaded = trained.gpt()
    cfg = model.cfg
    parts = [("records book (embedding)", model.emb.params()),
             ("layer 1 (attention + norms + feed forward)", model.blocks[0].params()),
             ("layer 2", model.blocks[1].params()),
             ("output table (Linear -> logits)", model.head.params())]
    show.calc(f"meaning list length d = {cfg['d']}, heads = {cfg['n_heads']} (each {cfg['d'] // cfg['n_heads']} numbers), "
              f"detectors per layer = {cfg['d_ff']}, layers = {cfg['n_layers']}",
              *[f"{name:45} {sum(p.data.size for p in ps):6} numbers" for name, ps in parts],
              f"{'total':45} {model.n_numbers():6} numbers, all starting as RANDOM")

    show.step("Training: guess, measure the loss, backward(), nudge - 300 times")
    show.say(("Loaded the saved model (trained earlier). Run with --retrain to watch it learn again."
              if loaded else f"Trained just now in {seconds:.1f} seconds."))
    rows = [h for h in history if int(h[0]) in (0, 10, 20, 30, 40, 50, 75, 100, 150, 200, 300)]
    show.matrix(np.array([[h[1], 100 * h[2], 100 * h[3]] for h in rows]),
                rows=[f"step {int(h[0])}" for h in rows],
                cols=["loss", "answers right %", "chance of 'yellow' for mango %"], decimals=2,
                title="Learning progress (the mango question is never trained on)")
    show.bars([f"step {int(h[0])}" for h in rows], [h[3] for h in rows],
              title="Chance the model gives 'yellow' to the held-back mango question")
    show.check(history[-1][2] > 0.99, "after training, every training answer is right")

    show.step("Exam: the canonical question for every thing")
    lines, correct = [], 0
    for x, c in data.COLOURS.items():
        ids = np.array([data.VOCAB.encode(data.QUESTIONS[0].format(x=x))])
        p = ops.softmax(model(ids).data[0, -1])
        guess = data.VOCAB.itos[int(np.argmax(p))]
        correct += guess == c
        mark = "  <- never seen in training" if x == "mango" else ""
        lines.append(f"What is the color of {x:>10} ? -> {guess:7} ({100 * p.max():5.1f}%){mark}")
    show.calc(*lines)
    show.check(correct == len(data.COLOURS), f"{correct}/{len(data.COLOURS)} correct, including the held-back mango question")
    show.note("It answers a sentence it never saw: it learned to FIND the thing in the question "
              "(attention) and to RECALL its colour (records book + detectors). Chapter 20 opens "
              "it up and shows exactly how.", "real")
