"""Chapter 21 - A tiny BERT: fill in the [MASK] by looking both ways."""

import numpy as np

from mango import data, ops, show, trace, trained

NUMBER = 21
TITLE = "Tiny BERT: fill in the [MASK] (encoder only, both directions)"


def _predict(model, sentence, causal=False):
    ids = data.VOCAB.encode(sentence)
    words = data.words_of(sentence)
    T = len(ids)
    x = model.emb.W.data[ids] + model.pos[:T]
    mask = ops.causal_mask(T) if causal else None
    layers = []
    for blk in model.blocks:
        tr = trace.encoder_block(blk, x, mask)
        layers.append(tr)
        x = tr["out"]
    logits = x @ model.head.W.data + model.head.b.data
    m = words.index("[MASK]")
    return words, layers, ops.softmax(logits[m]), m


def run():
    show.chapter(NUMBER, TITLE, "Your MLM slide: Input with [MASK] -> Bert -> hidden state -> Linear -> Softmax -> Argmax")
    model, history, seconds, loaded = trained.bert()

    show.step("Training game: hide a word, guess it")
    show.calc(*[f.format(x="banana").replace("[MASK]", "[MASK]") + "   -> yellow" for f in data.FILL_INS])
    show.say(f"Same textbook, written as fill-in-the-blanks. Held back: '{data.MANGO_FILL_IN}'. "
             f"{'Loaded the saved model.' if loaded else f'Trained in {seconds:.1f} s.'} "
             f"Final loss {history[-1][1]:.4f}, chance of 'yellow' for the held-back sentence "
             f"{100 * history[-1][3]:.1f}%.")

    show.step("Inside: the [MASK] looks at every word, left AND right")
    words, layers, p, m = _predict(model, data.MANGO_FILL_IN)
    for li, tr in enumerate(layers, start=1):
        for h, hd in enumerate(tr["att"]["heads"], start=1):
            show.matrix(hd["A"], rows=[f"{w} looks" for w in words], cols=words,
                        title=f"Layer {li}, head {h}: attention % (no mask - every word sees every word)",
                        highlight_rows=[m])
    show.say("Compare with chapter 20: there the top-right triangle was all zeros (no peeking "
             "ahead). Here every cell can be used.")
    show.matrix(layers[-1]["out"][m:m + 1], rows=["[MASK]"], cols=[f"n{j + 1}" for j in range(16)],
                title="Hidden state of [MASK] after BERT (your slide: hidden_state, here 16 numbers; BERT-base: 768)")

    show.step("MLM head: Linear -> Softmax -> Argmax")
    order = np.argsort(-p)
    show.bars([data.VOCAB.itos[i] for i in order[:5]], p[order[:5]], title=f"'{data.MANGO_FILL_IN}'")
    show.check(data.VOCAB.itos[int(order[0])] == "yellow", "argmax = 'yellow' for a sentence BERT never saw")

    show.step("Why both directions matter: the thing comes AFTER the blank")
    s2 = "[MASK] is the color of the mango ."
    w2, l2, p2, m2 = _predict(model, s2)
    w3, l3, p3, m3 = _predict(model, s2, causal=True)
    show.bars(w2, l2[0]["att"]["heads"][0]["A"][m2], title=f"Layer 1 head 1: [MASK] listens to ('{s2}')")
    o2, o3 = np.argsort(-p2), np.argsort(-p3)
    show.calc(f"both directions  : {data.VOCAB.itos[o2[0]]} ({100 * p2[o2[0]]:.1f}%)",
              f"forced 'no peeking ahead': {data.VOCAB.itos[o3[0]]} ({100 * p3[o3[0]]:.1f}%)  <- [MASK] can only see itself")
    show.check(data.VOCAB.itos[o2[0]] == "yellow", "looking both ways finds 'mango' to the right of the blank")
    show.note("Google Search started using BERT in 2019 for exactly this: understanding each word "
              "from the words on both sides of it.", "real")
