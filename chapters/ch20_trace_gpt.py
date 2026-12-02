"""Chapter 20 - Open up the trained GPT: every matrix for 'What is the color of mango ?'."""

import math

import numpy as np

from mango import data, ops, show, trace, trained

NUMBER = 20
TITLE = "Inside the trained GPT: every matrix, real numbers"


def _attention_section(tr_layer, words, layer_no, full=True):
    att = tr_layer["att"]
    T = len(words)
    for h, hd in enumerate(att["heads"], start=1):
        if full:
            show.matrix(hd["Q"], rows=words, cols=[f"q{j + 1}" for j in range(hd["Q"].shape[1])],
                        title=f"Layer {layer_no}, head {h}: search lists Q (learned table Wq, this head's 8 numbers)")
            show.matrix(hd["K"], rows=words, cols=[f"k{j + 1}" for j in range(hd["K"].shape[1])],
                        title=f"Layer {layer_no}, head {h}: labels K")
            show.matrix(hd["scores"], rows=[f"{w} looks" for w in words], cols=words,
                        title=f"Layer {layer_no}, head {h}: match scores Q x K", highlight_rows=[T - 1])
            show.matrix(hd["masked"], rows=[f"{w} looks" for w in words], cols=words,
                        title=f"... divided by sqrt(8) = {math.sqrt(8):.3f}, future words set to -inf",
                        highlight_rows=[T - 1])
        show.matrix(hd["A"], rows=[f"{w} looks" for w in words], cols=words,
                    title=f"Layer {layer_no}, head {h}: attention % after softmax", highlight_rows=[T - 1])
        show.bars(words, hd["A"][-1], title=f"Layer {layer_no}, head {h}: '?' listens to")


def run():
    show.chapter(NUMBER, TITLE, "The same journey as Part A, through numbers the model learned itself")
    model, _, _, _ = trained.gpt()
    words = data.words_of(data.MANGO_QUESTION)
    ids = data.VOCAB.encode(data.MANGO_QUESTION)
    T = len(ids)
    tr = trace.gpt(model, ids)
    dims = [f"n{j + 1}" for j in range(model.cfg["d"])]

    show.step("1. Cut into pieces, give roll numbers (this model's own small list)")
    show.calc(f"pieces       : {' | '.join(words)}", f"roll numbers : {ids}")

    show.step("2. Open the records book: 16 learned numbers per piece")
    show.matrix(tr["emb"], rows=words, cols=dims, title="Meaning lists (learned - no names, unlike food/colour/...)")
    show.say("Nobody named these 16 columns. Training chose numbers that make the answers right.")

    show.step("3. Add seat lists (the 2017 sin/cos recipe, seats counted from 0)")
    show.matrix(tr["P"], rows=[f"seat {i}" for i in range(T)], cols=dims, title="Seat lists")
    show.matrix(tr["x0"], rows=words, cols=dims, title="Meaning list + seat list = what enters layer 1")

    L1 = tr["layers"][0]
    show.step("4. Layer 1 - attention, stage 1: Q, K, V for every word")
    show.matrix(model.blocks[0].att.Wq.W.data, rows=dims, cols=dims, title="The learned Query table Wq (16 x 16)")
    show.matrix(L1["att"]["Q"], rows=words, cols=dims, title="Q = x @ Wq (both heads side by side)")
    show.matrix(L1["att"]["V"], rows=words, cols=dims, title="V = x @ Wv (contents)")

    show.step("5. Layer 1 - stages 2 and 3: scores, scaling, mask, softmax (each head separately)")
    _attention_section(L1, words, 1, full=True)

    show.step("6. Layer 1 - stage 4: take information, concat, mix (W_O)")
    show.matrix(L1["att"]["concat"], rows=words, cols=[f"h1 {j + 1}" for j in range(8)] + [f"h2 {j + 1}" for j in range(8)],
                title="Concat: head 1's 8 numbers + head 2's 8 numbers")
    show.matrix(L1["att"]["out"], rows=words, cols=dims, title="After the output table W_O")

    show.step("7. Layer 1 - Add & Norm")
    show.matrix(L1["add1"], rows=words, cols=dims, title="Add: input + attention output", highlight_rows=[T - 1])
    show.calc(*[f"{w:>6}: average {L1['ln1']['mean'][i, 0]:6.3f}, spread {L1['ln1']['std'][i, 0]:6.3f}"
                for i, w in enumerate(words)])
    show.matrix(L1["ln1"]["out"], rows=words, cols=dims, title="Norm: (x - average) / spread, then x gamma + beta",
                highlight_rows=[T - 1])

    show.step("8. Layer 1 - feed forward: 32 detectors, ReLU, messages")
    pre = L1["ff"]["pre"][-1]
    hid = L1["ff"]["hidden"][-1]
    show.matrix(np.stack([pre, hid]), rows=["detectors (raw)", "after ReLU"], cols=[f"d{j + 1}" for j in range(len(pre))],
                title="The 32 detectors checking '?'")
    show.calc(f"{int((hid > 0).sum())} of {len(hid)} detectors fired for '?'")
    show.matrix(L1["ln3"]["out"], rows=words, cols=dims, title="After feed forward + Add & Norm = layer 1's output",
                highlight_rows=[T - 1])

    L2 = tr["layers"][1]
    show.step("9. Layer 2 - the same boxes again, on layer 1's output")
    _attention_section(L2, words, 2, full=False)
    show.matrix(L2["out"], rows=words, cols=dims, title="Layer 2's output (the final meaning lists)", highlight_rows=[T - 1])

    show.step("10. Score every word, softmax, pick")
    final = tr["final"][-1]
    show.vector(final, cols=dims, label="?", title="'?'s final list = the wanted poster")
    logits = tr["logits"][-1]
    order = np.argsort(-logits)
    show.matrix(logits[order][None, :12], rows=["logit"], cols=[data.VOCAB.itos[i] for i in order[:12]],
                title=f"Logits for all {len(logits)} pieces (top 12 shown)")
    probs = ops.softmax(logits)
    show.bars([data.VOCAB.itos[i] for i in order[:6]], probs[order[:6]], title="Output probabilities")
    pick = data.VOCAB.itos[int(order[0])]
    show.check(pick == "yellow", f"the trained model answers '{pick}' to a question it never saw")
    check_logits = model(np.array([ids])).data[0, -1]
    show.check(np.allclose(check_logits, logits), "step-by-step NumPy trace = the training engine's answer (same numbers)")

    show.step("11. The loop, with a KV cache")
    cache = [{} for _ in model.blocks]
    seq = list(ids)
    for pos, tid in enumerate(seq[:-1]):
        trace.gpt_cached_step(model, tid, pos, cache)
    answer = []
    lines = []
    pos = len(seq) - 1
    tid = seq[-1]
    for r in range(4):
        lg = trace.gpt_cached_step(model, tid, pos, cache)
        full = trace.gpt(model, seq)["logits"][-1]
        nxt = int(np.argmax(lg))
        lines.append(f"round {r + 1}: cached rows per layer = {cache[0]['K'].shape[0]:2}, picked '{data.VOCAB.itos[nxt]}' "
                     f"({100 * ops.softmax(lg)[nxt]:.1f}%), same as full recompute: {np.allclose(lg, full)}")
        seq.append(nxt)
        answer.append(data.VOCAB.itos[nxt])
        pos += 1
        tid = nxt
        if data.VOCAB.itos[nxt] == "[stop]":
            break
    show.calc(*lines)
    show.check(answer == ["yellow", "[stop]"], f"generated answer: {' '.join(answer)}")

    show.step("12. Temperature on real logits")
    temps = [0.5, 1.0, 2.0, 5.0]
    top = order[:5]
    show.matrix(100 * np.stack([ops.temperature_softmax(logits, t)[top] for t in temps]),
                rows=[f"temperature {t}" for t in temps], cols=[data.VOCAB.itos[i] for i in top],
                title="Chance (%) at different temperatures")

    show.step("13. What did the heads learn? Check all 25 things")
    things = list(data.COLOURS)
    per_thing = np.zeros((len(things), 4))
    for ti, x in enumerate(things):
        q = data.QUESTIONS[0].format(x=x)
        t = trace.gpt(model, data.VOCAB.encode(q))
        obj = data.words_of(q).index(x)
        per_thing[ti] = [t["layers"][li]["att"]["heads"][h]["A"][-1][obj] for li in range(2) for h in range(2)]
    heads = ["L1 head 1", "L1 head 2", "L2 head 1", "L2 head 2"]
    best = per_thing.max(axis=1)
    show.matrix(100 * np.column_stack([per_thing, best]), rows=things, cols=heads + ["best head"],
                decimals=1, highlight_rows=[things.index("mango")],
                title="% of ?'s attention that lands on the THING, for 'What is the color of ___ ?'")
    weakest = things[int(np.argmin(best))]
    avg = per_thing.mean(axis=0)
    mango_row = per_thing[things.index("mango")]
    mango_heads = [heads[i] for i in range(4) if mango_row[i] > 0.5]
    mango_best = int(np.argmax(mango_row))
    best_head = per_thing.argmax(axis=1)
    counts = np.bincount(best_head, minlength=4)
    counts[mango_best] = -1
    other_head = int(np.argmax(counts))
    others = [x for x, b in zip(things, best_head) if b == other_head][:3]
    other_best = heads[other_head]
    laziest = int(np.argmin(avg))
    show.say("Every thing is found by at least one head (the weakest, "
             f"'{weakest}', still gets {100 * best.min():.0f}% from its best head). But the heads "
             "share the work differently for different things: for mango (highlighted) it is "
             f"{' and '.join(mango_heads)}, while for {', '.join(others)} it is mostly "
             f"{other_best}. {heads[laziest]} hardly ever looks at the thing "
             f"({100 * avg[laziest]:.1f}% on average) - it learned some other job.")
    show.say("Nobody programmed any of this. Looking at the thing is the cheapest way to get the "
             "answers right, so training found it - in its own, slightly messy way. Real models "
             "are like this too: jobs are spread over many heads, and researchers study them one "
             "by one.")
    show.check(best.min() > 0.4, "for every thing, some head puts a big share of its attention on it")
