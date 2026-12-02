"""Chapter 23 - Switch boxes off: what each part of the Transformer is for (ablation)."""

import numpy as np

import knockout as ko
import one_page_gpt
from mango import data, show

NUMBER = 23
TITLE = "Switch boxes off: what each part of the Transformer is for"


def _right_count(M, vocab, off):
    """How many of the 100 questions (25 things x 4 ways of asking) are still answered right."""
    good = 0
    for thing, colour in data.COLOURS.items():
        for q in data.QUESTIONS:
            rolls = np.array(data.VOCAB.encode(q.format(x=thing)))
            good += vocab.itos[int(np.argmax(ko.gpt(rolls, M, off)))] == colour
    return good


def run():
    show.chapter(NUMBER, TITLE, "Take one box out of the trained GPT, ask again, and see what breaks")
    M, vocab = ko.load()
    n_things, n_ways = len(data.COLOURS), len(data.QUESTIONS)
    N = n_things * n_ways                                    # 25 x 4 = 100 questions
    most_shared = max(list(data.COLOURS.values()).count(c) for c in set(data.COLOURS.values()))
    q = data.MANGO_QUESTION
    rolls = np.array(data.VOCAB.encode(q))
    words = data.words_of(q)

    # ------------------------------------------------------------------ 1
    show.step("1. The idea: to learn what a part does, take it out")
    show.say("A mechanic who wants to know what a part of an engine does can take it out and start "
             "the engine. We do the same with the tiny GPT from chapter 19. knockout.py is "
             "one_page_gpt.py with an off switch on every box. Nothing is trained again: every "
             "learned number stays exactly the same. Only one box is skipped or changed, and we "
             "ask the question again.")
    show.calc(f"{'switch':15} what it does", "-" * 90, *[f"{k:15} {v}" for k, v in ko.KNOCKOUTS.items()])
    show.check(np.allclose(ko.gpt(rolls, M, "none"), one_page_gpt.gpt(rolls, M), atol=1e-12),
               "with nothing switched off, knockout.py gives exactly the one-page GPT's chances")

    # ------------------------------------------------------------------ 2
    show.step("2. The mango question, with one box switched off at a time")
    lines, broken = [], []
    for off in ko.KNOCKOUTS:
        _, ans, top3 = ko.one_line(q, M, vocab, off)
        ok = ans[:2] == ["yellow", "[stop]"]
        if not ok:
            broken.append(off)
        lines.append(f"{off:15} {' '.join(ans):20} {top3:44} {'still right' if ok else 'BROKEN'}")
    show.calc(f"{'switched off':15} {'answer':20} {'chances for the first word (top 3)':44} result",
              "-" * 92, *lines)
    keep = {}
    ko.gpt(rolls, M, "none", keep)
    m = words.index("mango")
    a11, a12 = keep["L1H1"][-1][m], keep["L1H2"][-1][m]
    show.say(f"Only {len(broken)} of the {len(ko.KNOCKOUTS) - 1} switches break the mango answer: "
             f"{', '.join(broken)}. Mango survives the others partly because the model has a spare: "
             f"BOTH heads of layer 1 look at 'mango' ({100 * a11:.0f}% and {100 * a12:.0f}%), so "
             "silencing either one leaves the other to carry 'mango' forward.")
    show.check(a11 > 0.5 and a12 > 0.5, "both layer-1 heads look mostly at 'mango'")
    _, ans_ff, _ = ko.one_line(q, M, vocab, "no-ff")
    if ans_ff[0] == "yellow" and ans_ff[1] != "[stop]":
        show.say(f"Look at no-ff: the first word is still 'yellow', but then the model says "
                 f"'{ans_ff[1]}' instead of stopping. In the story model (chapter 10) the 'time to "
                 "stop' detector, det2, also lived in the feed-forward box.")

    # ------------------------------------------------------------------ 3
    show.step(f"3. One question can be lucky: ask all {N} questions")
    show.say(f"{n_things} things x {n_ways} ways of asking (" +
             ", ".join(f"'{w.format(x='X')}'" for w in data.QUESTIONS) + f") = {N} questions. "
             "For each switch: how many are still answered right? (Here 'right' means the "
             "first word is the right colour.)")
    counts = {off: _right_count(M, vocab, off) for off in ko.KNOCKOUTS}
    show.bars(list(counts), [c / N for c in counts.values()],
              title=f"answered right, out of {N} questions")
    show.check(counts["none"] == N, f"the normal model answers all {N} questions right")
    worst = sorted((c, off) for off, c in counts.items() if off != "none")[:3]
    show.say("The three most damaging switches: " +
             ", ".join(f"{off} ({c} / {N} right)" for c, off in worst) + ".")

    # ------------------------------------------------------------------ 4
    show.step("4. What each switch teaches")
    c = counts
    luck = most_shared * n_ways
    show.say(f"Attention must LOOK. With no attention at all, only {c['no-attention']} / {N} are "
             "right. The '?' never sees the thing, so the model gives the same colour for every "
             f"thing asked the same way. Since at most {most_shared} things share a colour, it can be "
             f"right at most {most_shared} times per way of asking ({luck} / {N}), and only by luck.")
    show.check(c["no-attention"] <= luck, f"no attention: {c['no-attention']} / {N}, not more than "
               f"luck allows ({luck})")
    show.say(f"Attention must CHOOSE. Listening to every word equally (flat-attention) leaves "
             f"{c['flat-attention']} / {N} right: the thing's meaning gets diluted by 'What', 'is', "
             "'the' and the rest. Attention is useful because it picks the few words that matter.")
    show.say(f"The Add (residual) is vital: without it only {c['no-add']} / {N} are right. Every "
             "box was trained to write a small CORRECTION that is added to the word's list. Without "
             "the Add, the correction replaces the list, and the word's own meaning is thrown away.")
    show.say(f"The feed-forward boxes do part of the 'thing -> colour' work: without them "
             f"{N - c['no-ff']} questions break ({c['no-ff']} / {N} right). Attention still finds "
             "the thing, but turning 'mango' into 'yellow' gets unreliable. (Chapter 24 shows that "
             "in GPT-2 almost half of all numbers are in these boxes.)")
    show.say(f"Both layers are needed: skip layer 1 and {c['no-layer-1']} / {N} are right; skip layer "
             f"2 and {c['no-layer-2']} / {N}. Layer 2 works on what layer 1 wrote: a team, not two "
             "copies.")
    heads = ["L1H1", "L1H2", "L2H1", "L2H2"]
    spare = max(heads, key=lambda h: c[h])
    loss_text = "with no loss at all" if c[spare] == N else f"and {c[spare]} / {N} are still right"
    show.say("Silencing one head: " + ", ".join(f"{h} {c[h]} / {N}" for h in heads) + ". "
             f"Head {spare} can be removed {loss_text}: it learned nothing the other heads do not "
             "already do" + (" (in chapter 20 it almost never looked at the thing; it mostly looked "
                             "at 'What')" if spare == "L2H1" else "") +
             ". The other heads each carry something that some questions need.")
    show.note("Big models show the same thing: researchers who switched heads off one by one found "
              "that many heads can be removed with little loss, while a few specialised heads do "
              "most of the work.", "real")
    show.say(f"Smaller effects - but each is still needed for a reason:\n"
             f"- no-mask ({c['no-mask']} / {N}): the LAST word can already see every word, so the "
             "mask changes nothing for it in layer 1. It changes what the EARLIER words carry into "
             "layer 2. In training the mask is essential: without it each word could peek at the "
             "next word, the very word it must guess (chapter 15).\n"
             f"- no-scale ({c['no-scale']} / {N}): skipping the division makes our scores about 2.8 "
             "times bigger (square root of 8, the numbers per head), so attention gets sharper, but "
             "the top word usually stays the top word. Real heads have 64 or 128 numbers; there the "
             "scores get far bigger and softmax becomes all-or-nothing (chapter 6).\n"
             f"- no-norm ({c['no-norm']} / {N}): with only 2 layers our numbers stay calm. With 12 to "
             "100 layers they would grow out of control (chapter 9).\n"
             f"- no-seats ({c['no-seats']} / {N}): word order carries information; without seat lists "
             "the model only has the 'no peeking' mask as a weak hint of order (chapter 3).")

    # ------------------------------------------------------------------ 5
    show.step("5. Mango was lucky. Lime is not.")
    lime = "What color is lime ?"
    lines, only_lime = [], []
    for off in ko.KNOCKOUTS:
        _, a_m, _ = ko.one_line(q, M, vocab, off)
        _, a_l, _ = ko.one_line(lime, M, vocab, off)
        ok_m, ok_l = a_m[:2] == ["yellow", "[stop]"], a_l[:2] == ["green", "[stop]"]
        if ok_m and not ok_l:
            only_lime.append(off)
        lines.append(f"{off:15} {' '.join(a_m):20} {'ok ' if ok_m else 'BAD'}   "
                     f"{' '.join(a_l):20} {'ok ' if ok_l else 'BAD'}")
    show.calc(f"{'switched off':15} {'mango (yellow)':24}   {'lime (green)':24}", "-" * 70, *lines)
    keep_l = {}
    ko.gpt(np.array(data.VOCAB.encode(lime)), M, "none", keep_l)
    li = data.words_of(lime).index("lime")
    b1, b2 = keep_l["L1H1"][-1][li], keep_l["L1H2"][-1][li]
    show.say("These switches break lime but not mango: " + (", ".join(only_lime) or "none") + ". "
             "The same box can be spare for one question and vital for another.")
    show.say(f"Something surprising: BOTH layer-1 heads look at 'lime' ({100 * b1:.0f}% and "
             f"{100 * b2:.0f}%), yet silencing head 1 breaks the answer while silencing head 2 does "
             "not. So where a head LOOKS is not the whole story: what it CARRIES (its content lists "
             "V, mixed by W_O) matters just as much. Attention percentages show where a head looks, "
             "not how much it helps.")
    show.check(len(only_lime) > 0, "some switches break lime while mango survives")
    show.check(b1 > 0.5 and b2 > 0.5 and "L1H1" in only_lime and "L1H2" not in only_lime,
               "both layer-1 heads look at 'lime', but only silencing head 1 breaks it")
    show.note("Every box on the Miro diagram earns its place. Try it yourself: "
              "python knockout.py L1H1 \"What color is lime ?\"  or  python knockout.py --all-things",
              "chat")
