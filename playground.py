"""
playground.py - ask the trained models your own questions, or change the story's numbers.

    python playground.py                                   interactive: type questions
    python playground.py "What color is banana ?"          tiny GPT answers
    python playground.py "What color is banana ?" --temperature 2 --samples 20
    python playground.py --bert "the color of sky is [MASK] ."
    python playground.py --encdec "Which color is the plum ?"
    python playground.py --story                           run the chat's hand-made story model
    python playground.py --story --mango 9,0,0,10          ... with a different meaning list for mango
    python playground.py --story --question-row 0,0.111,0,0,0   ... with a different 'question' row of W_Q
    python playground.py --story --softmax                 ... with real softmax instead of score/total
    python playground.py --story --seats                   ... with seat lists added
    python playground.py --story --exact                   ... without rounding what ? takes
    python playground.py --train-story query --seed 3      let training make W_Q (chapter 18), other seed
    python playground.py --train-story ff --seed 1         let training make the detectors (chapter 18)

Only words from the tiny vocabulary work (25 things, 8 colours, a few question words).
"""

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from mango import data, ops, story, trace, trained  # noqa: E402
from mango.tokenizer import split_words  # noqa: E402


def _known(text):
    unknown = [w for w in split_words(text) if w not in data.VOCAB.stoi]
    if unknown:
        print(f"  Unknown words: {unknown}")
        print(f"  Known words: {' '.join(data.VOCAB.itos)}")
        return False
    return True


def ask_gpt(text, temperature=0.0, samples=0):
    if not _known(text):
        return
    model, _, _, _ = trained.gpt()
    ids = data.VOCAB.encode(text)
    words = split_words(text)
    tr = trace.gpt(model, ids)
    for li, L in enumerate(tr["layers"], start=1):
        for h, hd in enumerate(L["att"]["heads"], start=1):
            a = hd["A"][-1]
            top = np.argsort(-a)[:2]
            print(f"  layer {li} head {h}: last word looks at " +
                  ", ".join(f"'{words[i]}' {100 * a[i]:.0f}%" for i in top))
    p = tr["probs"]
    order = np.argsort(-p)[:5]
    print("  next-word chances: " + ", ".join(f"{data.VOCAB.itos[i]} {100 * p[i]:.1f}%" for i in order))
    # generate until [stop]
    seq = list(ids)
    rng = np.random.default_rng()
    out = []
    for _ in range(6):
        lg = trace.gpt(model, seq)["logits"][-1]
        probs = ops.temperature_softmax(lg, temperature)
        nxt = ops.lucky_draw(probs, rng) if temperature > 0 else int(np.argmax(lg))
        seq.append(nxt)
        out.append(data.VOCAB.itos[nxt])
        if out[-1] == "[stop]":
            break
    print(f"  answer: {' '.join(out)}")
    if samples:
        lg = tr["logits"][-1]
        probs = ops.temperature_softmax(lg, max(temperature, 1e-6))
        picks = [data.VOCAB.itos[ops.lucky_draw(probs, rng)] for _ in range(samples)]
        counts = {w: picks.count(w) for w in sorted(set(picks), key=picks.count, reverse=True)}
        print(f"  {samples} lucky draws at temperature {temperature}: {counts}")


def ask_bert(text):
    if not _known(text):
        return
    if "[MASK]" not in text:
        print("  The sentence needs one [MASK].")
        return
    model, _, _, _ = trained.bert()
    ids = data.VOCAB.encode(text)
    tr = trace.bert(model, ids)
    m = split_words(text).index("[MASK]")
    p = ops.softmax(tr["logits"][m])
    order = np.argsort(-p)[:5]
    print("  [MASK] = " + ", ".join(f"{data.VOCAB.itos[i]} {100 * p[i]:.1f}%" for i in order))


def ask_encdec(text):
    if not _known(text):
        return
    model, _, _, _ = trained.encdec()
    src = data.VOCAB.encode(text)
    tgt = [data.VOCAB.stoi["[start]"]]
    for _ in range(4):
        tr = trace.encdec(model, src, tgt)
        nxt = int(np.argmax(tr["logits"][-1]))
        tgt.append(nxt)
        if data.VOCAB.itos[nxt] == "[stop]":
            break
    print("  answer: " + " ".join(data.VOCAB.itos[i] for i in tgt[1:]))


def _r(v):
    """Round for printing (and turn -0.0 into 0.0)."""
    return (np.round(np.asarray(v, dtype=float), 2) + 0.0).tolist()


def _floats(text, n=5):
    vals = [float(x) for x in text.split(",")]
    while len(vals) < n:
        vals.append(0.0)
    return np.array(vals[:n])


def story_with(mango_list=None, question_row=None, share="chat", seats=False, exact=False):
    """Run the hand-made story model with some numbers changed, then put them back."""
    row = story.WORDS.index("mango")
    old_page, old_q = story.E[row].copy(), story.W_Q[2].copy()
    try:
        if mango_list:
            story.E[row] = _floats(mango_list)
            story.PAGE[story.ROLL["mango"]] = story.E[row].copy()
        if question_row:
            story.W_Q[2] = _floats(question_row)
        words = split_words(story.QUESTION)
        try:
            # like the chat, round what ? takes (unless --exact or real softmax)
            tr = story.layer(words, share=share, use_positions=seats,
                             round_taken=(share == "chat" and not exact))
        except ValueError as e:
            print(f"  {e}")
            return
        print(f"  mango meaning list   = {story.E[row].tolist()}")
        print(f"  W_Q 'question' row   = {np.round(story.W_Q[2], 3).tolist()}")
        print(f"  attention            = {'score / total (chat)' if share == 'chat' else 'softmax'}"
              f"{', with seat lists' if seats else ''}")
        print(f"  ? search list        = {_r(tr['att']['Q'][-1])}")
        print("  ? listens            = " + ", ".join(
            f"{w} {100 * a:.0f}%" for w, a in zip(tr["words"], tr["att"]["A"][-1]) if a > 0.005))
        print(f"  ? takes              = {_r(tr['att']['out'][-1])}"
              f"{'  (rounded, as in the chat)' if share == 'chat' and not exact else ''}")
        print(f"  new ?                = {_r(tr['new'][-1])}")
        print(f"  detectors (ReLU)     = {_r(tr['ff']['hidden'][-1])}")
        print(f"  wanted poster        = {_r(tr['last_poster'])}")
        order = np.argsort(-tr["logits"])[:4]
        print("  logits               = " + ", ".join(f"{story.WORDS[i]} {tr['logits'][i]:.1f}" for i in order))
        print("  chances              = " + ", ".join(f"{story.WORDS[i]} {100 * tr['probs'][i]:.1f}%" for i in order))
        print(f"  answer               = {tr['pick']}")
    finally:
        story.E[row] = old_page
        story.PAGE[story.ROLL["mango"]] = old_page
        story.W_Q[2] = old_q


def train_story(which, seed):
    from mango import story_training as st
    if which == "query":
        start, final, hist = st.train_query_table(seed=seed)
        print(f"  seed {seed}: W_Q starts random; only W_Q may learn")
        print(f"  question row: {np.round(start[2], 2).tolist()} -> {np.round(final[2], 2).tolist()}")
    else:
        start, final, hist = st.train_feed_forward(seed=seed)
        print(f"  seed {seed}: detectors and messages start random; only they may learn")
        print(f"  learned det1 message: {np.round(final['W2'][0], 2).tolist()}")
    for h in hist:
        print(f"  step {h['step']:3}: loss {h['loss']:7.3f}   after '?': {h['pick_q']:7} "
              f"({100 * h['probs_q'].max():5.1f}%)   after 'yellow': {h['pick_y']}")
    last = hist[-1]
    print("  ? listens at the end : " + ", ".join(
        f"{w} {100 * a:.0f}%" for w, a in zip(st.WORDS, last["att_q"]) if a > 0.005))
    print(f"  ? search list        : {_r(last['search_q'])}")
    print(f"  ? wanted poster      : {_r(last['poster_q'])}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("text", nargs="?")
    ap.add_argument("--bert", action="store_true")
    ap.add_argument("--encdec", action="store_true")
    ap.add_argument("--story", action="store_true")
    ap.add_argument("--mango", default=None, help="mango's meaning list, e.g. 9,6,0,10")
    ap.add_argument("--question-row", default=None, help="W_Q's 'question' row, e.g. 0.111,0.111,0,0,0")
    ap.add_argument("--softmax", action="store_true", help="story: real softmax instead of score/total")
    ap.add_argument("--seats", action="store_true", help="story: add seat lists")
    ap.add_argument("--exact", action="store_true", help="story: do not round what ? takes")
    ap.add_argument("--train-story", choices=["query", "ff"], help="chapter 18 experiments")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--samples", type=int, default=0)
    args = ap.parse_args()

    if args.story:
        story_with(args.mango, args.question_row, "softmax" if args.softmax else "chat", args.seats,
                   args.exact)
        return
    if args.train_story:
        train_story(args.train_story, args.seed)
        return
    if args.text:
        if args.bert:
            ask_bert(args.text)
        elif args.encdec:
            ask_encdec(args.text)
        else:
            ask_gpt(args.text, args.temperature, args.samples)
        return
    print("Type a colour question (e.g. 'What color is lime ?'), or 'bert: ... [MASK] ...', or 'quit'.")
    while True:
        try:
            text = input("> ").strip()
        except EOFError:
            break
        if text in ("quit", "exit", ""):
            break
        if text.startswith("bert:"):
            ask_bert(text[5:].strip())
        else:
            ask_gpt(text)


if __name__ == "__main__":
    main()
