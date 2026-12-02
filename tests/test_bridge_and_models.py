"""
Checks for the parts added on top of the story:
  - chapter 18's training experiments really learn 'yellow', then '[stop]'
  - one_page_gpt.py gives exactly the same chances as the step-by-step trace
  - the KV cache gives exactly the same answer as recomputing everything
  - every chapter runs with zero failed checks
"""

import io
import os
import sys
from contextlib import redirect_stdout

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import one_page_gpt  # noqa: E402
import run_all  # noqa: E402
from mango import data, ops, report, show, story_training, trace, trained  # noqa: E402


def run():
    results = []

    def ok(cond, msg):
        results.append(bool(cond))
        print(f"  {'ok ' if cond else 'BAD'} {msg}")

    # chapter 18
    for seed in range(3):
        _, _, hist = story_training.train_query_table(seed=seed)
        ok(hist[-1]["pick_q"] == "yellow" and hist[-1]["pick_y"] == "[stop]",
           f"training only W_Q (seed {seed}) -> yellow, [stop]")
        _, _, hist = story_training.train_feed_forward(seed=seed)
        ok(hist[-1]["pick_q"] == "yellow" and hist[-1]["pick_y"] == "[stop]",
           f"training only the feed forward (seed {seed}) -> yellow, [stop]")

    # one-page GPT == trace
    M, vocab = one_page_gpt.load()
    model, _, _, _ = trained.gpt()
    for x in ["mango", "lime", "crow"]:
        q = data.QUESTIONS[0].format(x=x)
        ids = data.VOCAB.encode(q)
        p1 = one_page_gpt.gpt(np.array(ids), M)
        p2 = trace.gpt(model, ids)["probs"]
        ok(np.allclose(p1, p2, atol=1e-12), f"one_page_gpt = trace for '{q}'")
    words, _ = one_page_gpt.answer(data.MANGO_QUESTION, M, vocab)
    ok(words == ["yellow", "[stop]"], "one_page_gpt answers 'yellow [stop]'")

    # knockout.py with nothing switched off == one_page_gpt; every switch runs
    import knockout
    ids = np.array(data.VOCAB.encode(data.MANGO_QUESTION))
    ok(np.allclose(knockout.gpt(ids, M, "none"), one_page_gpt.gpt(ids, M), atol=1e-12),
       "knockout.py 'none' = one_page_gpt")
    sums = [abs(knockout.gpt(ids, M, off).sum() - 1) < 1e-9 for off in knockout.KNOCKOUTS]
    ok(all(sums), f"all {len(knockout.KNOCKOUTS)} knockouts give chances that add up to 100%")
    ok(knockout.answer(data.MANGO_QUESTION, M, vocab, "no-add")[0] != "yellow",
       "dropping the Add breaks the mango answer")

    # KV cache == full recompute, for several questions
    for x in ["mango", "sky", "pumpkin"]:
        ids = data.VOCAB.encode(data.QUESTIONS[1].format(x=x))
        cache = [{"K": None, "V": None} for _ in model.blocks]
        for pos, t in enumerate(ids[:-1]):
            trace.gpt_cached_step(model, t, pos, cache)
        cached = trace.gpt_cached_step(model, ids[-1], len(ids) - 1, cache)
        full = trace.gpt(model, ids)["logits"][-1]
        ok(np.allclose(cached, full, atol=1e-10), f"KV cache = full recompute for '{x}'")

    # temperature never changes the top word
    lg = trace.gpt(model, data.VOCAB.encode(data.MANGO_QUESTION))["logits"][-1]
    ok(all(int(np.argmax(ops.temperature_softmax(lg, t))) == int(np.argmax(lg)) for t in (0.3, 1, 2, 5)),
       "temperature changes the chances, never the top word")

    # every chapter, quietly
    report.reset()
    show.configure(color=False, pause=False, quiet=True)
    buf = io.StringIO()
    with redirect_stdout(buf):
        import importlib
        for name in run_all.CHAPTERS:
            importlib.import_module(f"chapters.{name}").run()
    checks = [p for k, p in report._BLOCKS if k == "check"]
    failed = [m for good, m in checks if not good]
    ok(len(checks) >= 40 and not failed, f"all {len(run_all.CHAPTERS)} chapters run: {len(checks)} checks, "
       f"{len(failed)} failed {failed[:3]}")
    show.configure(quiet=False)
    report.reset()
    return all(results)


if __name__ == "__main__":
    good = run()
    print("everything checks out" if good else "SOMETHING IS WRONG")
    sys.exit(0 if good else 1)
