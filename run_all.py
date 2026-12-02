"""
run_all.py - run the whole walkthrough.

    python run_all.py                 every chapter, then writes mango_walkthrough.html
    python run_all.py --chapter 6     only chapter 6
    python run_all.py --from 19       chapters 19 and later (Part B)
    python run_all.py --pause         wait for Enter after every chapter
    python run_all.py --no-color      plain text (if your terminal shows odd symbols)
    python run_all.py --retrain       train the Part B models again from scratch (about 10 seconds)

Only a full run (all chapters) rewrites mango_walkthrough.html, so running one chapter never
overwrites the full page. Use --html other.html to save a page of just the chapters you ran.
"""

import argparse
import importlib
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mango import report, show  # noqa: E402

CHAPTERS = [
    "ch00_preprocessing",
    "ch01_tokenize",
    "ch02_records_book",
    "ch03_seat_numbers",
    "ch04_qkv",
    "ch05_match_scores",
    "ch06_attention_percent",
    "ch07_take_information",
    "ch08_multi_head",
    "ch09_add_and_norm",
    "ch10_feed_forward",
    "ch11_score_every_word",
    "ch12_softmax_sampling",
    "ch13_the_loop",
    "ch14_kv_cache",
    "ch15_masks",
    "ch16_position_recipes",
    "ch17_why_learning",
    "ch18_training_makes_tables",
    "ch19_train_gpt",
    "ch20_trace_gpt",
    "ch21_bert_mlm",
    "ch22_encoder_decoder",
    "ch23_switch_boxes_off",
    "ch24_shapes_and_sizes",
    "ch25_big_picture",
]


def main():
    ap = argparse.ArgumentParser(description="The mango Transformer walkthrough")
    ap.add_argument("--chapter", type=int, help="run only this chapter number")
    ap.add_argument("--from", dest="start", type=int, default=0, help="start at this chapter number")
    ap.add_argument("--pause", action="store_true", help="wait for Enter after each chapter")
    ap.add_argument("--no-color", action="store_true", help="no terminal colours")
    ap.add_argument("--quiet", action="store_true", help="print nothing (still writes the HTML page)")
    ap.add_argument("--retrain", action="store_true", help="train the Part B models again")
    ap.add_argument("--html", default=None,
                    help="where to save the page (default: mango_walkthrough.html, full runs only)")
    args = ap.parse_args()

    show.configure(color=not args.no_color and sys.stdout.isatty(), pause=args.pause, quiet=args.quiet)
    if args.retrain:
        os.environ["MANGO_RETRAIN"] = "1"

    failures = 0
    started = time.time()
    for name in CHAPTERS:
        number = int(name[2:4])
        if args.chapter is not None and number != args.chapter:
            continue
        if number < args.start:
            continue
        module = importlib.import_module(f"chapters.{name}")
        before = sum(1 for k, p in report._BLOCKS if k == "check" and not p[0])
        module.run()
        after = sum(1 for k, p in report._BLOCKS if k == "check" and not p[0])
        failures += after - before
        show.pause()

    full_run = args.chapter is None and args.start == 0
    html = args.html or (os.path.join(HERE, "mango_walkthrough.html") if full_run else None)
    if html:
        report.save(html)
    took = time.time() - started
    if not args.quiet:
        print()
        print(f" Done in {took:.1f} s. Checks that failed: {failures}.")
        if html:
            print(f" Walkthrough page saved to: {html}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
