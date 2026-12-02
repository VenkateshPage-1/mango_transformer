"""Chapter 25 - The big picture: every box, where it is in the code, and what you saw."""

from mango import show

NUMBER = 25
TITLE = "The big picture: every box of the Transformer in one place"

MAP = [
    ("Inputs / tokenizer", "1, 9", "0, 1", "tokenizer.py  split_words, PieceTokenizer, learn_bpe"),
    ("Input / output embedding", "2, 10", "2, 20", "story.lookup, nn.Embedding (the records book)"),
    ("Positional encoding", "3, 11", "3, 16, 20", "ops.sinusoidal_positions, rope_rotate, alibi_bias"),
    ("Q, K, V tables (Linear)", "4, 12, 14", "4, 18, 20", "story.W_Q / W_K / W_V, nn.MultiHeadAttention.Wq/Wk/Wv"),
    ("Match scores (dot product)", "4, 12, 14", "5, 20", "ops.attention: scores = Q @ K.T"),
    ("Scale + mask + softmax", "4, 12, 14", "6, 15, 20", "ops.attention: / sqrt(d), + mask, softmax"),
    ("Take information (x V)", "4, 12, 14", "7, 20", "ops.attention: taken = A @ V"),
    ("Multi-head: concat + W_O", "4, 12, 14", "8, 20", "ops.multi_head, nn.MultiHeadAttention.Wo"),
    ("Add & Norm", "5, 7, 13, 15, 17", "9, 20", "ops.layer_norm, nn.LayerNorm"),
    ("Feed forward", "6, 16", "10, 18, 20", "ops.feed_forward, nn.FeedForward"),
    ("Linear -> logits", "18", "11, 20", "story.logits_for, model.head"),
    ("Softmax, temperature, sampling", "19, 20", "12, 20", "ops.softmax, temperature_softmax, top_k/top_p"),
    ("The loop (next round)", "21", "13, 20, 22", "story.generate, trace.gpt_cached_step"),
    ("KV cache", "-", "14, 20, 24", "trace.gpt_cached_step"),
    ("Training", "-", "17, 18, 19", "autograd.py, story_training.py, nn.Adam, trained.py"),
    ("Encoder only (BERT, MLM)", "left tower", "21", "nn.TinyBERT"),
    ("Encoder-decoder (cross attention)", "both towers", "22", "nn.TinyEncDec"),
    ("Switch boxes off (ablation)", "all boxes", "23", "knockout.py"),
    ("Shapes and sizes", "-", "24", "one_page_gpt.py (the whole GPT on one page)"),
]


def run():
    show.chapter(NUMBER, TITLE, "Map: Miro note -> chapter -> code")
    show.calc(f"{'box':34} {'Miro notes':17} {'chapters':11} code",
              "-" * 110,
              *[f"{a:34} {b:17} {c:11} {d}" for a, b, c, d in MAP])
    show.step("The whole journey in one line")
    show.calc("text -> pieces -> roll numbers -> records book -> + seat lists",
              "   -> [ Q,K,V -> scores -> /sqrt(d) + mask -> softmax -> take -> concat -> W_O -> Add & Norm",
              "        -> detectors -> ReLU -> messages -> Add & Norm ]  x N layers",
              "   -> last word's list -> Linear (score every word) -> softmax -> pick -> next round")
    show.step("What you have seen with your own numbers")
    show.say("Part A (chapters 0-16): the chat's hand-made model, every number checkable by hand: "
             "40% / 60%, [5, 8, 9, 7], [2, 10, 0, 0], 106 / 102 / 100, yellow, then [stop].\n\n"
             "The bridge (chapters 17-18): the hand-made tables break with real softmax, and "
             "training repairs them - you watched a random Query table become a search list, and "
             "random detectors rediscover the [2, 10, 0, 0] idea.\n\n"
             "Part B (chapters 19-24): three real Transformers that started as random numbers, "
             "learned from about 100 sentences, and answered a mango question they had never "
             "seen - with attention heads discovering by themselves that they should look at the "
             "thing being asked about. Then you switched boxes off one at a time and saw that each "
             "one earns its place: without the Add, or without attention choosing, the model breaks.")
    show.note("Next: read one_page_gpt.py (the whole GPT in about 100 lines), ask your own "
              "questions with playground.py, and work through EXERCISES.md.", "chat")
