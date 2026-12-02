"""Chapter 12 - Softmax, temperature, lucky draw (sampling), top-k, top-p."""

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 12
TITLE = "Softmax, temperature and the lucky draw"


def run():
    show.chapter(NUMBER, TITLE, "Stage 8 - Miro steps 19-20 (softmax, output probabilities)")
    words = split_words(story.QUESTION)
    tr = story.layer(words, share="chat", round_taken=True)
    logits = tr["logits"]
    W = story.WORDS

    show.step("Softmax: logits become percentages")
    top = logits.max()
    show.calc("1. how far behind the leader is each word?",
              *[f"   {W[i]:>7}: {logits[i] - top:7.1f}" for i in np.argsort(-logits)[:5]],
              "2. weight = e^(distance)  (every point behind divides by about 2.7)",
              *[f"   {W[i]:>7}: e^{logits[i] - top:.0f} = {np.exp(logits[i] - top):.5f}" for i in np.argsort(-logits)[:5]],
              "3. each weight / total weight")
    probs = ops.softmax(logits)
    order = np.argsort(-probs)
    show.bars([W[i] for i in order[:5]], probs[order[:5]], title="Output probabilities (temperature 1)")
    show.check(round(probs[W.index("yellow")] * 100) == 98, "yellow about 98% (97.7% - 'color' also takes 0.24%)")

    show.step("Temperature: divide the logits before softmax")
    temps = [0.0, 0.5, 1.0, 2.0]
    T_rows = np.stack([ops.temperature_softmax(logits, t) for t in temps])
    keep = [W.index(w) for w in ["yellow", "green", "blue", "color", "mango"]]
    show.matrix(100 * T_rows[:, keep], rows=[f"temperature {t}" for t in temps],
                cols=[W[i] for i in keep], decimals=2, title="Chance (%) of each word")
    show.say("Temperature 0 = always the top word. Higher temperature = flatter chances = more "
             "variety. It never changes WHICH word is on top.")

    show.step("The lucky draw: 100 tries at each temperature")
    rng = np.random.default_rng(7)
    counts = []
    for t in temps:
        p = ops.temperature_softmax(logits, t)
        picks = [ops.lucky_draw(p, rng) for _ in range(100)]
        counts.append([picks.count(i) for i in keep])
    show.matrix(np.array(counts), rows=[f"temperature {t}" for t in temps], cols=[W[i] for i in keep],
                decimals=0, title="How many times each word was picked (out of 100)")
    show.note("Claude's current models run at the default temperature 1.0; reasoning models from "
              "other companies also fix or recommend their sampling settings.", "chat")

    show.step("Removing junk before the draw: top-k and top-p")
    p2 = ops.temperature_softmax(logits, 2.0)
    pk = ops.top_k_filter(p2, 2)
    pp = ops.top_p_filter(p2, 0.9)
    show.matrix(100 * np.stack([p2[keep], pk[keep], pp[keep]]),
                rows=["temperature 2", "+ top-k (k=2)", "+ top-p (p=0.9)"], cols=[W[i] for i in keep],
                decimals=2, title="Chances after trimming the bag (%)")
    show.say("top-k keeps only the k most likely words. top-p keeps the most likely words until "
             "their chances add up to p. Both stop silly words from ever being drawn.")

    show.step("Pick the word, turn the roll number back into text")
    pick = int(np.argmax(probs))
    show.calc(f"argmax -> page {story.ROLL[W[pick]]} -> '{W[pick]}'")
    show.check(W[pick] == "yellow", "the answer is 'yellow'")
