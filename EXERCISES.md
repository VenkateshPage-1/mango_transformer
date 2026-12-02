# Exercises: nail every concept with one mango

Every exercise has the same four parts:

1. **Guess first.** Write your guess down, even on paper. Guessing first is what makes it stick.
2. **Run.** Copy the command.
3. **You should see.** The important lines of the output.
4. **Why.** The concept the exercise proves.

**How to run a command**

- On a laptop: open a terminal in the `mango_transformer` folder and type the command. On Mac or Linux, write `python3` instead of `python` if `python` is not found.
- In Google Colab: put `!` in front, for example `!python playground.py --story`.

**The tiny world.** The trained models (Levels 3 to 6) know only 48 words: 25 things (mango, banana, lemon, corn, apple, cherry, tomato, strawberry, grape, plum, eggplant, sky, ocean, blueberry, grass, leaf, lime, cucumber, tangerine, carrot, pumpkin, coal, crow, snow, milk), 8 colours, and a few question words. Put spaces around `?` and `.`.

**The story model's meaning lists** (Level 1) have 5 numbers: `[food, colour, question, object, stop]`. For example mango = `[9, 6, 0, 10, 0]`, color = `[0, 10, 1, 2, 0]`, ? = `[0, 0, 9, 0, 0]`, yellow = `[3, 10, 0, 0, 0]`, blue = `[0, 10, 0, 0, 0]`.

---

## Level 1: the hand-made story model (chapters 2 to 13)

These are the numbers from our chat. You can check every one with pen and paper.

### 1.1 Replay our chat

**Guess first:** what share of its attention does `?` give to "color", and to "mango"?

**Run:** `python playground.py --story`

**You should see:**

```
? search list        = [1.0, 1.0, 0.0, 0.0, 0.0]
? listens            = color 40%, mango 60%
? takes              = [5.0, 8.0, 0.0, 7.0, 0.0]  (rounded, as in the chat)
new ?                = [5.0, 8.0, 9.0, 7.0, 0.0]
detectors (ReLU)     = [1.0, 0.0]
wanted poster        = [2.0, 10.0, 0.0, 0.0, 0.0]
logits               = yellow 106.0, green 102.0, blue 100.0, color 100.0
chances              = yellow 97.7%, green 1.8%, blue 0.2%, color 0.2%
answer               = yellow
```

**Do it by hand:**

- Match score = search list times label, number by number, then add up.
  - color: 1×0 + 1×10 + 0×1 + 0×2 = **10**
  - mango: 1×9 + 1×6 + 0×0 + 0×10 = **15**
  - every other word: 0
- Shares: 10 / 25 = **40%**, 15 / 25 = **60%**.
- Takes: 0.4 × `[0, 10, 1, 2, 0]` + 0.6 × `[9, 6, 0, 10, 0]` = `[5.4, 7.6, 0.4, 6.8, 0]`, which rounds to `[5, 8, 0, 7, 0]`.
- Add: ? was `[0, 0, 9, 0, 0]`, so the new ? is `[5, 8, 9, 7, 0]`.

**Why:** this is all of attention in one example. Search list × labels gives scores. Scores become shares. The shares mix the contents. The mix is added to the word.

### 1.2 What did rounding change?

**Run:** `python playground.py --story --exact`

**You should see:** `? takes = [5.4, 7.6, 0.4, 6.8, 0.0]`, logits `yellow 103.2, green 98.4`, and yellow 99.0%.

**Why:** the chat rounded to keep the arithmetic easy. The answer does not change: small changes in the numbers rarely change the winner. Computers never round like this.

### 1.3 Make mango forget it is a food

**Guess first:** mango's list becomes `[0, 6, 0, 10]` (food = 0). Still yellow?

**Run:** `python playground.py --story --mango 0,6,0,10`

**You should see:** `answer = blue` (blue 96.0%, yellow 0.0%).

**Why:** in our 5-number book, yellow is the only colour with a big food number (yellow `[3, 10, 0, 0, 0]`, blue `[0, 10, 0, 0, 0]`). In 1.1, the poster's food number (2) gave yellow its lead: 3 × 2 = 6 extra points, 106 against 100. Without mango's food, the poster's food number turns negative (−3.3), and the colour with the least food wins: blue. The model can only use what the meaning lists hold. (Real lists have hundreds of numbers, so "mango is yellow" can be stored much more exactly. Level 3 shows a trained model.)

### 1.4 Make mango forget its colour

**Run:** `python playground.py --story --mango 9,0,0,10`

**You should see:** `? listens = color 53%, mango 47%`, and the answer is still yellow, but only 74.1% (with "color" at 22.3%).

**Why:** mango's colour number (6) did two jobs. It made `?` listen more to mango, and it pushed the poster towards colour words. Without it, the poster is less sure. But the food number still points to yellow.

### 1.5 Who decides what `?` searches for? The Query table

**Guess first:** the "question" row of the Query table W_Q is `[0.111, 0.111, 0, 0, 0]`. Change it to search only for colour: `[0, 0.111, 0, 0, 0]`. Who wins?

**Run:** `python playground.py --story --question-row 0,0.111,0,0,0`

**You should see:**

```
? search list        = [0.0, 1.0, 0.0, 0.0, 0.0]
? listens            = color 62%, mango 37%
chances              = blue 46.5%, green 34.4%, yellow 18.9%, color 0.2%
answer               = blue
```

**Why:** the search list is ?'s meaning list times the Query table: `[0, 0, 9, 0, 0]` × W_Q = 9 × (the question row). Change one row, and `?` searches for different things, takes different information, and gives a different answer. This is your question from the chat, "who creates [1, 1, 0, 0]?": the Query table makes the search list, and **training** makes the Query table (Level 6).

### 1.6 Search only for food

**Run:** `python playground.py --story --question-row 0.111,0,0,0,0`

**You should see:** `? listens = mango 100%` and `answer = mango`.

**Why:** `?` copies mango completely, so the poster looks like mango, and the word that best matches the poster is mango itself. Attention decides **what** gets copied. A model that only copies the thing just repeats the thing.

### 1.7 Double the search list

**Guess first:** the row `[0.222, 0.222, 0, 0, 0]` doubles the search list to `[2, 2, 0, 0, 0]`. Do the shares change?

**Run:** `python playground.py --story --question-row 0.222,0.222,0,0,0`

**You should see:** exactly the same as 1.1: color 40%, mango 60%, yellow.

**Why:** the scores double (20 and 30), but 20 / 50 is still 40% and 30 / 50 is still 60%. The chat's "score / total" ignores size. Real softmax does not, as the next exercise shows.

### 1.8 Real softmax breaks the hand-made tables

**Run:** `python playground.py --story --softmax`

**You should see:** `? listens = color 10%, mango 90%` and `answer = mango`.

**Why:** softmax uses e^score, which stretches differences. Scores 10 and 15 (divided by √5 to 4.47 and 6.71) become 10% and 90%. Our tables were tuned by hand for "score / total". With real softmax they fail. That is why real models **learn** their tables (chapters 17 and 18, and Level 6).

### 1.9 Softmax listens to everyone a little

**Run:** `python playground.py --story --softmax --question-row 0.02,0.02,0,0,0`

**You should see:** `? listens = What 9%, is 9%, the 9%, color 21%, of 9%, mango 32%, ? 9%`. The answer is still yellow, but only 48.6%.

**Why:** with "score / total", a word with score 0 gets 0%. With softmax, e^0 = 1, so every word gets some share. Small scores spread attention out; big scores focus it.

### 1.10 Seat lists and negative numbers

**Run:** `python playground.py --story --seats`, then `python playground.py --story --softmax --seats`

**You should see:** first `simple shares need scores that are >= 0 (softmax does not)`; then `? listens = color 3%, mango 97%` and `answer = mango`.

**Why:** seat lists are made of sin and cos, which can be negative, so some scores become negative. "Score / total" cannot share out a negative score (what is −2/25 of attention?). e^score is always positive, so softmax works with any score: one more reason real models use it. (The hand-made tables were never tuned for seats, so the answer breaks again.)

---

## Level 2: one box at a time, in Python (chapters 0, 1, 3, 6, 9, 12, 15)

Start Python in the project folder (type `python`; in Colab, use a code cell) and paste each block. Paste this line once first:

```python
import numpy as np
from mango import ops
```

### 2.1 Pieces for unknown words (chapter 1)

**Guess first:** how will "pineapple" be cut?

```python
from mango.tokenizer import PieceTokenizer
tok = PieceTokenizer({"mango": 4973, "##es": 288, "##lic": 5521, "##ious": 6022})
for word in ["mangoes", "mangolicious", "pineapple"]:
    pieces = tok.tokenize(word)
    print(word, pieces, tok.roll_numbers(pieces))
```

**You should see:**

```
mangoes ['mango', '##es'] [4973, 288]
mangolicious ['mango', '##lic', '##ious'] [4973, 5521, 6022]
pineapple ['p', '##i', '##n', '##e', '##a', '##p', '##p', '##l', '##e'] [1012, 2005, ...]
```

**Why:** no word is ever unknown. It is cut into the longest pieces the list has, down to single letters if needed. "pineapple" is not in our tiny list, so it is spelled letter by letter. Real lists have 30,000 to 200,000 pieces, so common words are a single piece.

### 2.2 Stemming and lemmatization (chapter 0)

```python
from mango import preprocessing as pp
print([pp.stem(w) for w in ["mangoes", "ripening", "colours", "studies"]])
print(pp.lemmatize("mangoes"), pp.lemmatize("are", "verb"), pp.lemmatize("better", "adj"))
print(pp.remove_stopwords(["What", "is", "the", "color", "of", "mango", "?"]))
```

**You should see:**

```
['mangoe', 'ripen', 'colour', 'studi']
mango be good
['color', 'mango', '?']
```

**Why:** stemming chops endings by rules, so the results are often not real words ("mangoe", "studi"). Lemmatizing looks up the dictionary form ("are" becomes "be", "better" becomes "good"). Removing stop words throws away "What" and "is", which is fine for a search engine but bad for a Transformer: "What" tells it this is a question. Transformers use neither; they use pieces (2.1).

### 2.3 Softmax against "score / total" (chapter 6)

```python
scores = np.array([4.0, 6.0])
print(ops.simple_shares(scores))          # the chat's way
for times in [1, 2, 3, 10]:
    print(times, np.round(ops.softmax(scores * times), 3))
```

**You should see:**

```
[0.4 0.6]
1 [0.119 0.881]
2 [0.018 0.982]
3 [0.002 0.998]
10 [0. 1.]
```

**Why:** the bigger the scores, the more softmax becomes all-or-nothing. Long lists (64 to 128 numbers per head) make big scores, so attention divides by √d first, to stop softmax from snapping onto one word.

### 2.4 Temperature never changes the winner (chapter 12)

```python
logits = np.array([106.0, 102.0, 100.0, 100.0])     # yellow, green, blue, color
for t in [0.5, 1, 2, 5, 100]:
    print(t, np.round(100 * ops.temperature_softmax(logits, t), 1))
```

**You should see:**

```
0.5 [100.   0.   0.   0.]
1 [97.7  1.8  0.2  0.2]
2 [81. 11.  4.  4.]
5 [48.7 21.9 14.7 14.7]
100 [26.  25.  24.5 24.5]
```

**Why:** temperature divides the logits before softmax. Yellow always has the biggest chance, but at high temperature the others get a real chance in the lucky draw. This answers your chat question: temperature changes the **chances**; the lucky draw then sometimes picks a word that is not on top.

### 2.5 top-k and top-p (chapter 12)

```python
p = np.array([0.50, 0.30, 0.15, 0.05])
print(np.round(ops.top_k_filter(p, 2), 3))
print(np.round(ops.top_p_filter(p, 0.75), 3))
print(np.round(ops.top_p_filter(p, 0.9), 3))
```

**You should see:** `[0.625 0.375 0. 0.]`, `[0.625 0.375 0. 0.]`, `[0.526 0.316 0.158 0.]`

**Why:** both throw away unlikely words before the lucky draw, then share 100% among the words that are left. top-k keeps a fixed number of words. top-p keeps words until their chances add up to p.

### 2.6 Seat lists do not depend on sentence length (chapter 3)

```python
print(np.round(ops.sinusoidal_positions(7, 4)[6], 3))      # seat 6 in a 7-word question
print(np.round(ops.sinusoidal_positions(100, 4)[6], 3))    # seat 6 in a 100-word question
```

**You should see:** the same list twice: `[-0.279  0.96   0.06   0.998]` (as on the Miro board).

**Why:** the recipe only uses the seat number. The 6th word gets the same seat list whether the question has 7 words or 100 (your question from the chat).

### 2.7 The "no peeking" mask (chapter 15)

```python
print(ops.causal_mask(4))
```

**You should see:** 0 on and below the diagonal, −1e9 (minus a billion) above it.

**Why:** a score plus minus a billion becomes 0% after softmax. Row = the word that looks, column = the word it looks at. Word 1 cannot see words 2 to 4, word 2 cannot see words 3 and 4, and so on.

### 2.8 Norm keeps the pattern, removes size and shift (chapter 9)

```python
x = np.array([2.0, 10.0, 0.0, 0.0])
for v in [x, x * 10, x + 5]:
    print(np.round(ops.layer_norm(v)["out"], 3))
```

**You should see:** the same line three times: `[-0.243  1.698 -0.728 -0.728]`

**Why:** LayerNorm subtracts the list's average and divides by its spread. Making a list 10 times bigger, or adding 5 to every number, does not change its shape, so Norm gives the same result. However many layers you stack, the numbers stay in a calm range.

### 2.9 Pen-and-paper challenge: what does "color" listen to?

In the story model, "color" can see What, is, the, and itself (no peeking ahead).

- color's list `[0, 10, 1, 2, 0]` times the Query table gives the search list `[1.11, 0.31, 0, 1, 0]`. (Its colour row × 10, plus its question row × 1, plus its object row × 2.)
- Score it against the labels: What `[0, 0, 10, 0, 0]`, is `[0, 0, 3, 0, 0]`, the `[0, 0, 0, 1, 0]`, color `[0, 10, 1, 2, 0]`.

**Answer:** What 0, is 0, the 1.0, color 0.31×10 + 1×2 = 5.11. Total 6.11, so **the 16%, color 84%**. Check it in Python:

```python
from mango import story
from mango.tokenizer import split_words
A = story.layer(split_words(story.QUESTION), round_taken=False)["att"]["A"]
print(np.round(A[3], 3))      # row 3 = the word 'color'
```

---

## Level 3: the trained GPT (chapters 19 and 20)

This model started as random numbers and learned from about 100 sentences.

### 3.1 Ask the mango question

**Run:** `python playground.py "What is the color of mango ?"`

**You should see:**

```
layer 1 head 1: last word looks at 'mango' 99%, 'is' 0%
layer 1 head 2: last word looks at 'mango' 86%, '?' 9%
layer 2 head 1: last word looks at 'What' 94%, '?' 6%
layer 2 head 2: last word looks at 'What' 43%, 'is' 19%
next-word chances: yellow 99.9%, ...
answer: yellow [stop]
```

**Why:** nobody told the heads to look at mango. They learned it, because looking at the thing is the only way to guess its colour. And this exact sentence was **left out of training**: the model saw mango only in the other three ways of asking, and still answers.

### 3.2 Other things, other ways of asking

**Run:** `python playground.py "What is the colour of the lime ?"` and `python playground.py "Which color is the mango ?"`

**You should see:** `green [stop]` and `yellow [stop]`.

**Why:** the model learned the pattern, not just the sentences: find the thing, recall its colour, then stop.

### 3.3 Temperature in a real model

**Run:** `python playground.py "What color is banana ?" --temperature 2 --samples 20`, then the same with `--temperature 0.5`

**You should see** (your counts will differ, because it is a lucky draw): mostly yellow at temperature 2, for example `{'yellow': 17, 'carrot': 1, 'white': 1, 'green': 1}`; all 20 yellow at temperature 0.5.

**Why:** at temperature 1, yellow has 99.9%. Temperature 2 flattens the chances, so rare words sometimes win the draw. That is "more creative": not smarter, just less predictable. Run it a few times: now and then you may even see `[pad]`, a filler piece that is not a word at all. High temperature gives every piece a chance, even nonsense. That is why real chatbots combine temperature with top-p (exercise 2.5), which throws the nonsense away before the draw.

### 3.4 A word outside the vocabulary

**Run:** `python playground.py "What is the color of mangoes ?"`

**You should see:** `Unknown words: ['mangoes']`

**Why:** this tiny model uses whole words as its pieces (48 of them), so a new word has no roll number. Real models use word pieces (exercise 2.1), so "mangoes" becomes "mango" + "##es".

### 3.5 The whole GPT on one page

**Run:** `python one_page_gpt.py` and `python one_page_gpt.py "What color is crow ?"`

Then open `one_page_gpt.py` and find:

1. the line that makes the "no peeking" mask
2. the line that divides the scores by √dk
3. the two "Add & Norm" lines
4. the line where only the **last** word's list is used to score every word
5. the line that picks the top word (temperature 0)

**Answers:**

1. `no_peeking = np.triu(...)` in `attention()`
2. `scores = Q[:, s] @ K[:, s].T / np.sqrt(dk)`
3. the two `x = layer_norm(x + ...)` lines in `decoder_layer()`
4. `logits = x[-1] @ M["out_W"] + M["out_b"]` in `gpt()`
5. `pick = int(np.argmax(chances))` in `answer()`

---

## Level 4: switch boxes off (chapter 23)

### 4.1 Which boxes does the mango answer need?

**Guess first:** which of these break "yellow": no seat lists, no mask, no attention, no feed forward, no Add, no Norm?

**Run:** `python knockout.py`

**You should see:** four rows marked BROKEN: no-attention gives `white`, no-ff gives `yellow blue` (it forgets to stop), no-add gives `purple`, no-layer-1 gives `red`. Every other row still says `yellow [stop]`.

### 4.2 One question can be lucky

**Run:** `python knockout.py --all-things`

**You should see** (right answers out of 100):

| switched off | right | switched off | right |
|---|---|---|---|
| none | 100 | no-add | 15 |
| no-seats | 69 | no-norm | 89 |
| no-mask | 90 | L1H1 | 47 |
| no-scale | 93 | L1H2 | 55 |
| flat-attention | 21 | L2H1 | 100 |
| no-attention | 8 | L2H2 | 48 |
| no-ff | 58 | no-layer-1 / no-layer-2 | 29 / 42 |

**Why:**

- **Attention must look** (no-attention: 8). The `?` never sees the thing, so it can only be right by luck.
- **Attention must choose** (flat-attention: 21). Listening to every word equally drowns the thing in "What", "is", "the".
- **The Add is vital** (no-add: 15). Every box writes a small correction that is *added*. Without the Add, the correction replaces the word's list, and the word's meaning is lost.
- **One head is a spare** (L2H1: 100). Removing it costs nothing. Big models have many such heads.

### 4.3 Spare for mango, vital for lime

**Run:** `python knockout.py L1H1`, then `python knockout.py L1H1 "What color is lime ?"`

**You should see:** mango is still `yellow [stop]`; lime becomes `red [stop]`.

**Why:** for mango both layer-1 heads find the thing, so one can stand in for the other. For lime, head 2 also looks at "lime" (52%) but cannot carry what is needed. Where a head looks is not the same as how much it helps.

---

## Level 5: BERT and encoder-decoder (chapters 21 and 22)

### 5.1 Fill in the blank

**Run:** `python playground.py --bert "the color of mango is [MASK] ."`

**You should see:** `[MASK] = yellow 99.9%`. Try also `"[MASK] is the color of the sky ."` (blue) and `"the color of crow is [MASK] ."` (black).

**Why:** BERT reads in both directions (no "no peeking" mask) and fills the blank. This is the "fill in the blank with yellow" from your request.

### 5.2 A trap: what was BERT trained to hide?

**Guess first:** in `"the [MASK] of mango is yellow ."` the right word is "color". What will BERT say?

**Run:** `python playground.py --bert "the [MASK] of mango is yellow ."`

**You should see:** `[MASK] = yellow 99.8%`

**Why:** in training, only colour words were ever hidden, so BERT learned "the blank is always a colour". A model only knows the kind of task it was trained on. Real BERT hides 15% of **all** pieces, which is why it can fill any blank.

### 5.3 Encoder-decoder

**Run:** `python playground.py --encdec "Which color is the plum ?"`

**You should see:** `answer: purple [stop]`

**Why:** the encoder reads the question in both directions. The decoder writes the answer one word at a time, starting from `[start]`, and uses cross attention to look back at the encoder's lists.

---

## Level 6: training makes the tables (chapter 18)

### 6.1 Watch a random Query table learn

**Run:** `python playground.py --train-story query`

**You should see:**

```
step   0: loss  13.816   after '?': What    ( 99.9%)   after 'yellow': [stop]
step   5: loss   3.279   after '?': blue    ( 89.4%)   after 'yellow': [stop]
step  10: loss   0.001   after '?': yellow  ( 99.7%)   after 'yellow': [stop]
...
? listens at the end : color 31%, mango 69%
? search list        : [-0.36, 1.59, -4.96, 0.8, -3.36]
```

**Why:** the loss measures how surprised the model was by the right answer. Every step nudges the Query table a little to make the loss smaller. The learned search list is not our `[1, 1, 0, 0]`, but it does the same job: `?` ends up listening to color and mango (31% and 69%). Many different tables can solve the same problem, and training finds one of them.

### 6.2 Another random start

**Run:** `python playground.py --train-story query --seed 3`

**You should see:** a different path (What, then mango at step 10, then blue, then yellow from step 100), ending with color 29% and mango 66%.

**Why:** a different random start gives a different path to the same place. The loss can even go **up** for a while (step 10: 13.7). Training is not a smooth slide.

### 6.3 Let training build the detectors

**Run:** `python playground.py --train-story ff --seed 1`

**You should see:** the answer goes mango, blue, [stop], then yellow from step 50. The learned det1 message is `[-0.07, 0.58, -0.63, -0.81, 0.09]`.

**Why:** compare it with our hand-made message `[-3, 2, -9, -7, 0]`. The signs match for food, colour, question and object: "become more of a colour word, less of a question, less of an object". Training rediscovered the idea behind `[2, 10, 0, 0]` from random numbers.

---

## Level 7: go further

- **Run every chapter in order:** `python run_all.py --pause` (press Enter after each chapter).
- **Retrain the three models from scratch:** `python run_all.py --retrain --from 19`. It takes about 10 seconds. Training is repeatable, so you get exactly the same numbers as in these exercises.
- **Type attention yourself.** One head of attention is six lines:

```python
def my_attention(X, Wq, Wk, Wv):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv                      # search lists, labels, contents
    scores = Q @ K.T / np.sqrt(K.shape[1])                # match scores, scaled
    scores = scores + np.triu(np.full(scores.shape, -1e9), k=1)   # no peeking ahead
    A = np.exp(scores - scores.max(axis=1, keepdims=True))
    A = A / A.sum(axis=1, keepdims=True)                  # softmax: each row adds up to 100%
    return A @ V                                          # take information
```

  Now build multi-head attention from it, with the trained GPT's own tables. Head 1 uses the first 8 columns of each table, head 2 the last 8. Put the two heads side by side (concat), then mix them with W_O:

```python
import one_page_gpt as g
M, vocab = g.load()
rolls = [vocab.stoi[w] for w in "What is the color of mango ?".split()]
X = M["book"][rolls] + g.seat_lists(len(rolls), 16)       # records book + seat lists
W = M["layers"][0]                                        # layer 1's tables
h1 = my_attention(X, W["Wq"][:, :8], W["Wk"][:, :8], W["Wv"][:, :8])
h2 = my_attention(X, W["Wq"][:, 8:], W["Wk"][:, 8:], W["Wv"][:, 8:])
mine = np.concatenate([h1, h2], axis=1) @ W["Wo"] + W["bo"]
print(np.allclose(mine, g.attention(X, W, 2)))           # True: you just built multi-head attention
```
