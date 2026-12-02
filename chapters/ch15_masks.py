"""Chapter 15 - Masks: one-direction (GPT) vs both directions (BERT), and the two kinds of 'mask'."""

import numpy as np

from mango import ops, show, story
from mango.tokenizer import split_words

NUMBER = 15
TITLE = "Masks: no peeking ahead vs looking both ways"


def run():
    show.chapter(NUMBER, TITLE, "Course lesson 32 (bidirectional attention) + Miro step 12 (masked attention)")
    words = split_words(story.QUESTION)
    _, X = story.lookup(words)

    show.step("The 'no peeking ahead' mask (causal mask)")
    M = ops.causal_mask(7)
    show.matrix(M, rows=[f"{w} looks" for w in words], cols=words, decimals=0,
                title="Added to the scores before softmax: 0 = allowed, -inf = forbidden")
    show.say("e^(-inf) = 0, so forbidden words get exactly 0%. A word can see itself and the "
             "words before it, never the words after it - exactly like writing, where the next "
             "word doesn't exist yet.")

    show.step("Decoder (GPT, Claude) vs encoder (BERT): who can 'color' see?")
    causal = ops.attention(X, X, story.W_Q, story.W_K, story.W_V, mask=M, share="chat")
    both = ops.attention(X, X, story.W_Q, story.W_K, story.W_V, mask=None, share="chat")
    show.bars(words, causal["A"][3], title="'color' in a decoder (no peeking ahead)")
    show.bars(words, both["A"][3], title="'color' in an encoder (both directions)")
    show.check(both["A"][3][5] > 0.7 and causal["A"][3][5] == 0,
               "only the encoder lets 'color' find 'mango' (which comes after it)")
    show.matrix(both["A"], rows=[f"{w} looks" for w in words], cols=words,
                title="Encoder attention: every word may look at every word")
    show.say("Example from the chat: 'I went to the bank to deposit money'. To know which kind of "
             "bank, the word needs 'deposit money' - which comes AFTER it. Encoders (BERT) can do "
             "this; decoders only see the words before.")

    show.step("Two different things both called 'mask'")
    show.calc("[MASK] token     : a hidden word to guess   'the color of mango is [MASK] .'  (BERT training)",
              "masked attention : no peeking at later words (the -inf matrix above)        (GPT, decoders)")
    show.note("Chapter 21 trains a tiny BERT with [MASK] tokens, and chapter 22 a tiny "
              "encoder-decoder with cross attention (the decoder looks at the encoder's words; "
              "no 'no peeking' mask is needed there, the whole question is already known).", "chat")
