"""Chapter 0 - The old way of preparing text, and what a Transformer keeps instead."""

from mango import show
from mango import preprocessing as pp
from mango.tokenizer import split_words

NUMBER = 0
TITLE = "Before the Transformer: the old way of preparing text"


def run():
    show.chapter(NUMBER, TITLE, "Unicode normalization, lowercasing, stopwords, stemming, lemmatization")
    show.say("Older NLP systems cleaned text a lot before using it. Transformers keep almost "
             "everything, because every detail can carry meaning. Let's run the old steps "
             "on real examples and see what each one throws away.")

    show.step("1. Unicode normalization (course lesson 27: NFKD and NFKC)")
    show.say("The same-looking text can be stored with different characters. Normalization "
             "makes them identical. NFC/NFD only join or split accents. NFKC/NFKD also "
             "replace 'fancy' look-alikes with plain characters.")
    examples = [("ligature fi", "ﬁne"), ("e + accent", "café"),
                ("full-width letters", "ｍａｎｇｏ"), ("superscript", "x²"),
                ("circled number", "①")]
    lines = []
    for name, text in examples:
        lines.append(f"{name:>18}: {text!r:14} ({len(text)} chars)  NFC={pp.normalize(text, 'NFC')!r:10} "
                     f"NFKC={pp.normalize(text, 'NFKC')!r}")
    show.calc(*lines)
    composed, decomposed = "café", "café"   # look the same, stored differently
    show.calc(f"'{composed}' composed   : {pp.code_points(composed)}",
              f"'{decomposed}' decomposed : {pp.code_points(decomposed)}",
              f"equal as stored?  {composed == decomposed}",
              f"equal after NFC?  {pp.normalize(composed, 'NFC') == pp.normalize(decomposed, 'NFC')}")
    show.note("Many real tokenizers still do this step (BERT's does NFD, some GPT-style ones do NFKC), "
              "because it removes meaningless differences without losing meaning.", "real")

    show.step("2. Lowercasing")
    show.calc("'Apple announced'  -> 'apple announced'   (the company becomes a fruit)",
              "'US citizens'      -> 'us citizens'       (the country becomes 'us')")
    show.say("Transformers usually keep capital letters: 'Apple' and 'apple' get different pieces "
             "and different meaning lists.")

    show.step("3. Removing stopwords")
    for s in ["The movie is good", "The movie is not good"]:
        show.calc(f"{s!r:28} -> {pp.remove_stopwords(split_words(s))}")
    show.say("Small words carry meaning ('not' flips the sentence), so Transformers keep every "
             "word. Our mango question keeps 'What', 'is', 'the', 'of' and even '?'.")

    show.step("4. Stemming: chop endings by rules")
    words = ["studies", "running", "better", "mice", "was", "mangoes", "played"]
    show.calc(*[f"{w:>9} -> {pp.stem(w)}" for w in words])
    show.say("Stems need not be real words ('studi', 'wa'). Fast, rough, and it throws away "
             "'one or many' and 'now or past'.")

    show.step("5. Lemmatization: look up the dictionary form")
    pairs = [("studies", "noun"), ("running", "verb"), ("better", "adj"), ("mice", "noun"),
             ("was", "verb"), ("mangoes", "noun"), ("meeting", "noun"), ("meeting", "verb")]
    show.calc(*[f"{w:>9} ({p:4}) -> {pp.lemmatize(w, p)}" for w, p in pairs])
    show.say("Always a real word, but it needs to know if the word is a noun or a verb.")

    show.step("What it would do to our mango answer")
    answer = "Ripe mangoes are yellow"
    show.calc(f"original    : {answer}",
              f"stemmed     : {' '.join(pp.stem(w) for w in answer.split())}",
              f"lemmatized  : ripe {pp.lemmatize('mangoes')} {pp.lemmatize('are', 'verb')} yellow")
    show.say("The meaning survives, but the grammar is gone. A Transformer has to WRITE proper "
             "sentences, so it keeps the words and lets its tokenizer cut them into pieces "
             "without throwing anything away (next chapter).")
    show.note("Stemming and lemmatization are still useful for keyword search and for older "
              "models that count words (bag-of-words, TF-IDF).", "real")
