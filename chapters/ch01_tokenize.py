"""Chapter 1 - Cut the question into pieces and give each piece its roll number."""

from mango import show, story
from mango.tokenizer import PieceTokenizer, learn_bpe, split_words

NUMBER = 1
TITLE = "Cut into pieces, give roll numbers (tokenizer)"


def run():
    show.chapter(NUMBER, TITLE, "Miro note 1 - 'Inputs: cut into pieces, give roll numbers'")
    show.say("A computer can only calculate with numbers. Step one is to cut the text into "
             "pieces (tokens) and look up each piece's roll number in a fixed list.")

    show.step("Our question, cut into pieces")
    words = split_words(story.QUESTION)
    show.calc(f"text   : {story.QUESTION}",
              f"pieces : {' | '.join(words)}",
              f"count  : {len(words)} pieces")

    show.step("Each piece gets its roll number (its page in the records book)")
    show.matrix([[story.ROLL[w]] for w in words], rows=words, cols=["roll number"], decimals=0,
                title="Roll numbers of the question")
    show.note("These are the made-up roll numbers from our chat: What=2061, is=374, the=279, "
              "color=1933, of=315, mango=4973, ?=30. Real tokenizers have about 30,000-200,000 pieces.", "chat")
    show.check([story.ROLL[w] for w in words] == [2061, 374, 279, 1933, 315, 4973, 30],
               "roll numbers match the chat: 2061, 374, 279, 1933, 315, 4973, 30")

    show.step("Words that are not in the list get cut into smaller pieces")
    tok = PieceTokenizer({"mango": 4973, "##lic": 5521, "##ious": 6022, "un": 2140,
                          "##happi": 7101, "##ness": 2791, "play": 2377, "##ing": 2075,
                          "cap": 6178, "##gem": 9017, "##ini": 5498, "What": 2061})
    lines = []
    for text in ["mangolicious", "unhappiness", "playing", "capgemini", "zxq"]:
        pieces = tok.tokenize(text)
        lines.append(f"{text:>13} -> {' + '.join(pieces):28} roll numbers {tok.roll_numbers(pieces)}")
    show.calc(*lines)
    show.say("'##' means 'this piece continues a word' (BERT's way of marking it). Nothing is "
             "thrown away: 'playing' keeps both 'play' and '##ing', unlike stemming.")

    show.step("Where do the pieces come from? Byte-Pair Encoding learns them")
    corpus = ["mango"] * 6 + ["mangoes"] * 4 + ["man"] * 3 + ["go"] * 5 + ["going"] * 3 + ["playing"] * 4 + ["play"] * 3
    merges, spelled = learn_bpe(corpus, n_merges=8)
    show.say("Start with single letters. Repeatedly glue the most common neighbouring pair "
             "into a new piece. After a few rounds, frequent words become single pieces.")
    show.calc(*[f"merge {i + 1}: '{a}' + '{b}' -> '{a + b}'   (seen {f} times)"
                for i, (a, b, f) in enumerate(merges)])
    show.calc(*[f"{w:>8} is now spelled: {' '.join(spelled[w])}" for w in ["mango", "mangoes", "going", "playing"]])
    show.note("GPT-style tokenizers are built exactly like this, on huge amounts of text, with tens "
              "of thousands of merges. Then the list is frozen: same pieces, same roll numbers forever.", "real")
