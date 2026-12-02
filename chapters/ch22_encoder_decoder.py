"""Chapter 22 - The full 2017 design: encoder reads, decoder writes, cross attention connects them."""

import numpy as np

from mango import data, ops, show, trace, trained

NUMBER = 22
TITLE = "Tiny encoder-decoder: the full Miro diagram, notes 1 to 21"


def run():
    show.chapter(NUMBER, TITLE, "Left tower reads the question, right tower writes the answer")
    model, history, seconds, loaded = trained.encdec()
    q_words = data.words_of(data.MANGO_QUESTION)
    src = data.VOCAB.encode(data.MANGO_QUESTION)
    start = data.VOCAB.stoi["[start]"]
    show.say(f"{'Loaded the saved model.' if loaded else f'Trained in {seconds:.1f} s.'} "
             f"It has {model.n_numbers()} numbers. The mango question was held back from training.")

    show.step("Notes 1-8: the ENCODER reads the question (both directions)")
    tr1 = trace.encdec(model, src, [start])
    for li, L in enumerate(tr1["enc_layers"], start=1):
        hd = L["att"]["heads"][0]
        show.matrix(hd["A"], rows=[f"{w} looks" for w in q_words], cols=q_words,
                    title=f"Encoder layer {li}, head 1: attention %")
    show.matrix(tr1["enc"], rows=q_words, cols=[f"n{j + 1}" for j in range(16)],
                title="Note 8 - encoder output: 7 enriched meaning lists, sent across to the decoder")
    to_mango = tr1["enc_layers"][0]["att"]["heads"][0]["A"][:, q_words.index("mango")]
    show.say(f"Look at encoder layer 1, head 1: on average the words put {100 * to_mango.mean():.0f}% of their "
             "attention on 'mango'. After that layer, almost EVERY word's list carries mango's "
             "information. Keep that in mind for the cross attention below.")

    show.step("Notes 9-17, round 1: the DECODER starts from [start]")
    show.calc("outputs so far = [start]   (nothing written yet)")
    for li, L in enumerate(tr1["dec_layers"], start=1):
        show.calc(f"decoder layer {li}, masked self-attention: [start] looks at "
                  f"{show.lst(L['att']['heads'][0]['A'][-1], 2)} (only itself - nothing else written yet)")
        for h, hd in enumerate(L["cross"]["heads"], start=1):
            show.bars(q_words, hd["A"][-1], title=f"Note 14 - decoder layer {li}, cross-attention head {h}: [start] looks at the question")
    show.say("Surprise: in cross attention, [start] does not need to look at 'mango' itself. The "
             "encoder already copied mango's information into the other words, so reading 'What' "
             "works too. Attention % tell you WHERE a word looks, not where the information "
             "originally came from - a lesson researchers who study real models know well.")
    p = tr1["probs"]
    order = np.argsort(-p)
    show.bars([data.VOCAB.itos[i] for i in order[:5]], p[order[:5]], title="Notes 18-20: linear, softmax, output probabilities")
    first = data.VOCAB.itos[int(order[0])]

    show.step("Note 21, round 2: 'yellow' goes back in at the bottom right")
    tr2 = trace.encdec(model, src, [start, data.VOCAB.stoi[first]])
    p2 = tr2["probs"]
    o2 = np.argsort(-p2)
    show.calc(f"outputs so far = [start] {first}",
              f"masked self-attention of '{first}': {show.lst(tr2['dec_layers'][0]['att']['heads'][0]['A'][-1], 2)} "
              "(it may look at [start] and itself)")
    show.bars([data.VOCAB.itos[i] for i in o2[:3]], p2[o2[:3]], title="Round 2 output probabilities")
    second = data.VOCAB.itos[int(o2[0])]
    show.check(first == "yellow" and second == "[stop]", f"answer: {first} {second}")
    check = model(np.array([src]), np.ones((1, len(src)), dtype=bool), np.array([[start]])).data[0, -1]
    show.check(np.allclose(check, tr1["logits"][-1]), "step-by-step trace = the training engine's answer")
    show.note("This is the design of the 2017 paper, T5 and Whisper (audio in the encoder, text out "
              "of the decoder). Chat models like GPT and Claude keep only the right tower.", "real")
