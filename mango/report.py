"""
report.py - collects everything the chapters print and turns it into one
self-contained HTML page (mango_walkthrough.html).

You never need to call this file yourself: every helper in show.py writes to
the console AND adds a block here. run_all.py saves the page at the end.

The page has no outside dependencies (no internet, no JavaScript libraries),
so it opens on any phone or laptop browser.
"""

import html
import math

import numpy as np

_BLOCKS = []          # list of (kind, payload) in the order they were added
_CHAPTERS = []        # list of (anchor, number, title) for the table of contents


def reset():
    """Forget everything collected so far (used by tests)."""
    _BLOCKS.clear()
    _CHAPTERS.clear()


# ----------------------------------------------------------------------------
# Adding blocks (called by show.py)
# ----------------------------------------------------------------------------

def chapter(number, title, subtitle=""):
    anchor = f"ch{number}"
    _CHAPTERS.append((anchor, number, title))
    _BLOCKS.append(("chapter", (anchor, number, title, subtitle)))


def step(title):
    _BLOCKS.append(("step", title))


def say(text):
    _BLOCKS.append(("say", text))


def note(text, kind):
    _BLOCKS.append(("note", (text, kind)))


def calc(lines):
    _BLOCKS.append(("calc", list(lines)))


def matrix(M, rows, cols, title, decimals, highlight_rows, highlight_cells):
    _BLOCKS.append(("matrix", (np.array(M, dtype=float), rows, cols, title,
                               decimals, highlight_rows or [], highlight_cells or [])))


def bars(labels, values, title, as_percent):
    _BLOCKS.append(("bars", (list(labels), list(values), title, as_percent)))


def check(ok, message):
    _BLOCKS.append(("check", (bool(ok), message)))


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------

_CSS = """
:root { --ink:#1a1a1a; --body:#3d3d3a; --muted:#73726c; --line:#e7e5dc;
        --paper:#ffffff; --tint:#f7f6f1; --amber:#ef9f27; --blue:#378add;
        --green:#3b6d11; --red:#a32d2d; }
* { box-sizing: border-box; }
body { margin:0; font-family: -apple-system, "Segoe UI", Roboto, "Noto Sans", sans-serif;
       color: var(--body); background: var(--tint); line-height: 1.6; }
main { max-width: 980px; margin: 0 auto; padding: 24px 16px 80px; }
h1 { color: var(--ink); font-size: 28px; margin: 8px 0 4px; }
.lead { color: var(--muted); margin: 0 0 20px; }
nav.toc { background: var(--paper); border:1px solid var(--line); border-radius: 12px;
          padding: 12px 16px; margin-bottom: 24px; }
nav.toc ol { margin: 6px 0 0; padding-left: 22px; }
nav.toc a { color: var(--ink); text-decoration: none; }
nav.toc a:hover { text-decoration: underline; }
section.chapter { background: var(--paper); border:1px solid var(--line); border-radius: 16px;
                  padding: 18px 18px 8px; margin: 22px 0; }
section.chapter h2 { color: var(--ink); font-size: 22px; margin: 0 0 2px; }
section.chapter .sub { color: var(--muted); margin: 0 0 10px; }
h3 { color: var(--ink); font-size: 17px; margin: 20px 0 6px; }
p { margin: 8px 0; }
.note { border-radius: 10px; padding: 8px 12px; margin: 10px 0; font-size: 15px; }
.note.chat { background:#fff5ed; border:1px solid #f8d3af; }
.note.miro { background:#f4f2fd; border:1px solid #dedaff; }
.note.real { background:#eaf9ef; border:1px solid #adf0c7; }
.note.warn { background:#fff0f0; border:1px solid #ffc6c6; }
.note b.tag { display:inline-block; font-size:12px; letter-spacing:.02em; margin-right:6px; }
pre.calc { background:#f7f7f7; border:1px solid var(--line); border-radius:10px; padding:10px 12px;
           overflow-x:auto; font-size: 14px; line-height: 1.5; margin: 10px 0; }
.mtitle { font-weight: 600; color: var(--ink); margin: 12px 0 4px; font-size: 15px; }
.mwrap { overflow-x: auto; margin-bottom: 8px; }
table.m { border-collapse: separate; border-spacing: 2px; font-variant-numeric: tabular-nums;
          font-size: 13px; }
table.m th { font-weight: 600; color: var(--muted); padding: 3px 6px; text-align: center;
             white-space: nowrap; }
table.m th.r { text-align: right; color: var(--ink); }
table.m td { padding: 4px 7px; text-align: right; border-radius: 4px; min-width: 44px;
             color: var(--ink); white-space: nowrap; }
table.m tr.hl th.r { background:#fff6b6; border-radius:4px; }
table.m td.hc { outline: 2px solid #1a1a1a; }
.bars { margin: 8px 0 12px; }
.bar { display:flex; align-items:center; gap:8px; margin: 3px 0; font-size: 14px; }
.bar .lab { width: 140px; text-align: right; color: var(--ink); white-space: nowrap;
            overflow: hidden; text-overflow: ellipsis; }
.bar .track { flex:1; background:#f1efe8; border-radius: 6px; height: 18px; position: relative; }
.bar .fill { background: var(--amber); height: 18px; border-radius: 6px; }
.bar .val { width: 72px; font-variant-numeric: tabular-nums; }
.check { margin: 6px 0; font-size: 14px; }
.check.ok { color: var(--green); }
.check.bad { color: var(--red); font-weight: 600; }
footer { color: var(--muted); font-size: 13px; text-align: center; margin-top: 30px; }
@media (max-width: 600px) {
  main { padding: 12px 8px 60px; }
  h1 { font-size: 24px; }
  section.chapter { padding: 14px 12px 6px; border-radius: 12px; margin: 16px 0; }
  section.chapter h2 { font-size: 20px; }
  pre.calc { font-size: 12px; padding: 8px 10px; }
  table.m { font-size: 12px; }
  table.m td { min-width: 38px; padding: 3px 5px; }
  .bar .lab { width: 104px; }
  .bar .val { width: 60px; }
}
"""


def _fmt(x, decimals):
    if x == -math.inf or x < -1e8:
        return "&minus;&infin;"
    if x == math.inf:
        return "&infin;"
    s = f"{x:.{decimals}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s.replace("-", "&minus;")


def _cell_color(x, scale):
    if not np.isfinite(x):
        return "#e7e7e7"
    if scale <= 0:
        return "#fafafa"
    a = min(abs(x) / scale, 1.0) * 0.85 + 0.05 if x != 0 else 0.0
    if x > 0:
        return f"rgba(239,159,39,{a:.3f})"
    if x < 0:
        return f"rgba(55,138,221,{a:.3f})"
    return "#fafafa"


def _render_matrix(payload):
    M, rows, cols, title, decimals, hl_rows, hl_cells = payload
    if M.ndim == 1:
        M = M[None, :]
    finite = M[np.isfinite(M) & (M > -1e8)]
    scale = float(np.max(np.abs(finite))) if finite.size else 0.0
    out = []
    if title:
        out.append(f'<div class="mtitle">{html.escape(title)}</div>')
    out.append('<div class="mwrap"><table class="m">')
    if cols is not None:
        out.append("<tr><th></th>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in cols) + "</tr>")
    for i in range(M.shape[0]):
        label = rows[i] if rows is not None and i < len(rows) else ""
        cls = ' class="hl"' if i in hl_rows else ""
        cells = []
        for j in range(M.shape[1]):
            x = float(M[i, j])
            hc = ' class="hc"' if (i, j) in hl_cells else ""
            cells.append(f'<td{hc} style="background:{_cell_color(x, scale)}">{_fmt(x, decimals)}</td>')
        out.append(f'<tr{cls}><th class="r">{html.escape(str(label))}</th>{"".join(cells)}</tr>')
    out.append("</table></div>")
    return "\n".join(out)


def _render_bars(payload):
    labels, values, title, as_percent = payload
    out = []
    if title:
        out.append(f'<div class="mtitle">{html.escape(title)}</div>')
    vmax = max([abs(v) for v in values] + [1e-12])
    out.append('<div class="bars">')
    for lab, v in zip(labels, values):
        width = 100.0 * (v if as_percent else abs(v) / vmax)
        width = max(0.0, min(100.0, width))
        val = f"{100 * v:.1f}%" if as_percent else f"{v:.2f}"
        out.append(f'<div class="bar"><div class="lab">{html.escape(str(lab))}</div>'
                   f'<div class="track"><div class="fill" style="width:{width:.2f}%"></div></div>'
                   f'<div class="val">{val}</div></div>')
    out.append("</div>")
    return "\n".join(out)


def _paragraphs(text):
    parts = [p.strip() for p in str(text).split("\n\n") if p.strip()]
    return "\n".join(f"<p>{html.escape(p).replace(chr(10), '<br>')}</p>" for p in parts)


_NOTE_TAGS = {"chat": "IN OUR CHAT", "miro": "ON THE MIRO BOARD",
              "real": "IN REAL MODELS", "warn": "WATCH OUT"}


def render(title="The mango Transformer: a hands-on walkthrough"):
    body = []
    open_section = False
    for kind, payload in _BLOCKS:
        if kind == "chapter":
            if open_section:
                body.append("</section>")
            anchor, number, ctitle, subtitle = payload
            body.append(f'<section class="chapter" id="{anchor}">')
            body.append(f"<h2>{number}. {html.escape(ctitle)}</h2>")
            if subtitle:
                body.append(f'<p class="sub">{html.escape(subtitle)}</p>')
            open_section = True
        elif kind == "step":
            body.append(f"<h3>{html.escape(payload)}</h3>")
        elif kind == "say":
            body.append(_paragraphs(payload))
        elif kind == "note":
            text, nkind = payload
            tag = _NOTE_TAGS.get(nkind, nkind.upper())
            body.append(f'<div class="note {nkind}"><b class="tag">{tag}</b>{html.escape(text)}</div>')
        elif kind == "calc":
            body.append('<pre class="calc">' + html.escape("\n".join(payload)) + "</pre>")
        elif kind == "matrix":
            body.append(_render_matrix(payload))
        elif kind == "bars":
            body.append(_render_bars(payload))
        elif kind == "check":
            ok, message = payload
            mark = "&#10003;" if ok else "&#10007;"
            body.append(f'<div class="check {"ok" if ok else "bad"}">{mark} {html.escape(message)}</div>')
    if open_section:
        body.append("</section>")

    toc = "".join(f'<li><a href="#{a}">{html.escape(t)}</a></li>' for a, n, t in _CHAPTERS)
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>{_CSS}</style></head>
<body><main>
<h1>{html.escape(title)}</h1>
<p class="lead">One question, every matrix: "What is the color of mango?" travels through a
Transformer and comes out as "yellow". Generated by run_all.py. Orange cells are positive
numbers, blue cells are negative; the stronger the colour, the bigger the number.</p>
<nav class="toc"><b>Chapters</b><ol start="0">{toc}</ol></nav>
{"".join(body)}
<footer>Made with the mango_transformer project. All numbers come from running the code.</footer>
</main></body></html>"""


def save(path, title=None):
    text = render(title) if title else render()
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    return path
