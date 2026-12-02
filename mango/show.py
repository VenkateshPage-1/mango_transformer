"""
show.py - everything that prints.

Every chapter talks to you through these helpers. Each helper prints to the
console AND adds the same content to the HTML walkthrough (see report.py),
so the terminal and the web page always tell the same story.

    show.chapter(3, "Seat numbers")        big heading
    show.step("Add seat 6 to mango")       small heading
    show.say("plain text ...")             paragraph
    show.note("...", kind="chat")          link back to our chat / Miro board
    show.calc("9 + (-0.28) = 8.72", ...)   arithmetic you can follow by hand
    show.matrix(M, rows, cols, title)      a labelled table of numbers
    show.bars(labels, values)              percentages as bars
    show.check(condition, "message")       a ✓ when the numbers match
"""

import os
import shutil
import sys
import textwrap

import numpy as np

from . import report

_STATE = {"color": True, "pause": False, "quiet": False}


def configure(color=None, pause=None, quiet=None):
    """Called once by run_all.py with the command-line options."""
    if color is not None:
        _STATE["color"] = color
    if pause is not None:
        _STATE["pause"] = pause
    if quiet is not None:
        _STATE["quiet"] = quiet
    if os.name == "nt":
        os.system("")  # switches on colour codes in the Windows terminal
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


# ----------------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------------

def _width():
    try:
        return max(60, min(110, shutil.get_terminal_size((100, 20)).columns))
    except Exception:
        return 100


def _c(code, text):
    if not _STATE["color"]:
        return text
    return f"\033[{code}m{text}\033[0m"


def _out(text=""):
    if not _STATE["quiet"]:
        print(text)


def fmt(x, decimals=2):
    """Format one number: -0.00 becomes 0.00 and minus infinity becomes -inf."""
    x = float(x)
    if x == float("-inf") or x < -1e8:
        return "-inf"
    if x == float("inf"):
        return "inf"
    s = f"{x:.{decimals}f}"
    if s.startswith("-") and float(s) == 0.0:
        s = s[1:]
    return s


def lst(v, decimals=2):
    """Format a list of numbers like [5.40, 7.60, 0.40, 6.80]."""
    return "[" + ", ".join(fmt(x, decimals) for x in np.ravel(v)) + "]"


# ----------------------------------------------------------------------------
# Headings and text
# ----------------------------------------------------------------------------

def chapter(number, title, subtitle=""):
    w = _width()
    _out()
    _out(_c("1;33", "=" * w))
    _out(_c("1;33", f" CHAPTER {number}: {title}"))
    if subtitle:
        _out(_c("33", f" {subtitle}"))
    _out(_c("1;33", "=" * w))
    report.chapter(number, title, subtitle)


def step(title):
    _out()
    _out(_c("1;36", f"--- {title} ---"))
    report.step(title)


def say(text):
    w = _width() - 2
    for para in str(text).split("\n\n"):
        lines = para.split("\n")
        for line in lines:
            _out(textwrap.fill(line, width=w, initial_indent=" ", subsequent_indent=" ") if line.strip() else "")
        _out()
    report.say(text)


_NOTE_LABEL = {"chat": "IN OUR CHAT", "miro": "ON THE MIRO BOARD",
               "real": "IN REAL MODELS", "warn": "WATCH OUT"}
_NOTE_COLOR = {"chat": "35", "miro": "34", "real": "32", "warn": "31"}


def note(text, kind="chat"):
    label = _NOTE_LABEL.get(kind, kind.upper())
    w = _width() - 4
    body = textwrap.fill(f"{label}: {text}", width=w, initial_indent=" > ", subsequent_indent="   ")
    _out(_c(_NOTE_COLOR.get(kind, "0"), body))
    _out()
    report.note(text, kind)


def calc(*lines):
    for line in lines:
        _out(_c("2", "   | ") + line)
    _out()
    report.calc(lines)


# ----------------------------------------------------------------------------
# Numbers
# ----------------------------------------------------------------------------

def matrix(M, rows=None, cols=None, title=None, decimals=2, highlight_rows=None,
           highlight_cells=None):
    """Print a labelled table of numbers (and add a heat-map table to the page)."""
    M = np.array(M, dtype=float)
    if M.ndim == 1:
        M = M[None, :]
    highlight_rows = list(highlight_rows or [])
    highlight_cells = list(highlight_cells or [])
    cells = [[fmt(x, decimals) for x in row] for row in M]
    rows = [str(r) for r in rows] if rows is not None else [""] * M.shape[0]
    cols = [str(c) for c in cols] if cols is not None else None
    col_w = max([len(s) for row in cells for s in row] + ([len(c) for c in cols] if cols else [1]))
    col_w = max(col_w, 5)
    row_w = max([len(r) for r in rows] + [1])
    if title:
        _out(_c("1", f" {title}"))
    if cols:
        _out(" " + " " * row_w + " | " + " ".join(c.rjust(col_w) for c in cols))
        _out(" " + "-" * row_w + "-+-" + "-" * ((col_w + 1) * len(cols) - 1))
    for i, row in enumerate(cells):
        line = " " + rows[i].rjust(row_w) + " | "
        parts = []
        for j, s in enumerate(row):
            s = s.rjust(col_w)
            if (i, j) in highlight_cells:
                s = _c("1;30;43", s)
            parts.append(s)
        line += " ".join(parts)
        _out(_c("1;33", line) if i in highlight_rows else line)
    _out()
    report.matrix(M, rows, cols, title, decimals, highlight_rows, highlight_cells)


def vector(v, cols=None, title=None, label="", decimals=2):
    matrix(np.array(v, dtype=float)[None, :], rows=[label], cols=cols, title=title,
           decimals=decimals)


def bars(labels, values, title=None, as_percent=True, width=40):
    """Horizontal bars. With as_percent=True the values are shares between 0 and 1."""
    values = [float(v) for v in values]
    if title:
        _out(_c("1", f" {title}"))
    lab_w = max([len(str(l)) for l in labels] + [1])
    vmax = max([abs(v) for v in values] + [1e-12])
    for lab, v in zip(labels, values):
        frac = v if as_percent else abs(v) / vmax
        n = int(round(max(0.0, min(1.0, frac)) * width))
        bar = "#" * n
        val = f"{100 * v:6.2f}%" if as_percent else fmt(v)
        _out(f" {str(lab).rjust(lab_w)} | {_c('33', bar.ljust(width))} {val}")
    _out()
    report.bars(labels, values, title, as_percent)


def check(ok, message):
    """A ✓ when something we expect is true, a big ✗ when it is not."""
    ok = bool(ok)
    mark = _c("1;32", "  ✓ ") if ok else _c("1;31", "  ✗ ")
    _out(mark + message)
    report.check(ok, message)
    return ok


def pause():
    """With `python run_all.py --pause` the walkthrough waits for Enter between steps."""
    if _STATE["pause"] and not _STATE["quiet"]:
        try:
            input(_c("2", "   ... press Enter to continue ... "))
        except EOFError:
            pass
