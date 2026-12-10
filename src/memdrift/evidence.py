"""Check that a judge's quoted evidence really occurs in the source (DESIGN.md §7).

A label whose quote is not in the source becomes "unsupported" and goes to the Claude audit:
this catches the judge's own hallucinations. Matching is exact after normalisation, so only
formatting differences are forgiven: Unicode form, curly quotes, dashes, whitespace and case.
A quote may elide text with "..." or "…"; every piece must then occur, in order.
"""

from __future__ import annotations

import re
import unicodedata

_TRANSLATE = str.maketrans({
    "‘": "'", "’": "'", "‚": "'", "‛": "'",
    "“": '"', "”": '"', "„": '"', "‟": '"',
    "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-", "―": "-", "−": "-",
    " ": " ",
})
_ELLIPSIS = re.compile(r"\s*(?:\.\.\.|…)\s*")
_SPACE = re.compile(r"\s+")
_MARKUP = re.compile(r"[*`]")  # Markdown emphasis and code marks: formatting, not content

MIN_PIECE = 4  # characters; shorter fragments match almost anywhere and prove nothing


def normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_TRANSLATE)
    return _SPACE.sub(" ", _MARKUP.sub("", text)).strip().casefold()


def quote_found(quote: str, source: str) -> bool:
    """True if the quote (with optional ellipses) occurs in the source, pieces in order."""
    pieces = [normalise(p) for p in _ELLIPSIS.split(quote.strip())]
    pieces = [p.strip(" \"'") for p in pieces]
    pieces = [p for p in pieces if p]
    if not pieces or any(len(p) < MIN_PIECE for p in pieces):
        return False
    haystack = normalise(source)
    pos = 0
    for piece in pieces:
        found = haystack.find(piece, pos)
        if found < 0:
            return False
        pos = found + len(piece)
    return True
