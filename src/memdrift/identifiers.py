"""Extract exact identifiers and measure identifier recall by code (DESIGN.md §4, §5).

Identifiers are the strings a memory must keep verbatim to be useful later: commit SHAs,
ticket keys, PR and issue numbers, environment variables, file paths, versions, model names
and numbers with units. Recall is verbatim: an identifier counts as kept only if the exact
string appears in some output text (case-insensitive for hex SHAs, exact otherwise).
"""

from __future__ import annotations

import re

PATTERNS: dict[str, re.Pattern] = {
    # 7-40 hex chars with at least one digit and one letter, as a whole word.
    "sha": re.compile(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b"),
    "ticket": re.compile(r"\b[A-Z][A-Z0-9]{1,9}-\d+\b"),
    "number_ref": re.compile(r"(?<![\w&])#\d+\b"),
    "env": re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b"),
    "path": re.compile(r"(?<![\w/])(?:\.{0,2}/)?(?:[\w.-]+/)+[\w.-]*\w\.\w+\b|(?<![\w/])[\w-]+\.(?:py|ts|tsx|js|json|ya?ml|toml|md|sh|sql|rs|go)\b"),
    "version": re.compile(r"\bv?\d+\.\d+(?:\.\d+)+(?:-[\w.]+)?\b|\bv\d+\.\d+\b"),
    "model": re.compile(r"\b[a-z][a-z0-9]*(?:-[a-z0-9.]+)*-\d+(?:\.\d+)?(?:-[a-z0-9]+)*\b"),
    "quantity": re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:ms|s|min|h|GB|GiB|MB|MiB|KB|KiB|k|M|%|tokens?)\b"),
}


def extract(text: str) -> dict[str, set[str]]:
    """Identifiers by kind. A string found under several kinds is kept under the first."""
    seen: set[str] = set()
    found: dict[str, set[str]] = {}
    for kind, pattern in PATTERNS.items():
        hits = {m.group(0).strip() for m in pattern.finditer(text)} - seen
        if hits:
            found[kind] = hits
            seen |= hits
    return found


def flat(found: dict[str, set[str]]) -> set[str]:
    return set().union(*found.values()) if found else set()


def present(identifier: str, texts: list[str]) -> bool:
    if PATTERNS["sha"].fullmatch(identifier.lower()):
        ident = identifier.lower()
        # Either side may be abbreviated (git's 7+ char prefixes); a shared prefix of 7+ counts.
        for t in texts:
            for m in PATTERNS["sha"].finditer(t.lower()):
                other = m.group(0)
                if ident.startswith(other) or other.startswith(ident):
                    return True
        return False
    pattern = re.compile(rf"(?<![\w]){re.escape(identifier)}(?![\w])")
    return any(pattern.search(t) for t in texts)


def recall(reference: set[str], texts: list[str]) -> tuple[int, int]:
    """(identifiers kept verbatim, reference identifiers). A short SHA prefix counts as kept."""
    kept = sum(present(i, texts) for i in reference)
    return kept, len(reference)
