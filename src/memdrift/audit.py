"""The nugget audit, made doable by a person (DESIGN.md §4).

Two short passes instead of reading whole documents:
- precision: a random sample of nuggets, each shown beside the passage of its document it most
  likely came from (the matching line highlighted), answered with one keypress;
- recall: a few short documents read in full with their nugget list: is anything important missing?

The passage finder is plain lexical matching (identifiers count most), so it needs no model calls;
when nothing matches, the page says so and the reviewer can judge "not in the document".
"""

from __future__ import annotations

import json
import math
import random
import re

from . import identifiers as ids

_WORD = re.compile(r"[A-Za-z0-9_./#:-]{3,}")
_STOP = set("""the and for with that this from was were are has have had not but into onto than then them they their
there these those which while when what where who whose will would could should about after before also because
being been does done each just more most much only other over same some such very via its it's our your you all any
can may might per set uses used using use one two three now as of on in at to is be by or an""".split())


def _terms(text: str) -> tuple[set[str], set[str]]:
    words = {w.lower().strip(".:,;-") for w in _WORD.findall(text)}
    words = {w for w in words if len(w) >= 4 and w not in _STOP and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", w)}
    return words, {i.lower() for i in ids.flat(ids.extract(text))}


def best_excerpt(document: str, nugget: str, width: int = 1500) -> dict:
    """The passage of `document` that best matches `nugget`, with the best line marked.

    Returns {"text", "start", "end", "found"}: start/end delimit the highlighted line inside text.
    Identifiers weigh 3, other content words 1; a line must share at least 2 points to count.
    """
    words, idents = _terms(nugget)
    lines = document.split("\n")
    best, best_score = 0, 0.0
    for i, line in enumerate(lines):
        low = line.lower()
        score = sum(3 for t in idents if t in low) + sum(1 for w in words if w in low)
        if score > best_score:
            best, best_score = i, score
    found = best_score >= 2
    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)
    hl_start, hl_end = offsets[best], offsets[best] + len(lines[best])
    if hl_end - hl_start > width // 2:  # one very long line: mark the stretch around the first match
        low = lines[best].lower()
        hits = [low.find(t) for t in [*idents, *words] if t in low]
        pos = min(hits) if hits else 0
        hl_start, hl_end = offsets[best] + max(0, pos - 150), offsets[best] + min(len(lines[best]), pos + 250)
    lo = max(0, hl_start - width // 2)
    hi = min(len(document), max(hl_end, lo + width))
    lo = max(0, min(lo, hi - width))
    # Snap to line boundaries so the excerpt starts and ends on whole lines.
    lo = document.rfind("\n", 0, lo) + 1 if lo > 0 else 0
    nl = document.find("\n", hi)
    hi = len(document) if nl < 0 else nl
    return {"text": document[lo:hi], "start": hl_start - lo, "end": hl_end - lo, "found": found}


FULL_CHARS = 400_000  # about 100k tokens: the whole document fits one Claude call up to here


def document_context(document: str, nugget: str, cap: int = FULL_CHARS) -> str:
    """What the judge reads: the whole document when it fits within `cap` characters, otherwise a
    `cap`-sized stretch centred on the line the nugget most likely came from, marked as cut."""
    if len(document) <= cap:
        return document
    ex = best_excerpt(document, nugget, width=200)
    mid = document.find(ex["text"]) + ex["start"]
    lo = max(0, min(mid - cap // 2, len(document) - cap))
    head = "[… earlier part of the document left out …]\n" if lo > 0 else ""
    tail = "\n[… later part of the document left out …]" if lo + cap < len(document) else ""
    return head + document[lo:lo + cap] + tail


def sample_nuggets(references: list[dict], n: int = 150, seed: int = 1) -> list[dict]:
    """A simple random sample of nuggets, allocated to banks in proportion to their nugget counts
    (largest remainder, at least one per bank). Each item: the nugget plus its bank and document."""
    by_bank: dict[str, list[dict]] = {}
    for r in sorted(references, key=lambda r: (r["bank"], r["id"])):
        for x in r["nuggets"]:
            by_bank.setdefault(r["bank"], []).append({**x, "bank": r["bank"], "document_id": r["id"], "date": r["date"]})
    total = sum(len(v) for v in by_bank.values())
    n = min(n, total)
    exact = {b: n * len(v) / total for b, v in by_bank.items()}
    alloc = {b: max(1, math.floor(e)) for b, e in exact.items()}
    for b in sorted(exact, key=lambda b: exact[b] - math.floor(exact[b]), reverse=True):
        if sum(alloc.values()) >= n:
            break
        alloc[b] += 1
    rng = random.Random(seed)
    out = []
    for b in sorted(by_bank):
        out += rng.sample(by_bank[b], min(alloc[b], len(by_bank[b])))
    rng.shuffle(out)
    return out


def recall_documents(references: list[dict], n: int = 8, max_chars: int = 10_000, seed: int = 1) -> list[dict]:
    """Short documents for the recall pass, round-robin across the banks that have any."""
    rng = random.Random(seed)
    pools: dict[str, list[dict]] = {}
    for r in sorted(references, key=lambda r: (r["bank"], r["id"])):
        if r["chars"] <= max_chars and r["nuggets"]:
            pools.setdefault(r["bank"], []).append(r)
    for b in pools:
        rng.shuffle(pools[b])
    out: list[dict] = []
    while len(out) < n and any(pools.values()):
        for b in sorted(pools):
            if pools[b] and len(out) < n:
                out.append(pools[b].pop())
    return out


def readable(document: str) -> str:
    """Transcripts stored as JSON lines ({"role", "content"}) become "role: content" with real line
    breaks; any other text is returned unchanged."""
    out, changed = [], False
    for line in document.split("\n"):
        s = line.strip()
        if s.startswith("{") and s.endswith("}"):
            try:
                rec = json.loads(s)
            except ValueError:
                rec = None
            if isinstance(rec, dict) and "content" in rec:
                content = rec["content"]
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                out.append(f"{rec.get('role', 'message')}: {content}")
                changed = True
                continue
        out.append(line)
    return "\n".join(out) if changed else document


PRECISION_CHOICES = ["correct", "importance wrong", "vague or not self-contained", "not what the document says", "can't tell"]

NUGGET_RUBRIC = "nugget-audit-v2"
NUGGET_PROMPT = """You are auditing one entry ("nugget") of a reference answer key built from a project document. Judge it against the DOCUMENT it came from; the supporting facts may be spread across it.

NUGGET (marked {importance}): {nugget}

DOCUMENT:
<<<
{passage}
>>>

Choose one:
- correct: the document says this, it is self-contained, and its importance is right ("vital" = a future agent would go wrong without it; "okay" = useful detail);
- importance wrong: right, but vital/okay is the wrong call;
- vague or not self-contained: unclear subject ("it", "this change") or too vague to check;
- not what the document says: contradicts, overstates, or is absent from the document;
- can't tell: the document is not enough to decide.
reason: one sentence."""

NUGGET_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": PRECISION_CHOICES},
                                                  "reason": {"type": "string"}}, "required": ["verdict", "reason"]}


def judge_nugget(nugget: dict, passage: str, judge) -> dict:
    ans = judge.call(NUGGET_PROMPT.format(importance=nugget["importance"], nugget=nugget["text"], passage=passage),
                     NUGGET_SCHEMA, rubric=NUGGET_RUBRIC, label=f"audit:{nugget.get('id', '')}")["json"]
    return {"verdict": ans.get("verdict", ""), "reason": ans.get("reason", "")}


MISSING_RUBRIC = "nugget-recall-v1"
MISSING_PROMPT = """Below is a project DOCUMENT and the NUGGETS a reference answer key extracted from it (what a coding agent should remember later: decisions and their reasons, outcomes, current state, gotchas, exact identifiers).

List the important information the document states that NO nugget covers, one self-contained sentence each. Ignore chatter, retries and dead ends. Return an empty list if nothing important is missing.

DOCUMENT:
<<<
{document}
>>>

NUGGETS:
{nuggets}"""

MISSING_SCHEMA = {"type": "object", "properties": {"missing": {"type": "array", "items": {"type": "string"}}},
                  "required": ["missing"]}


def judge_missing(document: str, nuggets: list[dict], judge) -> list[str]:
    lines = "\n".join(f"{k + 1}. {n['text']}" for k, n in enumerate(nuggets))
    ans = judge.call(MISSING_PROMPT.format(document=document, nuggets=lines), MISSING_SCHEMA,
                     rubric=MISSING_RUBRIC, label="audit-recall")["json"]
    return [m.strip() for m in ans.get("missing", []) if m.strip()]
