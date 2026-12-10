"""Phase 3 pilot (DESIGN.md §7, §12): label a small sample of every stage of both baseline runs with
Gemini and Claude, compare them, and read the disagreements before the rubric is frozen.

Sample: 6 documents (facts, observations, observation recall), 6 questions (answers) and 3 knowledge
pages. Pages whose topic is not in corpus v1 (the baseline says memory has no record) are left out,
as are pages from banks whose reference is too large to include whole.
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path

from . import audit, labels

N_DOCS, N_PAGES = 6, 3
DOC_CHARS = (8_000, 80_000)
QUERY_TYPES = [("gold", "current-state"), ("gold", "multi-doc"), ("gold", "identifier"), ("gold", "unanswerable"),
               ("query", "single-doc"), ("query", "multi-doc")]
PAGE_BANKS_MAX_REF_CHARS = 160_000
EMPTY_PAGE_CHARS = 300


def safe_name(name: str) -> str:
    """How a document id appears in a label file name (build.safe)."""
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


def short(bank: str) -> str:
    return bank.split("::", 1)[-1]


def select(docs: list[dict], refs: dict, questions: list[dict], pages: dict[str, list[dict]], seed: int = 3) -> dict:
    """docs: corpus documents (bank, id, text); refs: {(bank, id): reference}; pages: {bank: page outputs of
    run1, each with name and content}. Returns the document keys, question ids and (bank, page name)s."""
    rng = random.Random(seed)
    cand = []
    for d in docs:
        r = refs.get((d["bank"], d["id"]))
        n = len(audit.readable(d["text"]))
        if not r or not DOC_CHARS[0] <= n <= DOC_CHARS[1] or not any(x["importance"] == "vital" for x in r["nuggets"]):
            continue
        changed = any(x.get("superseded_by") for x in r["nuggets"])
        cand.append((d["bank"], d["id"], changed))
    rng.shuffle(cand)
    cand.sort(key=lambda c: not c[2])  # documents with a recorded change first, random within
    chosen, banks = [], set()
    for b, i, _ in cand:  # one per bank first
        if b not in banks:
            chosen.append((b, i)); banks.add(b)
    for b, i, _ in cand:
        if len(chosen) >= N_DOCS:
            break
        if (b, i) not in chosen:
            chosen.append((b, i))
    chosen = sorted(chosen[:N_DOCS])

    doc_ids = {i for _, i in chosen}
    qs = []
    for kind, qtype in QUERY_TYPES:
        pool = [q for q in questions if q.get("kind", "gold") == kind and q["type"] == qtype and q["id"] not in qs]
        rng.shuffle(pool)
        pool.sort(key=lambda q: not (set(q.get("supporting_documents", [])) & doc_ids))
        if pool:
            qs.append(pool[0]["id"])

    ref_chars = {}
    for r in refs.values():
        ref_chars[r["bank"]] = ref_chars.get(r["bank"], 0) + sum(len(n["text"]) for n in r["nuggets"])
    pcand = [(b, p["name"]) for b, ps in sorted(pages.items()) if ref_chars.get(b, 1e12) <= PAGE_BANKS_MAX_REF_CHARS
             for p in ps if len(p.get("content") or "") >= EMPTY_PAGE_CHARS]
    rng.shuffle(pcand)
    ps, pbanks = [], set()
    for b, name in pcand:
        if b not in pbanks and len(ps) < N_PAGES:
            ps.append((b, name)); pbanks.add(b)
    return {"documents": [list(c) for c in chosen], "questions": qs, "pages": [list(p) for p in sorted(ps)]}


def full_sample(docs: list[dict], refs: dict, questions: list[dict], pages: dict[str, list[dict]]) -> dict:
    """Everything scorable (phase 5): every document with a reference, every question, and every page
    whose topic is in the corpus, in banks whose reference fits in one prompt."""
    ref_chars: dict = {}
    for r in refs.values():
        ref_chars[r["bank"]] = ref_chars.get(r["bank"], 0) + sum(len(n["text"]) for n in r["nuggets"])
    return {"documents": sorted([d["bank"], d["id"]] for d in docs if (d["bank"], d["id"]) in refs),
            "questions": sorted(q["id"] for q in questions),
            "pages": sorted([b, p["name"]] for b, ps in pages.items() if ref_chars.get(b, 1e12) <= PAGE_BANKS_MAX_REF_CHARS
                            for p in ps if len(p.get("content") or "") >= EMPTY_PAGE_CHARS)}


# ------------------------------------------------------------------------------------- snapshots

def snapshot(path: Path) -> dict:
    """A bank export: {"documents": {document id: [facts]}, "observations": [...]}. Each fact gets a
    stable id "<document id>#<index>", which is how observations cite their sources."""
    z = zipfile.ZipFile(path)
    docs = {}
    for n in z.namelist():
        if n.startswith("documents/") and n.endswith(".json"):
            d = json.loads(z.read(n))
            docs[d["id"]] = [{"id": f"{d['id']}#{k}", "text": f["text"],
                              "date": (f.get("occurred_start") or f.get("event_date") or "")[:10]}
                             for k, f in enumerate(d.get("facts", []))]
    obs = json.loads(z.read("observations.json")) if "observations.json" in z.namelist() else []
    return {"documents": docs, "observations": obs}


def observations_for(snap: dict, doc_id: str) -> list[dict]:
    """Observations that cite at least one fact of the document, with their cited facts' texts."""
    out = []
    for o in snap["observations"]:
        srcs = o.get("sources") or []
        if not any(s.get("document_id") == doc_id for s in srcs):
            continue
        facts = []
        for s in srcs:
            fl = snap["documents"].get(s.get("document_id"), [])
            i = s.get("fact_index")
            if isinstance(i, int) and 0 <= i < len(fl):
                facts.append(f"[{fl[i]['date'] or 'no date'}] {fl[i]['text']}")
        out.append({"id": o["source_id"], "text": o["text"], "facts": facts,
                    "documents": sorted({s.get("document_id") for s in srcs if s.get("document_id")})})
    return out


def changes_for(histories: list[dict], bank: str, doc_ids: set[str] | None = None) -> list[dict]:
    """Earlier -> later state pairs from the confirmed change histories of one bank (consecutive
    states); with doc_ids, only pairs where either state comes from one of those documents."""
    out = []
    for h in histories:
        if h["bank"] != bank:
            continue
        st = h["states"]
        for k in range(len(st) - 1):
            a, b = st[k], st[k + 1]
            if doc_ids is not None and a.get("document_id") not in doc_ids and b.get("document_id") not in doc_ids:
                continue
            out.append({"id": f"{h['observation_id']}:{k}", "subject": h.get("subject", ""), "old": a["state"], "new": b["state"]})
    return out


def sources_text(based_on: dict | None) -> str:
    """What reflect retrieved, as text: memories, then knowledge pages it read."""
    if not based_on:
        return ""
    parts = [f"- {m.get('text', '')}" for m in based_on.get("memories", [])]
    for mm in based_on.get("mental_models", []):
        parts.append(f"[page: {mm.get('name', '')}]\n{mm.get('content') or mm.get('text') or ''}")
    return "\n".join(parts)


def batches(items: list, size: int) -> list[list]:
    return [items[i:i + size] for i in range(0, len(items), size)] or [[]]
