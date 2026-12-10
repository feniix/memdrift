"""The reference: frozen nuggets per document, with links from superseded states (DESIGN.md §4).

build_reference:
  three independent writers (Gemini, Claude, a second Gemini sample) list the nuggets of one
  document without seeing any configuration's output; a merger clusters equivalent nuggets.
  Code, not the LLM, decides the bookkeeping:
  - weight = how many distinct writers produced a cluster (Pyramid);
  - importance = vital if at least half the members said vital (Voorhees vital/okay);
  - changeable if any member said so;
  - identifiers = those in the nugget text that really occur in the document. The rest are
    kept as `unverified_identifiers` for the audit;
  - a writer's nugget the merger forgot becomes its own nugget, so nothing silently vanishes.

link_changes:
  for each confirmed change history, a linker picks the nuggets stating each state; code sets
  `superseded_by` on the older ones, only forward in time and only within the history's
  documents. Anything it cannot link is returned as a gap for the maintainer's audit.
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor

import string

from . import identifiers as ids

WRITER_RUBRIC = "reference-writer-v1"
MERGER_RUBRIC = "reference-merger-v1"
LINKER_RUBRIC = "reference-linker-v1"

WRITER_PROMPT = """You are writing the reference answer key for a memory system that reads project documents and stores what a coding agent should remember later.

The memory system keeps what this RETAIN MISSION asks for:
{mission}

List every distinct unit of information in the DOCUMENT below that the mission asks to keep (a "nugget"):
- One nugget per entry: a single self-contained sentence of at most 40 words that names its subject (never "it", "this", "the change").
- Copy exact identifiers verbatim: commit SHAs, ticket keys, PR and issue numbers, environment variables, file paths, versions, model names, numeric values with units.
- When a nugget states something that can change (a setting's value, a ticket's status, which tool or model is used, whether something is implemented), start it with the document's date: "As of {date_short}, ...". Mark it changeable.
- importance: "vital" if a future agent working on this project would go wrong without it (decisions and their reasons, outcomes, current state, gotchas, exact identifiers that matter); otherwise "okay".
- Leave out transient chatter: retries, typos, dead ends that were not decisions, tool output that led nowhere.
- Only what the document itself states. If it holds nothing the mission asks to keep, return an empty list.

DOCUMENT (date {date}; context: {context}):
<<<
{text}
>>>"""

WRITER_SCHEMA = {
    "type": "object",
    "properties": {"nuggets": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "importance": {"type": "string", "enum": ["vital", "okay"]},
            "changeable": {"type": "boolean"},
        },
        "required": ["text", "importance", "changeable"],
    }}},
    "required": ["nuggets"],
}

MERGER_PROMPT = """Several people independently listed the units of information ("nuggets") in one document. Merge their lists.

Group nuggets that state the same information, even if worded differently, into one cluster. Do not group nuggets that merely share a topic: "the cap is 100" and "cap 100 was within 0.017 nDCG@10 of 300" are different information. Every input nugget belongs to exactly one cluster; a nugget no one else wrote is a cluster of its own.

For each cluster give:
- members: the ids of its nuggets (like "A0", "B3");
- text: the clearest single sentence (at most 40 words) for the cluster, keeping every exact identifier any member carries and any "As of <date>" prefix.

{lists}"""

MERGER_SCHEMA = {
    "type": "object",
    "properties": {"clusters": {"type": "array", "items": {
        "type": "object",
        "properties": {"members": {"type": "array", "items": {"type": "string"}}, "text": {"type": "string"}},
        "required": ["members", "text"],
    }}},
    "required": ["clusters"],
}

LINKER_PROMPT = """A project's state changed over time: {subject}.
Earlier state: {old_state} (stated in the EARLIER document).
Later state: {new_state} (stated in the LATER document).

From the numbered nuggets of each document, pick the ids of the nuggets that state the earlier state (from the EARLIER list) and the later state (from the LATER list). Pick only nuggets about this subject. Return empty lists if no nugget states it.

EARLIER document nuggets:
{old_nuggets}

LATER document nuggets:
{new_nuggets}"""

LINKER_SCHEMA = {
    "type": "object",
    "properties": {"old": {"type": "array", "items": {"type": "string"}},
                   "new": {"type": "array", "items": {"type": "string"}}},
    "required": ["old", "new"],
}


def _letter(i: int) -> str:
    return string.ascii_uppercase[i]


_REF_ID = re.compile(r"\s*\(REF-ID:[^)]*\)")
_REF_ID_INLINE = re.compile(r"(?:\b[Ii]n\s+)?REF-ID:\s*[\w:.\-]+[,;]?\s*")


def _clean(text: str) -> str:
    """Nugget text without the document reference ("(REF-ID: ...)", "In REF-ID: ..., ") that some
    retain missions ask facts to carry: it names the source, which the reference already records."""
    t = _REF_ID_INLINE.sub("", _REF_ID.sub("", text))
    t = re.sub(r"\s{2,}", " ", t).strip()
    return t[:1].upper() + t[1:] if t else t


WINDOW_WORKERS = 4  # windows of one document written at the same time (judges cap calls in flight)
WINDOW_CHARS = 60_000  # longer documents reach the writers in windows (DESIGN.md §3 length cap)
OVERLAP_CHARS = 1_500


def windows(text: str, size: int = WINDOW_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    """Split a long text into windows of at most `size` chars, cut at a paragraph or line break
    where possible, each starting a little before the previous one ended."""
    if len(text) <= size:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = max(text.rfind("\n\n", start + size // 2, end), text.rfind("\n", start + size // 2, end))
            end = cut if cut > start else end
        out.append(text[start:end])
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def _write_and_merge(doc: dict, mission: str, text: str, part: str, writers: list, merger):
    """Writers list nuggets for one window; the merger clusters them.
    Returns ([(text, members, writer indexes)], each writer's list)."""
    context = (doc.get("context") or "") + part
    prompt = WRITER_PROMPT.format(mission=mission, date=doc["date"], date_short=doc["date"][:10], context=context, text=text)

    def write(iw):  # the writers are independent and blind, so they run at the same time
        i, w = iw
        r = w.call(prompt, WRITER_SCHEMA, rubric=f"{WRITER_RUBRIC}:{i}", label=f"ref-write:{doc['id']}{part}")
        return [n for n in r["json"]["nuggets"] if n.get("text", "").strip()]

    with ThreadPoolExecutor(len(writers) or 1) as ex:
        lists: list[list[dict]] = list(ex.map(write, enumerate(writers)))

    member = {f"{_letter(i)}{j}": (i, n) for i, lst in enumerate(lists) for j, n in enumerate(lst)}
    if member:
        listing = "\n\n".join(
            f"List {_letter(i)}:\n" + ("\n".join(f"[{_letter(i)}{j}] {n['text']}" for j, n in enumerate(lst)) or "(empty)")
            for i, lst in enumerate(lists))
        clusters = merger.call(MERGER_PROMPT.format(lists=listing), MERGER_SCHEMA, rubric=MERGER_RUBRIC,
                               label=f"ref-merge:{doc['id']}{part}")["json"]["clusters"]
    else:
        clusters = []

    used: set[str] = set()
    groups = []
    for c in clusters:
        ms = [m for m in dict.fromkeys(c["members"]) if m in member and m not in used]
        if ms:
            used |= set(ms)
            groups.append((_clean(c["text"]), [member[m][1] for m in ms], [member[m][0] for m in ms]))
    for m, (i, n) in member.items():  # forgotten by the merger: keep as its own nugget
        if m not in used:
            groups.append((_clean(n["text"]), [n], [i]))
    return groups, lists


def build_reference(doc: dict, mission: str, writers: list, merger) -> dict:
    """Nuggets for one document. `doc`: bank, id, date, context, text. Writers and merger are judges.

    A document longer than WINDOW_CHARS is written and merged window by window (the writers are
    told which part they see); identifiers are still verified against the whole document.
    """
    parts = windows(doc["text"])
    groups = []
    lists: list[list[dict]] = [[] for _ in writers]  # each writer's nuggets over all windows

    def one(kt):  # windows are independent until numbering, which keeps document order below
        k, text = kt
        part = f" (part {k + 1} of {len(parts)} of a long document)" if len(parts) > 1 else ""
        return _write_and_merge(doc, mission, text, part, writers, merger)

    with ThreadPoolExecutor(min(WINDOW_WORKERS, len(parts))) as ex:
        done = list(ex.map(one, enumerate(parts)))
    for g, ls in done:
        groups += g
        for i, lst in enumerate(ls):
            lists[i] += lst

    doc_ids = ids.flat(ids.extract(doc["text"]))
    nuggets = []
    for k, (text, members, writer_ix) in enumerate(groups):
        vital = sum(n["importance"] == "vital" for n in members)
        found = ids.flat(ids.extract(text))
        verified = sorted(i for i in found if ids.present(i, [doc["text"]]))
        nuggets.append({
            "id": f"{doc['id']}#{k}",
            "text": text,
            "importance": "vital" if vital * 2 >= len(members) else "okay",
            "weight": len(set(writer_ix)),
            "writers": sorted(set(writer_ix)),
            "changeable": any(n.get("changeable") for n in members),
            "identifiers": verified,
            "unverified_identifiers": sorted(found - set(verified)),
            "superseded_by": None,
        })
    return {"bank": doc["bank"], "id": doc["id"], "date": doc["date"], "nuggets": nuggets,
            "document_identifiers": sorted(doc_ids),
            "writer_lists": lists}


def link_changes(references: dict, histories: list[dict], linker) -> list[dict]:
    """Set superseded_by along each confirmed change history. Returns the gaps for the audit.

    references: (bank, document id) -> reference (mutated in place).
    histories: {"bank", "subject", "states": [{"state", "document_id"}, ...]} oldest first.
    """
    gaps = []
    for h in histories:
        for a, b in zip(h["states"], h["states"][1:]):
            old_ref = references.get((h["bank"], a["document_id"]))
            new_ref = references.get((h["bank"], b["document_id"]))
            reason = None
            if old_ref is None or new_ref is None:
                reason = "document not in the reference"
            elif a["document_id"] != b["document_id"] and not old_ref["date"] < new_ref["date"]:
                reason = "later state's document is not later"  # inside one document the history's order decides
            if reason is None:
                fmt = lambda ref: "\n".join(f"[{n['id']}] {n['text']}" for n in ref["nuggets"]) or "(none)"  # noqa: E731
                prompt = LINKER_PROMPT.format(subject=h["subject"], old_state=a["state"], new_state=b["state"],
                                              old_nuggets=fmt(old_ref), new_nuggets=fmt(new_ref))
                ans = linker.call(prompt, LINKER_SCHEMA, rubric=LINKER_RUBRIC, label=f"link:{h['subject']}")["json"]
                old_ids = {n["id"] for n in old_ref["nuggets"]}
                new_ids = [n["id"] for n in new_ref["nuggets"]]
                olds = [x for x in ans["old"] if x in old_ids]
                news = [x for x in ans["new"] if x in new_ids and x not in olds]  # never superseded by itself
                if olds and news:
                    for n in old_ref["nuggets"]:
                        if n["id"] in olds:
                            n["superseded_by"] = news[0]
                    continue
                reason = "no nugget states the earlier state" if not olds else "no nugget states the later state"
            gaps.append({"bank": h["bank"], "subject": h["subject"], "from": a, "to": b, "reason": reason})
    return gaps
