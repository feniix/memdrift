"""Change histories: finding real changes of state in the banks (DESIGN.md §3).

Production consolidation already records changes in observations ("uses openai-codex as of
December 6; previously chatgpt"), with the facts behind each observation. So candidates come
from observations, not from reading every document:

1. search each bank's observations for change language;
2. trace each observation's source facts to their documents;
3. keep it only if the facts come from 2+ real documents (a change *across* documents; one
   inside a single document is a missed-change concern for retain, not a change history);
4. order the documents by when Hindsight learned them.

An LLM then structures each candidate into states (`propose`), and the maintainer confirms or
rejects every one before it enters the corpus.
"""

from __future__ import annotations

import re

from .corpus import EXCLUDED_KIND_PREFIXES

CHANGE_TERMS = ("previously", "no longer", "switched", "replaced", "changed from", "instead of",
                "reverted", "moved from", "lowered", "raised", "superseded", "as of", "now uses", "was later")
_CHANGE_RE = re.compile("|".join(re.escape(t) for t in CHANGE_TERMS), re.IGNORECASE)


def _doc_date(fact: dict) -> str:
    # When Hindsight learned the fact is when its document was retained: the document's time.
    return fact.get("mentioned_at") or fact.get("occurred_start") or ""


def find_candidates(client, banks: list[str], per_bank: int = 40) -> list[dict]:
    """Candidate change histories, at most `per_bank` per bank, most documents first.

    Each: {"bank", "observation_id", "text", "documents": [{"id", "date"}] oldest first, "fact_ids"}.
    """
    out: list[dict] = []
    for bank in banks:
        seen: dict[str, dict] = {}
        for term in CHANGE_TERMS:
            for obs in client.search_observations(bank, term):
                if obs["id"] not in seen and _CHANGE_RE.search(obs.get("text", "")):
                    seen[obs["id"]] = obs
        fact_cache: dict[str, dict] = {}
        cands = []
        for obs in seen.values():
            docs: dict[str, str] = {}
            fact_ids = []
            for fid in obs.get("source_memory_ids") or []:
                if fid not in fact_cache:
                    fact_cache[fid] = client.get_memory(bank, fid)
                f = fact_cache[fid]
                doc = f.get("document_id")
                if not doc or doc == "None" or doc.startswith(EXCLUDED_KIND_PREFIXES):
                    continue
                date = _doc_date(f)
                if not date:  # an undated fact cannot place its document in time
                    continue
                fact_ids.append(fid)
                docs[doc] = min(docs.get(doc, date), date)
            if len(docs) < 2:
                continue
            cands.append({
                "bank": bank,
                "observation_id": obs["id"],
                "text": obs["text"],
                "documents": [{"id": d, "date": t} for d, t in sorted(docs.items(), key=lambda kv: (kv[1], kv[0]))],
                "fact_ids": fact_ids,
            })
        cands.sort(key=lambda c: (-len(c["documents"]), c["observation_id"]))
        out += cands[:per_bank]
    return out


PROPOSER_RUBRIC = "change-proposer-v1"

PROPOSER_PROMPT = """A memory system consolidated the facts below into this OBSERVATION. Decide whether it records a real change of state over time in the project (a setting's value, a version, which model/tool/provider is used, a ticket's or PR's status, a decision reversed), and if so lay out the states in order.

Not a change: a stable fact that merely contains words like "instead" or "as of"; a list of features; two facts that agree.

OBSERVATION:
{observation}

FACTS behind it (document id, date Hindsight learned it, text):
{facts}

If it is a change, give:
- subject: what changed, in a few words (e.g. "reranker candidate cap", "ABC-266 status");
- states: each successive state in time order, each with the document_id (from the facts above) whose fact states it. Use only document ids listed above. A state no fact supports must be left out.
- why: one sentence."""

PROPOSER_SCHEMA = {
    "type": "object",
    "properties": {
        "is_change": {"type": "boolean"},
        "subject": {"type": "string"},
        "why": {"type": "string"},
        "states": {"type": "array", "items": {
            "type": "object",
            "properties": {"state": {"type": "string"}, "document_id": {"type": "string"}},
            "required": ["state", "document_id"],
        }},
    },
    "required": ["is_change", "subject", "why", "states"],
}


def propose(candidate: dict, client, judge) -> dict:
    """Structure one candidate into an ordered change history, for the maintainer to confirm.

    Code enforces what the LLM may not decide: states must cite the candidate's own documents,
    are ordered by those documents' dates, and need 2+ distinct documents. Otherwise the
    proposal is marked rejected (kept, so the maintainer can see why).
    """
    bank = candidate["bank"]
    facts = [client.get_memory(bank, fid) for fid in candidate["fact_ids"]]
    lines = "\n".join(f"- [{f['document_id']}] ({_doc_date(f)[:10]}) {f['text']}" for f in facts)
    ans = judge.call(PROPOSER_PROMPT.format(observation=candidate["text"], facts=lines), PROPOSER_SCHEMA,
                     rubric=PROPOSER_RUBRIC, label=f"propose:{candidate['observation_id']}")["json"]
    dates = {d["id"]: d["date"] for d in candidate["documents"]}
    states = [{"state": s["state"], "document_id": s["document_id"], "date": dates[s["document_id"]]}
              for s in ans.get("states", []) if s.get("document_id") in dates]
    states.sort(key=lambda s: s["date"])
    merged: list[dict] = []
    for s in states:  # one state per document: the later mention in the same document wins
        if merged and merged[-1]["document_id"] == s["document_id"]:
            merged[-1] = s
        else:
            merged.append(s)
    ok = bool(ans.get("is_change")) and len({s["document_id"] for s in merged}) >= 2
    return {"bank": bank, "observation_id": candidate["observation_id"], "observation": candidate["text"],
            "subject": ans.get("subject", ""), "why": ans.get("why", ""), "states": merged,
            "status": "proposed" if ok else "rejected"}


REVIEWER_RUBRIC = "change-reviewer-v1"

REVIEWER_PROMPT = """You are checking a proposed CHANGE HISTORY before it becomes ground truth for a memory benchmark. A memory system consolidated the facts below into the OBSERVATION; another model then proposed the history underneath.

A real change history records one thing whose state changed over time across documents (a setting's value, a version, which model/tool/provider is used, a ticket's or PR's status, a decision reversed). Not a change: a stable policy or description, a list of features or rules, facts that agree, or states that are really different things rather than successive values of one thing.

OBSERVATION:
{observation}

FACTS behind it (document id, date Hindsight learned it, text):
{facts}

PROPOSED: subject "{subject}" ({why})
{states}

Give a verdict:
- confirm: a real change, with the right subject, states in the right order, each state supported by its document's facts;
- edit: a real change, but a state is wrong, missing, worded unclearly, or cites the wrong document; give the corrected states;
- reject: not a change history.
reason: one sentence a reviewer can check quickly. states: for edit, the corrected states in time order (document ids from the facts above only); otherwise repeat the proposed states."""

REVIEWER_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["confirm", "edit", "reject"]},
        "reason": {"type": "string"},
        "states": PROPOSER_SCHEMA["properties"]["states"],
    },
    "required": ["verdict", "reason", "states"],
}


def second_opinion(proposal: dict, candidate: dict, client, judge) -> dict:
    """A second judge checks one proposed history: confirm, edit (with corrected states) or reject.

    Advice for the maintainer's approval pass only; it never changes the proposal itself.
    Corrected states keep to the candidate's documents and take their dates from them.
    """
    bank = candidate["bank"]
    facts = [client.get_memory(bank, fid) for fid in candidate["fact_ids"]]
    lines = "\n".join(f"- [{f['document_id']}] ({_doc_date(f)[:10]}) {f['text']}" for f in facts)
    states = "\n".join(f"{i + 1}. {s['state']}   [{s['document_id']}]" for i, s in enumerate(proposal["states"]))
    ans = judge.call(REVIEWER_PROMPT.format(observation=proposal["observation"], facts=lines, subject=proposal["subject"],
                                            why=proposal["why"], states=states),
                     REVIEWER_SCHEMA, rubric=REVIEWER_RUBRIC, label=f"review:{proposal['observation_id']}")["json"]
    dates = {d["id"]: d["date"] for d in candidate["documents"]}
    fixed = [{"state": s["state"], "document_id": s["document_id"], "date": dates[s["document_id"]]}
             for s in ans.get("states", []) if s.get("document_id") in dates]
    fixed.sort(key=lambda s: s["date"])
    return {"verdict": ans.get("verdict", ""), "reason": ans.get("reason", ""), "states": fixed}


def accept_second_opinions(proposals: list[dict]) -> list[dict]:
    """Confirm proposed histories on Claude's second opinion alone (the maintainer's shortcut).

    confirm keeps the proposal, edit takes Claude's states, reject drops it. An edit that leaves
    fewer than two documents, or a missing opinion, is not confirmed. Each kept history records
    who confirmed it, so results can say which histories no human checked.
    """
    kept = []
    for p in proposals:
        op = p.get("second_opinion") or {}
        if p.get("status") != "proposed" or op.get("verdict") not in ("confirm", "edit"):
            continue
        out = {**p, "status": "confirmed", "confirmed_by": "claude-second-opinion", "review_note": op.get("reason", "")}
        if op["verdict"] == "edit":
            out["states"], out["edited"] = op["states"], True
        if len({s["document_id"] for s in out["states"]}) < 2:
            continue
        kept.append(out)
    return kept
