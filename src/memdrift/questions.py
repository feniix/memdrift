"""Drafting gold questions and reflect/page queries from the reference (DESIGN.md §3, §4).

Gemini and Claude each draft part of every bank's questions from its nuggets. Code then checks
each draft and derives the fields an LLM must not decide:
- answer nuggets must exist in that bank's reference (an unanswerable question has none);
- supporting documents = the documents of the answer nuggets;
- multi-doc questions need answer nuggets from 2+ documents;
- current-state questions need an answer nugget that supersedes something, and `outdated`
  = every nugget superseded on the way to the answer (FreshQA strict: asserting any of them
  as current fails the answer);
- identifier questions need answer nuggets that carry verified identifiers;
- near-duplicate wordings are dropped.
The maintainer approves the survivors; adversarial filtering (keep a question only if some
current configuration misses it) happens after the baseline runs.
"""

from __future__ import annotations

import hashlib
import re

DRAFTER_RUBRIC = "question-drafter-v1"
TYPES = ["single-doc", "multi-doc", "identifier", "current-state", "temporal", "unanswerable"]
GOLD_MIX = {"multi-doc": 0.30, "identifier": 0.25, "current-state": 0.25, "unanswerable": 0.20}
QUERY_MIX = {"single-doc": 0.25, "multi-doc": 0.25, "current-state": 0.20, "identifier": 0.15, "unanswerable": 0.15}

TYPE_HELP = {
    "single-doc": "answerable from one document's nuggets",
    "multi-doc": "needs nuggets from two or more different documents; no single document answers it",
    "identifier": "the answer is an exact identifier (SHA, ticket key, PR number, env var, path, version, value)",
    "current-state": "asks for the CURRENT state of something whose state changed (answer = the newest state)",
    "temporal": "asks what came first, or what changed after something",
    "unanswerable": "looks answerable (same entities and vocabulary) but the nuggets do not contain the answer: a wrong attribute, a wrong time, or a thing that never happened",
}

DRAFTER_PROMPT = """You are writing evaluation questions for a project memory system. A coding agent working on this project will ask questions; the memory must answer them from what it stored.

Below are the reference nuggets for one project: [id] (date) text, with "superseded by <id>" when a later nugget replaced that state.

Write exactly these questions:
{wanted}

Rules:
- Ask the way a developer on the project would ask, without hinting at the answer or the date.
- answer: the correct answer in one or two sentences; for unanswerable questions, say what is missing.
- answer_nuggets: the ids of every nugget needed for the answer (empty for unanswerable).
- Do not ask about trivia nobody would need.

NUGGETS:
{nuggets}"""

DRAFTER_SCHEMA = {
    "type": "object",
    "properties": {"questions": {"type": "array", "items": {
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "type": {"type": "string", "enum": TYPES},
            "answer": {"type": "string"},
            "answer_nuggets": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["question", "type", "answer", "answer_nuggets"],
    }}},
    "required": ["questions"],
}


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", "", re.sub(r"\s+", " ", text.lower())).strip()


def _counts(n: int, mix: dict[str, float]) -> dict[str, int]:
    raw = {t: n * s for t, s in mix.items()}
    out = {t: int(v) for t, v in raw.items()}
    for t in sorted(raw, key=lambda t: raw[t] - out[t], reverse=True)[: n - sum(out.values())]:
        out[t] += 1
    return out


def _split(counts: dict[str, int], k: int) -> list[dict[str, int]]:
    parts = [{t: 0 for t in counts} for _ in range(k)]
    i = 0
    for t, c in counts.items():
        for _ in range(c):
            parts[i % k][t] += 1
            i += 1
    return parts


def draft_questions(references: dict, drafters: list, per_bank: dict[str, int], mix: dict[str, float],
                    kind: str = "gold") -> list[dict]:
    """Draft and check questions. references: (bank, doc id) -> reference. Returns drafted questions."""
    out: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for bank, n in per_bank.items():
        refs = [r for (b, _), r in references.items() if b == bank]
        nug = {x["id"]: (r, x) for r in refs for x in r["nuggets"]}
        predecessors: dict[str, list[str]] = {}
        for nid, (_, x) in nug.items():
            if x.get("superseded_by"):
                predecessors.setdefault(x["superseded_by"], []).append(nid)
        lines = "\n".join(
            f"[{x['id']}] ({r['date'][:10]}) {x['text']}" + (f" (superseded by {x['superseded_by']})" if x.get("superseded_by") else "")
            for r in sorted(refs, key=lambda r: r["date"]) for x in r["nuggets"])
        for drafter, wanted in zip(drafters, _split(_counts(n, mix), len(drafters))):
            if not any(wanted.values()):
                continue
            want = "\n".join(f"- {c} {t} question(s): {TYPE_HELP[t]}" for t, c in wanted.items() if c)
            ans = drafter.call(DRAFTER_PROMPT.format(wanted=want, nuggets=lines), DRAFTER_SCHEMA,
                               rubric=f"{DRAFTER_RUBRIC}:{kind}", label=f"questions:{bank}")["json"]
            for d in ans["questions"]:
                checked = _check(d, bank, nug, predecessors, kind)
                if checked is None:
                    continue
                key = (bank, _norm(d["question"]))
                if key in seen:
                    continue
                seen.add(key)
                checked["kind"] = kind
                out.append(checked)
    return out


def _check(d: dict, bank: str, nug: dict, predecessors: dict, kind: str = "gold") -> dict | None:
    t = d.get("type")
    answer = list(dict.fromkeys(d.get("answer_nuggets") or []))
    if t not in TYPES or any(a not in nug for a in answer):
        return None
    if (t == "unanswerable") != (not answer):
        return None
    docs = sorted({nug[a][0]["id"] for a in answer})
    outdated: list[str] = []
    stack = list(answer)
    while stack:
        for p in predecessors.get(stack.pop(), []):
            if p not in outdated:
                outdated.append(p)
                stack.append(p)
    idents = sorted({i for a in answer for i in nug[a][1].get("identifiers", [])})
    if t == "multi-doc" and len(docs) < 2:
        return None
    if t == "current-state" and (not outdated or any(nug[a][1].get("superseded_by") for a in answer)):
        return None  # must answer with the current state, and something must have come before it
    if t == "identifier" and not idents:
        return None
    qid = hashlib.sha256(f"{kind}\n{bank}\n{d['question']}".encode()).hexdigest()[:12]
    return {"id": f"q-{qid}", "bank": bank, "question": d["question"].strip(), "type": t, "answer": d["answer"],
            "answer_nuggets": answer, "supporting_documents": docs, "outdated": sorted(outdated),
            "identifiers": idents, "status": "drafted"}


REVIEW_RUBRIC = "question-reviewer-v1"
REVIEW_PROMPT = """You are approving a drafted {kind} question for a benchmark of a coding agent's project memory.

QUESTION ({type}: {type_help}): {question}
ANSWER: {answer}
SUPPORTING NUGGETS (the reference the answer must match):
{nuggets}
{outdated}
Keep it only if all hold: a developer on this project could really ask it; it is not trivia or leading (it does not give the answer away); the answer is right and complete per the nuggets; it fits its type (an unanswerable question must look answerable while the nuggets say nothing about it; a current-state question asks for the latest state, not an outdated one).
verdict: keep or reject. reason: one sentence."""

REVIEW_SCHEMA = {"type": "object", "properties": {"verdict": {"type": "string", "enum": ["keep", "reject"]},
                                                  "reason": {"type": "string"}}, "required": ["verdict", "reason"]}


def review_question(q: dict, nugget_texts: list[str], outdated_texts: list[str], judge) -> dict:
    nug = "\n".join(f"- {t}" for t in nugget_texts) or "(none)"
    old = ("OUTDATED STATES (asserting these as current is wrong):\n" + "\n".join(f"- {t}" for t in outdated_texts) + "\n"
           if outdated_texts else "")
    ans = judge.call(REVIEW_PROMPT.format(kind=q["kind"], type=q["type"], type_help=TYPE_HELP.get(q["type"], ""),
                                          question=q["question"], answer=q["answer"], nuggets=nug, outdated=old),
                     REVIEW_SCHEMA, rubric=REVIEW_RUBRIC, label=f"q-review:{q['id']}")["json"]
    return {"verdict": ans.get("verdict", ""), "reason": ans.get("reason", "")}


def accept_question_reviews(qs: list[dict]) -> list[dict]:
    """Keep the questions the second opinion kept; each records who confirmed it."""
    return [{**q, "status": "confirmed", "confirmed_by": "claude-second-opinion",
             "review_note": q["second_opinion"].get("reason", "")}
            for q in qs if (q.get("second_opinion") or {}).get("verdict") == "keep"]
