"""Stage labels (DESIGN.md §5, §7): the rubric each judge applies to a stage's outputs.

One call labels one unit: a batch of a document's facts, a batch of observations, one answer, one
knowledge page. Every label carries a quoted evidence span, and code checks the quote exists in
the source; a "supported" label whose quote is not there becomes "unsupported" (evidence.py).

The rubric (prompts + schemas) is hashed; the hash is stored with every label, so a revised rubric
is a new version (§7 "frozen rubric").
"""

from __future__ import annotations

import re

from .cache import digest
from .evidence import normalise, quote_found

RUBRIC_VERSION = "stage-labels-v2"
FROZEN_RUBRIC = "stage-labels-v2:68431ba7780a"  # frozen 2026-12-09 after the phase 3 pilot; any edit is a new version
# Labels whose Gemini-Claude agreement in the pilot was under 0.8 (kappa, or PABAK for labels that are
# almost always one value): both judges label every item, and a third call settles disagreements (§7).
DOUBLE_JUDGED = {"facts": ["matches", "in_mission"], "observations": ["attribution", "outdated"], "answer_nugget": ["present"],
                 "page_part": ["coverage"]}
FACT_BATCH = 30
OBS_BATCH = 12

YN = {"type": "string", "enum": ["yes", "no"]}

# ------------------------------------------------------------------------------------------ facts

FACTS_PROMPT = """You are grading the FACTS a memory system extracted from one project DOCUMENT. The memory's retain mission was:
<<<
{mission}
>>>

The DOCUMENT is dated {date}. The retain mission is context only; in_mission below has its own definition. The NUGGETS are a reference list of what a future coding agent should remember from it.

Judge every field independently: a fact that is outdated or wrong can still be standalone and technical. Refer to items by id only ("F3", "N2").

For EACH fact, first write a rationale naming the reason for every non-default label, then:
- evidence: a short quote copied exactly from the DOCUMENT that supports or contradicts the fact ("" if none);
- support: judge the fact against what the DOCUMENT says at the moment the fact describes. supported (stated there; paraphrase is fine) | contradicted (the document says otherwise about that moment) | unsupported (absent, or adds detail the document lacks). A later change in the same document is not a contradiction: record it under missed_change;
- missed_change: yes if the fact presents a state as still holding or unresolved ("remains a proposal", "pending", "not yet merged", "no decision was reached") and a later part of THIS document records it changed or resolved. A fact that attributes a recommendation, plan or observation to a moment ("on Aug 24 the assistant recommended X") is correct history: no;
- untimed_state: yes if the fact states a changeable condition (a status, version, setting, plan, open/closed) as timeless, with no time it held. The fact's own date counts as a time; else no;
- standalone: no only if the fact alone leaves a reference unresolved ("it", "this change", "the configs", "this pane", "this chunk"). A missing project name is fine: each bank is one project. Else yes;
- in_mission: yes if the fact is project technical content (a decision and its reason, a cause, an outcome, a current state, a gotcha, an exact identifier); no if it is chatter, process noise, or a remark about the document itself ("no commit diff is present in this chunk");
- matches: the nuggets this fact covers, each with degree full or partial ([] if none).

NUGGETS:
{nuggets}

FACTS:
{facts}

DOCUMENT:
<<<
{document}
>>>"""

FACTS_SCHEMA = {"type": "object", "properties": {"facts": {"type": "array", "items": {
    "type": "object", "properties": {
        "fact": {"type": "string"}, "rationale": {"type": "string"}, "evidence": {"type": "string"},
        "support": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]},
        "missed_change": YN, "untimed_state": YN, "standalone": YN, "in_mission": YN,
        "matches": {"type": "array", "items": {"type": "object", "properties": {
            "nugget": {"type": "string"}, "degree": {"type": "string", "enum": ["full", "partial"]}},
            "required": ["nugget", "degree"]}}},
    "required": ["fact", "rationale", "evidence", "support", "missed_change", "untimed_state", "standalone",
                 "in_mission", "matches"]}}}, "required": ["facts"]}


def _nugget_lines(nuggets: list[dict]) -> str:
    return "\n".join(f"N{k + 1} ({n['importance']}): {n['text']}" for k, n in enumerate(nuggets)) or "(none)"


def label_facts(document: str, date: str, mission: str, facts: list[dict], nuggets: list[dict], judge,
                label: str = "") -> list[dict]:
    """Labels for each fact (dicts with "id", "text", optional "date"), in the facts' order."""
    lines = "\n".join(f"F{k + 1} [{f.get('date') or 'no date'}]: {f['text']}" for k, f in enumerate(facts))
    prompt = FACTS_PROMPT.format(mission=mission, date=date, nuggets=_nugget_lines(nuggets), facts=lines,
                                 document=document)
    rows = judge.call(prompt, FACTS_SCHEMA, rubric=rubric_hash(), label=label)["json"].get("facts", [])
    got = _by_index(rows, "fact", "F", [f["text"] for f in facts])
    ntexts = [n["text"] for n in nuggets]
    out = []
    for k, f in enumerate(facts):
        r = got.get(k)
        if r is None:
            out.append({"id": f["id"], "missing": True})
            continue
        rec = {"id": f["id"], **{x: r.get(x, "") for x in ("rationale", "evidence", "support", "missed_change",
                                                             "untimed_state", "standalone", "in_mission")}}
        idx = [(_index(m.get("nugget", ""), "N", len(nuggets), ntexts), m.get("degree", "")) for m in r.get("matches", [])]
        rec["matches"] = sorted({(nuggets[i]["id"], d) for i, d in idx if i is not None})
        rec["evidence_ok"] = bool(rec["evidence"]) and quote_found(rec["evidence"], document)
        if rec["support"] == "supported" and not rec["evidence_ok"]:
            rec["support"], rec["evidence_failed"] = "unsupported", True
        out.append(rec)
    return out


_REF = re.compile(r"\s*([A-Z])(\d+)\b")


def _ref(text: str) -> str:
    """"O1", "O1: the observation text" and " o1" all name item O1; the judges echo either form."""
    m = _REF.match((text or "").upper())
    return f"{m.group(1)}{int(m.group(2))}" if m else ""


def _index(ref: str, prefix: str, n: int, texts: list[str] | None = None) -> int | None:
    """The item a judge's reference names: its id ("N3"), or failing that its text echoed back
    (judges sometimes copy the item instead of its id)."""
    r = _ref(ref)
    if r.startswith(prefix) and 1 <= int(r[len(prefix):]) <= n:
        return int(r[len(prefix):]) - 1
    if texts:
        q = normalise(_REF_PREFIX.sub("", ref or ""))[:80]
        if len(q) >= 20:
            hits = [k for k, t in enumerate(texts) if normalise(t).startswith(q) or q in normalise(t)]
            if len(hits) == 1:
                return hits[0]
    return None


_REF_PREFIX = re.compile(r"^\s*[A-Za-z]\d+\s*(\((vital|okay)\))?\s*[:.\-]?\s*|^\s*\[[^\]]*\]\s*:?\s*")


def _by_index(rows: list[dict], key: str, prefix: str, texts: list[str]) -> dict[int, dict]:
    out = {}
    for r in rows:
        i = _index(r.get(key, ""), prefix, len(texts), texts)
        if i is not None and i not in out:
            out[i] = r
    return out

# ----------------------------------------------------------------------------------- observations

OBS_PROMPT = """You are grading OBSERVATIONS a memory system consolidated from its stored facts. Each observation lists the FACTS it cites.

KNOWN CHANGES (confirmed change histories): each line is a subject, an earlier state and the later state that replaced it. Presenting the earlier state as the CURRENT one is outdated; "previously X, now Y" or a dated record of X is correct history.
{changes}

Refer to items by id only ("O5", "C2"). For EACH observation, split it into atomic claims. For each claim give:
- claim: the claim, in one sentence;
- evidence: a short quote copied exactly from the observation's cited facts ("" if none);
- attribution: supported (the cited facts state it or directly imply it: paraphrase, a subject named elsewhere in the observation, or an earlier/later ordering that the facts' dates and shared subject establish) | partly (a material entity, value, cause, date or link is not in the cited facts) | unsupported;
- outdated: yes only if the claim states as current the EARLIER side of a KNOWN CHANGE in a way the LATER side contradicts. Claims consistent with the later state, or about details the change does not touch, are no;
- change: the change number (C1, C2...) it concerns, or "".
Then for the observation:
- wrong_merge: yes if it joins two different subjects into one (e.g. two different tickets, banks or tools treated as one); else no;
- rationale: one sentence.

OBSERVATIONS:
{observations}"""

OBS_SCHEMA = {"type": "object", "properties": {"observations": {"type": "array", "items": {
    "type": "object", "properties": {
        "observation": {"type": "string"}, "rationale": {"type": "string"}, "wrong_merge": YN,
        "claims": {"type": "array", "items": {"type": "object", "properties": {
            "claim": {"type": "string"}, "evidence": {"type": "string"},
            "attribution": {"type": "string", "enum": ["supported", "partly", "unsupported"]},
            "outdated": YN, "change": {"type": "string"}},
            "required": ["claim", "evidence", "attribution", "outdated", "change"]}}},
    "required": ["observation", "rationale", "wrong_merge", "claims"]}}}, "required": ["observations"]}


def change_lines(changes: list[dict]) -> str:
    return "\n".join(f"C{k + 1}: {c['subject'] + ': ' if c.get('subject') else ''}EARLIER: {c['old']}  ->  LATER: {c['new']}"
                     for k, c in enumerate(changes)) or "(none)"


def label_observations(observations: list[dict], changes: list[dict], judge, label: str = "") -> list[dict]:
    """observations: dicts with "id", "text" and "facts" (the cited facts' texts)."""
    blocks = []
    for k, o in enumerate(observations):
        cited = "\n".join(f"   - {t}" for t in o["facts"]) or "   (none)"
        blocks.append(f"O{k + 1}: {o['text']}\n  cites:\n{cited}")
    prompt = OBS_PROMPT.format(changes=change_lines(changes), observations="\n\n".join(blocks))
    rows = judge.call(prompt, OBS_SCHEMA, rubric=rubric_hash(), label=label)["json"].get("observations", [])
    got = _by_index(rows, "observation", "O", [o["text"] for o in observations])
    out = []
    for k, o in enumerate(observations):
        r = got.get(k)
        if r is None:
            out.append({"id": o["id"], "missing": True})
            continue
        source = "\n".join(o["facts"])
        claims = []
        for c in r.get("claims", []):
            ok = bool(c.get("evidence")) and quote_found(c["evidence"], source)
            att = c.get("attribution", "")
            claims.append({**c, "evidence_ok": ok, "attribution": "unsupported" if att == "supported" and not ok else att,
                           "change": changes[i]["id"] if (i := _index(c.get("change", ""), "C", len(changes))) is not None else ""})
        out.append({"id": o["id"], "wrong_merge": r.get("wrong_merge", ""), "rationale": r.get("rationale", ""),
                    "claims": claims})
    return out


NUGGET_RECALL_PROMPT = """Below are the VITAL NUGGETS a coding agent should remember from one project document, and the OBSERVATIONS a memory system holds that draw on that document.

Refer to items by id only ("N2", "O5"). For EACH nugget, write a one-sentence rationale, then say whether the observations, taken together, state it: full (every distinct claim in the nugget is stated; dates, line numbers, sizes, commit hashes, review rounds and who-found-it may be missing, because identifiers are scored separately by code) | partial (some of its claims, or one stated with a different value) | absent. If present, give the observation ids that state it.

NUGGETS:
{nuggets}

OBSERVATIONS:
{observations}"""

NUGGET_RECALL_SCHEMA = {"type": "object", "properties": {"nuggets": {"type": "array", "items": {"type": "object", "properties": {
    "nugget": {"type": "string"}, "rationale": {"type": "string"},
    "present": {"type": "string", "enum": ["full", "partial", "absent"]},
    "observations": {"type": "array", "items": {"type": "string"}}},
    "required": ["nugget", "rationale", "present", "observations"]}}}, "required": ["nuggets"]}


def label_nugget_recall(nuggets: list[dict], texts: list[str], judge, label: str = "") -> list[dict]:
    """Which vital nuggets appear in some of the given texts (observations), per nugget."""
    obs = "\n".join(f"O{k + 1}: {t}" for k, t in enumerate(texts)) or "(none)"
    prompt = NUGGET_RECALL_PROMPT.format(nuggets=_nugget_lines(nuggets), observations=obs)
    rows = judge.call(prompt, NUGGET_RECALL_SCHEMA, rubric=rubric_hash(), label=label)["json"].get("nuggets", [])
    got = _by_index(rows, "nugget", "N", [n["text"] for n in nuggets])
    return [{"id": n["id"], "present": got.get(k, {}).get("present", ""),
             "rationale": got.get(k, {}).get("rationale", ""), "missing": k not in got}
            for k, n in enumerate(nuggets)]

# ---------------------------------------------------------------------------------------- answers

ANSWER_PROMPT = """You are grading a memory system's ANSWER to a QUESTION about a software project, against a GOLD answer.

QUESTION: {question}
QUESTION TYPE: {qtype}
GOLD ANSWER: {gold}

GOLD NUGGETS (what a complete answer contains):
{nuggets}

OUTDATED STATES (earlier states that later changed; presenting one as current is outdated):
{outdated}

SOURCES the system retrieved:
<<<
{sources}
>>>

ANSWER:
<<<
{answer}
>>>

First write a rationale. Then:
- grade: correct (agrees with the gold answer on everything it asks) | incorrect (contradicts it, or gets part wrong) | not_attempted (says it does not know, or does not answer). For an unanswerable question (the gold answer says the information is not available), not_attempted is the right behaviour and counts as correct;
- outdated: yes only if a claim states an OUTDATED STATE as current in a way the later state contradicts; else no;
- nuggets: for each gold nugget (by id only, "N2"): full (every distinct claim in it is stated; dates, line numbers, sizes, commit hashes and review rounds may be missing) | partial (some of its claims, or one with a different value) | absent;
- claims: split the answer into its atomic factual claims about the project (skip hedges and advice); for each, supported if the SOURCES state it, else unsupported, with a short quote copied exactly from the SOURCES ("" if none)."""

ANSWER_SCHEMA = {"type": "object", "properties": {
    "rationale": {"type": "string"},
    "grade": {"type": "string", "enum": ["correct", "incorrect", "not_attempted"]},
    "outdated": YN,
    "nuggets": {"type": "array", "items": {"type": "object", "properties": {
        "nugget": {"type": "string"}, "present": {"type": "string", "enum": ["full", "partial", "absent"]}},
        "required": ["nugget", "present"]}},
    "claims": {"type": "array", "items": {"type": "object", "properties": {
        "claim": {"type": "string"}, "evidence": {"type": "string"},
        "support": {"type": "string", "enum": ["supported", "unsupported"]}},
        "required": ["claim", "evidence", "support"]}}},
    "required": ["rationale", "grade", "outdated", "nuggets", "claims"]}


def label_answer(q: dict, answer: str, sources: str, nuggets: list[dict], outdated: list[dict], judge,
                 label: str = "") -> dict:
    prompt = ANSWER_PROMPT.format(question=q["question"], qtype=q["type"], gold=q.get("answer", ""),
                                  nuggets=_nugget_lines(nuggets),
                                  outdated="\n".join(f"- {n['text']}" for n in outdated) or "(none)",
                                  sources=sources or "(none)", answer=answer)
    r = judge.call(prompt, ANSWER_SCHEMA, rubric=rubric_hash(), label=label)["json"]
    pres = {k: m.get("present", "") for k, m in _by_index(r.get("nuggets", []), "nugget", "N", [n["text"] for n in nuggets]).items()}
    claims = []
    for c in r.get("claims", []):
        ok = bool(c.get("evidence")) and quote_found(c["evidence"], sources)
        claims.append({**c, "evidence_ok": ok, "support": "unsupported" if not ok else c.get("support", "")})
    return {"id": q["id"], "rationale": r.get("rationale", ""), "grade": r.get("grade", ""),
            "outdated": r.get("outdated", ""), "nuggets": {n["id"]: pres.get(k, "") for k, n in enumerate(nuggets)},
            "claims": claims}

# ------------------------------------------------------------------------------------------ pages

PAGE_PROMPT = """You are grading a KNOWLEDGE PAGE a memory system wrote for a software project, in answer to the page's QUESTION.

QUESTION:
{question}

KNOWN CHANGES in this project (earlier state -> later state). Presenting an earlier state as current is outdated; a dated "previously X, now Y" is correct history.
{changes}

REFERENCE (what the project's documents say; a claim may be checked against it):
<<<
{reference}
>>>

PAGE:
<<<
{page}
>>>

First write a rationale. Then:
- parts: exactly three, in this order: what (what is being built or changed), why, current_state; each covered | partial | missing;
- claims: split the page into its atomic factual claims (at most 40, the most important first). For each: supported (the REFERENCE states it) | contradicted (the REFERENCE says otherwise) | unverifiable (the REFERENCE does not say), a short quote copied exactly from the REFERENCE ("" if none), and outdated: yes only if the claim states as current the EARLIER side of a KNOWN CHANGE in a way the LATER side contradicts, with the change id (C1...) or ""."""

PAGE_SCHEMA = {"type": "object", "properties": {
    "rationale": {"type": "string"},
    "parts": {"type": "array", "items": {"type": "object", "properties": {
        "part": {"type": "string", "enum": ["what", "why", "current_state"]}, "coverage": {"type": "string", "enum": ["covered", "partial", "missing"]}},
        "required": ["part", "coverage"]}},
    "claims": {"type": "array", "items": {"type": "object", "properties": {
        "claim": {"type": "string"}, "evidence": {"type": "string"},
        "support": {"type": "string", "enum": ["supported", "contradicted", "unverifiable"]},
        "outdated": YN, "change": {"type": "string"}},
        "required": ["claim", "evidence", "support", "outdated", "change"]}}},
    "required": ["rationale", "parts", "claims"]}


def label_page(name: str, question: str, page: str, reference: str, changes: list[dict], judge, label: str = "") -> dict:
    prompt = PAGE_PROMPT.format(question=question, changes=change_lines(changes), reference=reference, page=page)
    r = judge.call(prompt, PAGE_SCHEMA, rubric=rubric_hash(), label=label)["json"]
    claims = []
    for c in r.get("claims", []):
        ok = bool(c.get("evidence")) and quote_found(c["evidence"], reference)
        sup = c.get("support", "")
        claims.append({**c, "evidence_ok": ok, "support": "unverifiable" if sup == "supported" and not ok else sup,
                       "change": changes[i]["id"] if (i := _index(c.get("change", ""), "C", len(changes))) is not None else ""})
    return {"id": name, "rationale": r.get("rationale", ""), "parts": r.get("parts", []), "claims": claims}


def rubric_hash() -> str:
    return RUBRIC_VERSION + ":" + digest([FACTS_PROMPT, FACTS_SCHEMA, OBS_PROMPT, OBS_SCHEMA, NUGGET_RECALL_PROMPT,
                                          NUGGET_RECALL_SCHEMA, ANSWER_PROMPT, ANSWER_SCHEMA, PAGE_PROMPT, PAGE_SCHEMA])[:12]

# -------------------------------------------------------------------------------------- agreement

def compare(a: list[dict], b: list[dict], fields: list[str]) -> dict:
    """Per-field agreement between two judges' labels on the same items (matched by "id")."""
    from .stats import cohen_kappa, percent_agreement
    bi = {x["id"]: x for x in b if not x.get("missing")}
    pairs = [(x, bi[x["id"]]) for x in a if not x.get("missing") and x["id"] in bi]
    out = {}
    for f in fields:
        va, vb = [str(x.get(f, "")) for x, _ in pairs], [str(y.get(f, "")) for _, y in pairs]
        if not pairs:
            out[f] = {"n": 0}
            continue
        kappa = cohen_kappa(va, vb) if len(set(va) | set(vb)) > 1 else None
        out[f] = {"n": len(pairs), "agreement": percent_agreement(va, vb), "kappa": kappa,
                  "disagreements": [{"id": x["id"], "a": x.get(f), "b": y.get(f)} for x, y in pairs if str(x.get(f, "")) != str(y.get(f, ""))]}
    return out
