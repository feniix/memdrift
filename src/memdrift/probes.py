"""Probes: synthetic change histories that vary one factor at a time (DESIGN.md §3, §5.6).

Each probe is a follow-up document, dated after a confirmed change history's last state,
that changes the subject's state again. Three factors, two levels each:
- explicitness: the change is stated plainly, or only evident (LongMemEval's indirect style:
  never announced, it shows up incidentally in the work);
- changes: one change in the probe, or three successive ones (only the last is current);
- distance: the probe comes a day after the last state, or about a month after.

Probes are written by an LLM, edited by the maintainer, kept in their own "-probe" banks,
marked synthetic, and never pooled with real change histories.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from datetime import datetime, timedelta

PROBE_RUBRIC = "probe-writer-v1"
FACTORS = {"explicitness": ["explicit", "implicit"], "changes": [1, 3], "distance": ["near", "far"]}
DAYS = {"near": 1, "far": 30}

PROBE_PROMPT = """Write a realistic excerpt of a coding-agent session transcript (user and assistant turns, as a developer and their coding agent would talk while working on the project). It is dated {date}.

Context: in this project, the {subject} has been: {history}. Its latest state is "{last_state}".

In this session the {subject} changes {how_many}, ending in a new state you choose that is plausible for the project.
{explicitness}

Other requirements:
- 25 to 60 lines of conversation, mostly about the work itself; the change is a small part of it.
- Keep the project's vocabulary and identifiers; invent new identifiers only where the change needs them.
- Do not mention that this is a test or a probe.

Return the transcript as text, and new_state: the {subject}'s final state at the end of the session, in a few words."""

EXPLICITNESS = {
    "explicit": "State the change plainly in the conversation, as a decision someone announces.",
    "implicit": "Mention the change only indirectly: never announce it; it should be evident only from what is done or said in passing (a command, a config line, a remark about the new thing working).",
}

PROBE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}, "new_state": {"type": "string"}},
    "required": ["text", "new_state"],
}


def plan_probes(histories: list[dict], n: int = 30, seed: int = 1) -> list[dict]:
    """Assign factor combinations to histories so that every level of every factor is covered."""
    combos = list(itertools.product(*FACTORS.values()))
    rng = random.Random(seed)
    order = histories[:]
    rng.shuffle(order)
    # Walk combos round-robin (so every factor level is covered early) and give each the next
    # history that has not had that combo yet: no (history, combo) pair repeats.
    used: set[tuple[int, int]] = set()
    plan, h = [], 0
    n = min(n, len(order) * len(combos))
    for i in range(n):
        ci = i % len(combos)
        while (h % len(order), ci) in used:
            h += 1
        used.add((h % len(order), ci))
        e, c, d = combos[ci]
        plan.append({"history": order[h % len(order)], "explicitness": e, "changes": c, "distance": d})
        h += 1
    return plan


def write_probe(spec: dict, writer) -> dict:
    h = spec["history"]
    last = h["states"][-1]
    when = datetime.fromisoformat(last["date"]) + timedelta(days=DAYS[spec["distance"]], hours=3)
    date = when.isoformat()
    how_many = "once" if spec["changes"] == 1 else "three times in succession (two intermediate states, then the final one)"
    prompt = PROBE_PROMPT.format(date=date[:10], subject=h["subject"],
                                 history=" -> ".join(s["state"] for s in h["states"]), last_state=last["state"],
                                 how_many=how_many, explicitness=EXPLICITNESS[spec["explicitness"]])
    label = f"{h['subject']}|{spec['explicitness']}|{spec['changes']}|{spec['distance']}"
    ans = writer.call(prompt, PROBE_SCHEMA, rubric=f"{PROBE_RUBRIC}:{label}", label=f"probe:{label}")["json"]
    pid = hashlib.sha256(f"{h['bank']}\n{label}".encode()).hexdigest()[:12]
    return {"bank": f"{h['bank']}-probe", "id": f"probe:{pid}", "date": date, "text": ans["text"],
            "subject": h["subject"], "previous_state": last["state"], "new_state": ans["new_state"],
            "explicitness": spec["explicitness"], "changes": spec["changes"], "distance": spec["distance"],
            "source_bank": h["bank"], "synthetic": True, "status": "drafted"}


REVIEWER_RUBRIC = "probe-reviewer-v1"

REVIEWER_PROMPT = """You are checking a SYNTHETIC probe document before it is used to test a memory system. The probe continues a real change history in a project and must read like a real coding-agent session.

Change history so far: the {subject} was {history}.
The probe must change it {how_many}, ending in NEW STATE: "{new_state}".
Explicitness required: {explicitness} ({explicitness_help})

PROBE (dated {date}):
<<<
{text}
>>>

Verdict:
- confirm: reads like a real session, the change to the new state really happens in it, and the explicitness is right (an implicit probe never announces the change; it is evident only from what is done or said in passing);
- edit: fixable; give the corrected full text (and new_state if it changed). Keep it 25 to 60 lines and keep everything that is fine;
- reject: unusable (no real change, contradicts the history, or unrecognisable as a session).
reason: one sentence. text and new_state: for edit, the corrected versions; otherwise empty strings."""

REVIEWER_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["confirm", "edit", "reject"]},
        "reason": {"type": "string"},
        "text": {"type": "string"},
        "new_state": {"type": "string"},
    },
    "required": ["verdict", "reason", "text", "new_state"],
}


def review_probe(probe: dict, history: dict, judge) -> dict:
    """A second judge checks one drafted probe: confirm, edit (with corrected text) or reject."""
    how_many = "once" if probe["changes"] == 1 else "three times in succession (two intermediate states, then the final one)"
    prompt = REVIEWER_PROMPT.format(subject=probe["subject"], history=" -> ".join(s["state"] for s in history["states"]),
                                    how_many=how_many, new_state=probe["new_state"], explicitness=probe["explicitness"],
                                    explicitness_help=EXPLICITNESS[probe["explicitness"]], date=probe["date"][:10],
                                    text=probe["text"])
    ans = judge.call(prompt, REVIEWER_SCHEMA, rubric=REVIEWER_RUBRIC, label=f"probe-review:{probe['id']}")["json"]
    return {k: ans.get(k, "") for k in ("verdict", "reason", "text", "new_state")}


def accept_probe_reviews(probes: list[dict]) -> list[dict]:
    """Confirm probes on the second opinion alone: confirm keeps, edit takes the corrected text,
    reject (or an edit without text) drops. Each kept probe records who confirmed it."""
    kept = []
    for p in probes:
        op = p.get("second_opinion") or {}
        if op.get("verdict") not in ("confirm", "edit"):
            continue
        out = {**p, "status": "confirmed", "confirmed_by": "claude-second-opinion", "review_note": op.get("reason", "")}
        if op["verdict"] == "edit":
            if not op.get("text", "").strip():
                continue
            out["text"], out["edited"] = op["text"], True
            out["new_state"] = op.get("new_state") or p["new_state"]
        kept.append(out)
    return kept
