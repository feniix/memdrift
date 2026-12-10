"""Seam: question drafting, probes, approval round-trips, and the budget gate (DESIGN.md §3, §11)."""

import json

import pytest

from memdrift.approvals import from_labels, to_label_items
from memdrift.budget import Estimate
from memdrift.probes import plan_probes, write_probe
from memdrift.questions import GOLD_MIX, draft_questions
from memdrift.runner import BudgetGateError, gate

BANK = "coding-agent::project-c"
REFS = {
    (BANK, "conversation:old"): {"bank": BANK, "id": "conversation:old", "date": "2026-09-14T00:00:00+00:00", "nuggets": [
        {"id": "conversation:old#0", "text": "As of 2026-09-14 the reranker cap is 300.", "importance": "vital",
         "identifiers": [], "superseded_by": "conversation:new#0"}]},
    (BANK, "conversation:new"): {"bank": BANK, "id": "conversation:new", "date": "2026-11-18T00:00:00+00:00", "nuggets": [
        {"id": "conversation:new#0", "text": "As of 2026-11-18 the reranker cap HINDSIGHT_API_RERANKER_MAX_CANDIDATES is 100.",
         "importance": "vital", "identifiers": ["HINDSIGHT_API_RERANKER_MAX_CANDIDATES"], "superseded_by": None},
        {"id": "conversation:new#1", "text": "MiniLM-L6 is the CPU fallback.", "importance": "okay", "identifiers": [],
         "superseded_by": None}]},
    (BANK, "gitlog:x"): {"bank": BANK, "id": "gitlog:x", "date": "2026-11-19T00:00:00+00:00", "nuggets": [
        {"id": "gitlog:x#0", "text": "Commit 7b7f3eb flushed the CUDA cache per request.", "importance": "vital",
         "identifiers": ["7b7f3eb"], "superseded_by": None}]},
}


class Drafter:
    def __init__(self, questions):
        self.questions, self.prompts = questions, []

    def call(self, prompt, schema, rubric, label=""):
        self.prompts.append(prompt)
        return {"json": {"questions": self.questions}}


def q(text, type_, nuggets):
    return {"question": text, "type": type_, "answer": "...", "answer_nuggets": nuggets}


DRAFTS = [
    q("What is the reranker candidate cap?", "current-state", ["conversation:new#0"]),
    q("Which commit flushed the CUDA cache, and what is the reranker cap?", "multi-doc", ["gitlog:x#0", "conversation:new#0"]),
    q("Which env var sets the cap?", "identifier", ["conversation:new#0"]),
    q("What is the GPU fallback reranker?", "unanswerable", []),
    q("Which reranker is the CPU fallback?", "multi-doc", ["conversation:new#1"]),  # one document only: dropped
    q("What is the cap?", "current-state", ["conversation:new#1"]),  # supersedes nothing: dropped
    q("Which env var?", "identifier", ["conversation:new#1"]),  # no identifier: dropped
    q("Made-up nugget", "identifier", ["nope#9"]),  # unknown nugget: dropped
    q("what is the reranker candidate cap", "current-state", ["conversation:new#0"]),  # duplicate wording: dropped
]


def test_questions_are_checked_by_code_and_get_derived_fields():
    out = draft_questions(REFS, [Drafter(DRAFTS)], per_bank={BANK: 9}, mix=GOLD_MIX)
    by_q = {x["question"]: x for x in out}
    assert set(by_q) == {"What is the reranker candidate cap?",
                         "Which commit flushed the CUDA cache, and what is the reranker cap?",
                         "Which env var sets the cap?", "What is the GPU fallback reranker?"}
    cur = by_q["What is the reranker candidate cap?"]
    assert cur["outdated"] == ["conversation:old#0"]  # derived from the supersession link, not the LLM
    assert cur["supporting_documents"] == ["conversation:new"]
    md = by_q["Which commit flushed the CUDA cache, and what is the reranker cap?"]
    assert md["supporting_documents"] == ["conversation:new", "gitlog:x"]
    assert by_q["Which env var sets the cap?"]["identifiers"] == ["HINDSIGHT_API_RERANKER_MAX_CANDIDATES"]
    assert all(x["bank"] == BANK and x["status"] == "drafted" for x in out)


def test_drafting_prompt_carries_nuggets_dates_and_supersession():
    d = Drafter([])
    draft_questions(REFS, [d], per_bank={BANK: 10}, mix=GOLD_MIX)
    p = d.prompts[0]
    assert "conversation:old#0" in p and "2026-09-14" in p and "superseded by conversation:new#0" in p


def test_drafting_splits_work_across_judges():
    a, b = Drafter([]), Drafter([])
    draft_questions(REFS, [a, b], per_bank={BANK: 20}, mix=GOLD_MIX)
    assert len(a.prompts) == 1 and len(b.prompts) == 1


# --- probes ----------------------------------------------------------------------------------

HISTORIES = [{"bank": BANK, "subject": f"subject {i}", "states": [
    {"state": "A", "document_id": "conversation:old", "date": "2026-09-14T00:00:00+00:00"},
    {"state": "B", "document_id": "conversation:new", "date": "2026-11-18T00:00:00+00:00"}]} for i in range(5)]


def test_probe_plan_covers_every_factor_level():
    plan = plan_probes(HISTORIES, n=8, seed=1)
    assert len(plan) == 8
    for factor, levels in {"explicitness": {"explicit", "implicit"}, "changes": {1, 3}, "distance": {"near", "far"}}.items():
        assert {p[factor] for p in plan} == levels


class ProbeWriter:
    def call(self, prompt, schema, rubric, label=""):
        self.prompt = prompt
        return {"json": {"text": "Session: we finally moved to C after the outage.", "new_state": "C"}}


def test_probe_is_dated_after_the_history_and_marked_synthetic():
    spec = {"history": HISTORIES[0], "explicitness": "implicit", "changes": 1, "distance": "far"}
    w = ProbeWriter()
    probe = write_probe(spec, w)
    assert probe["synthetic"] is True and probe["bank"].endswith("-probe")
    assert probe["date"] > "2026-12-01"  # far: about 30 days after the last state (2026-11-18)
    assert probe["new_state"] == "C" and probe["status"] == "drafted"
    assert "indirectly" in w.prompt  # LongMemEval-style: the change is never announced outright
    near = write_probe({**spec, "distance": "near"}, ProbeWriter())
    assert "2026-11-18" < near["date"] < "2026-11-21"


# --- approvals -------------------------------------------------------------------------------

def test_approval_round_trip_with_edits():
    records = [{"key": "h1", "subject": "cap", "states": [{"state": "300"}, {"state": "100"}]},
               {"key": "h2", "subject": "tokens", "states": []}]
    spec = to_label_items("change-histories", records, show=lambda r: [{"title": "Subject", "text": r["subject"]}],
                          editable="states_json")
    assert spec["fields"][0]["choices"] == ["confirm", "reject"]
    assert any(f.get("type") == "text" for f in spec["fields"])
    assert all(set(it) == {"id", "show"} for it in spec["items"])
    labels = {"labels": {"h1": {"verdict": "confirm", "edit": json.dumps([{"state": "300"}, {"state": "120"}]), "note": ""},
                         "h2": {"verdict": "reject", "edit": "", "note": "not a change"}}}
    kept = from_labels(records, labels, editable="states_json")
    assert [r["key"] for r in kept] == ["h1"]
    assert kept[0]["states"] == [{"state": "300"}, {"state": "120"}] and kept[0]["status"] == "confirmed"


# --- budget gate -----------------------------------------------------------------------------

def test_gate_refuses_when_the_estimate_exceeds_the_cap():
    gate(Estimate(calls=10, usd=4.0, claude_calls=2), cap=5.0)
    with pytest.raises(BudgetGateError, match=r"\$6\.00"):
        gate(Estimate(calls=10, usd=6.0, claude_calls=2), cap=5.0)
    with pytest.raises(BudgetGateError):
        gate(Estimate(calls=10, usd=1.0, claude_calls=2), cap=None)  # no cap set: never start


def test_current_state_answered_with_an_outdated_state_is_dropped():
    chain = {**REFS, (BANK, "conversation:newer"): {"bank": BANK, "id": "conversation:newer", "date": "2026-12-01T00:00:00+00:00",
             "nuggets": [{"id": "conversation:newer#0", "text": "As of 2026-12-01 the cap is 50.", "importance": "vital",
                          "identifiers": [], "superseded_by": None}]}}
    chain[(BANK, "conversation:new")] = {**REFS[(BANK, "conversation:new")], "nuggets": [
        {**REFS[(BANK, "conversation:new")]["nuggets"][0], "superseded_by": "conversation:newer#0"},
        REFS[(BANK, "conversation:new")]["nuggets"][1]]}
    out = draft_questions(chain, [Drafter([q("What is the cap now?", "current-state", ["conversation:new#0"])])],
                          per_bank={BANK: 1}, mix=GOLD_MIX)
    assert out == []


def test_gold_and_query_questions_with_the_same_wording_get_different_ids():
    gold = draft_questions(REFS, [Drafter(DRAFTS[:1])], per_bank={BANK: 1}, mix=GOLD_MIX, kind="gold")
    query = draft_questions(REFS, [Drafter(DRAFTS[:1])], per_bank={BANK: 1}, mix=GOLD_MIX, kind="query")
    assert gold[0]["id"] != query[0]["id"]


@pytest.mark.parametrize("n_hist", [0, 1, 2, 3, 4, 6, 8, 12, 13])
def test_probe_plan_has_no_duplicates(n_hist):
    plan = plan_probes(HISTORIES[:1] * 0 + [{**HISTORIES[0], "subject": f"s{i}"} for i in range(n_hist)], n=30, seed=1)
    keys = [(p["history"]["subject"], p["explicitness"], p["changes"], p["distance"]) for p in plan]
    assert len(keys) == len(set(keys)) == min(30, 8 * n_hist)


def test_probe_second_opinion_and_acceptance():
    from memdrift.probes import accept_probe_reviews, review_probe

    class Reviewer:
        def __init__(self, answer):
            self.answer, self.prompts = answer, []

        def call(self, prompt, schema, rubric, label=""):
            self.prompts.append(prompt)
            return {"json": self.answer}

    base = {"id": "probe:1", "subject": "cap", "previous_state": "B", "new_state": "C", "explicitness": "implicit",
            "changes": 1, "distance": "far", "text": "user: we finally moved to C", "status": "drafted", "date": "2026-12-18T03:00:00+00:00"}
    r = Reviewer({"verdict": "edit", "reason": "announces the change", "text": "user: ran with C, fine", "new_state": "C"})
    op = review_probe(base, HISTORIES[0], r)
    assert op["verdict"] == "edit" and "implicit" in r.prompts[0] and "A -> B" in r.prompts[0]
    probes = [{**base, "second_opinion": op},
              {**base, "id": "probe:2", "second_opinion": {"verdict": "confirm", "reason": "", "text": "", "new_state": ""}},
              {**base, "id": "probe:3", "second_opinion": {"verdict": "reject", "reason": "", "text": "", "new_state": ""}},
              {**base, "id": "probe:4", "second_opinion": {"verdict": "edit", "reason": "", "text": "  ", "new_state": ""}}]
    out = {p["id"]: p for p in accept_probe_reviews(probes)}
    assert set(out) == {"probe:1", "probe:2"}  # rejected, and an edit with no text, are left out
    assert out["probe:1"]["text"] == "user: ran with C, fine" and out["probe:1"]["edited"] is True
    assert out["probe:2"]["text"] == base["text"] and out["probe:2"]["confirmed_by"] == "claude-second-opinion"


def test_question_review_and_acceptance():
    from memdrift.questions import accept_question_reviews, review_question

    class R:
        def __init__(self, a):
            self.a, self.prompts = a, []

        def call(self, prompt, schema, rubric, label=""):
            self.prompts.append(prompt)
            return {"json": self.a}

    q = {"id": "q-1", "kind": "gold", "type": "current-state", "question": "What is the cap now?", "answer": "100",
         "answer_nuggets": ["d#0"], "outdated": ["c#0"], "status": "drafted"}
    r = R({"verdict": "keep", "reason": "real question, answer matches d#0"})
    op = review_question(q, ["As of 2026-11-18 the cap is 100."], ["As of 2026-09-14 the cap is 300."], r)
    assert op["verdict"] == "keep" and "the cap is 300" in r.prompts[0] and "current-state" in r.prompts[0]
    qs = [{**q, "second_opinion": op}, {**q, "id": "q-2", "second_opinion": {"verdict": "reject", "reason": "trivia"}},
          {**q, "id": "q-3", "second_opinion": {"verdict": "", "reason": "(failed)"}}]
    out = accept_question_reviews(qs)
    assert [x["id"] for x in out] == ["q-1"] and out[0]["status"] == "confirmed"
    assert out[0]["confirmed_by"] == "claude-second-opinion"
