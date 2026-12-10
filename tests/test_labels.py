"""Seam: stage labels (DESIGN.md §5, §7) — prompt in, labels out, evidence checked by code."""

from memdrift.labels import FROZEN_RUBRIC, compare, rubric_hash, label_answer, label_facts, label_observations


class Judge:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def call(self, prompt, schema, rubric, label=""):
        self.prompts.append(prompt)
        return {"json": self.reply}


DOC = "user: switch the reranker to hs-rerank-1\nassistant: done, the cap stays at 100"
NUGGETS = [{"id": "d#0", "importance": "vital", "text": "The reranker is hs-rerank-1."},
           {"id": "d#1", "importance": "okay", "text": "The reranker cap is 100."}]
FACTS = [{"id": "f1", "text": "The reranker was switched to hs-rerank-1.", "date": "2026-11-03"},
         {"id": "f2", "text": "The cap was raised to 300.", "date": "2026-11-03"}]


def fact(n, support, evidence, matches=()):
    return {"fact": n, "rationale": "r", "evidence": evidence, "support": support, "missed_change": "no",
            "untimed_state": "no", "standalone": "yes", "in_mission": "yes",
            "matches": [{"nugget": m, "degree": "full"} for m in matches]}


def test_fact_labels_map_back_to_facts_and_nuggets():
    j = Judge({"facts": [fact("F2", "contradicted", "the cap stays at 100"),
                         fact("F1", "supported", "switch the reranker to hs-rerank-1", ["N1"])]})
    out = label_facts(DOC, "2026-11-03", "mission", FACTS, NUGGETS, j)
    assert [o["id"] for o in out] == ["f1", "f2"]
    assert out[0]["support"] == "supported" and out[0]["matches"] == [("d#0", "full")]
    assert out[1]["support"] == "contradicted"
    assert "N2 (okay): The reranker cap is 100." in j.prompts[0] and "F2 [2026-11-03]" in j.prompts[0]


def test_a_supported_fact_whose_quote_is_not_in_the_document_becomes_unsupported():
    j = Judge({"facts": [fact("F1", "supported", "we moved to jina"), fact("F2", "supported", "", ["N9"])]})
    out = label_facts(DOC, "d", "m", FACTS, NUGGETS, j)
    assert out[0]["support"] == "unsupported" and out[0]["evidence_failed"]
    assert out[1]["support"] == "unsupported" and out[1]["matches"] == []  # N9 does not exist


def test_items_are_matched_when_the_judge_echoes_their_text():
    j = Judge({"facts": [fact("F1: The reranker was switched", "supported", "hs-rerank-1", ["N1: The reranker"])]})
    out = label_facts(DOC, "d", "m", FACTS[:1], NUGGETS, j)
    assert out[0]["support"] == "supported" and out[0]["matches"] == [("d#0", "full")]


def test_a_fact_the_judge_skipped_is_marked_missing():
    out = label_facts(DOC, "d", "m", FACTS, NUGGETS, Judge({"facts": [fact("F1", "supported", "hs-rerank-1")]}))
    assert out[1] == {"id": "f2", "missing": True}


def test_observation_claims_check_evidence_against_cited_facts_and_name_the_change():
    obs = [{"id": "o1", "text": "The reranker is MiniLM.", "facts": ["The reranker was MiniLM until 11-03."]}]
    changes = [{"id": "d#9", "old": "The reranker is MiniLM.", "new": "The reranker is hs-rerank-1."}]
    j = Judge({"observations": [{"observation": "O1", "rationale": "r", "wrong_merge": "no", "claims": [
        {"claim": "reranker is MiniLM", "evidence": "The reranker was MiniLM", "attribution": "supported", "outdated": "yes", "change": "C1"},
        {"claim": "it is fast", "evidence": "very fast", "attribution": "supported", "outdated": "no", "change": ""}]}]})
    out = label_observations(obs, changes, j)[0]
    assert out["claims"][0]["attribution"] == "supported" and out["claims"][0]["change"] == "d#9"
    assert out["claims"][1]["attribution"] == "unsupported"
    assert "C1: EARLIER: The reranker is MiniLM." in j.prompts[0]


def test_answer_labels_keep_grade_and_map_nuggets_by_id():
    q = {"id": "q1", "question": "Which reranker?", "type": "current-state", "answer": "hs-rerank-1"}
    j = Judge({"rationale": "r", "grade": "correct", "outdated": "no",
               "nuggets": [{"nugget": "N1", "present": "full"}],
               "claims": [{"claim": "hs-rerank-1", "evidence": "switch the reranker to hs-rerank-1", "support": "supported"}]})
    out = label_answer(q, "It is hs-rerank-1.", DOC, NUGGETS, [], j)
    assert out["grade"] == "correct" and out["nuggets"] == {"d#0": "full", "d#1": ""}
    assert out["claims"][0]["evidence_ok"]


def test_compare_reports_agreement_and_lists_disagreements():
    a = [{"id": 1, "s": "x"}, {"id": 2, "s": "y"}, {"id": 3, "s": "x"}, {"id": 4, "missing": True}]
    b = [{"id": 1, "s": "x"}, {"id": 2, "s": "x"}, {"id": 3, "s": "x"}, {"id": 4, "s": "x"}]
    r = compare(a, b, ["s"])["s"]
    assert r["n"] == 3 and abs(r["agreement"] - 2 / 3) < 1e-9
    assert r["disagreements"] == [{"id": 2, "a": "y", "b": "x"}]


def test_items_are_matched_by_their_text_when_the_judge_leaves_out_the_id():
    j = Judge({"facts": [fact("The cap was raised to 300.", "contradicted", "the cap stays at 100",
                              ["The reranker cap is 100."])]})
    out = label_facts(DOC, "d", "m", FACTS, NUGGETS, j)
    assert out[0] == {"id": "f1", "missing": True}
    assert out[1]["support"] == "contradicted" and out[1]["matches"] == [("d#1", "full")]


def test_a_partly_attributed_claim_without_a_quote_stays_partly():
    obs = [{"id": "o1", "text": "x", "facts": ["The reranker was MiniLM."]}]
    j = Judge({"observations": [{"observation": "O1", "rationale": "r", "wrong_merge": "no", "claims": [
        {"claim": "c", "evidence": "", "attribution": "partly", "outdated": "no", "change": ""}]}]})
    assert label_observations(obs, [], j)[0]["claims"][0]["attribution"] == "partly"


def test_the_frozen_rubric_is_unchanged():
    # Editing a prompt or schema is a new rubric version and needs a new pilot (DESIGN.md §7).
    assert rubric_hash() == FROZEN_RUBRIC
