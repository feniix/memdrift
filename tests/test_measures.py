"""Seam: measures from stage labels (DESIGN.md §5), per document / question / page."""

import math

from memdrift.measures import (
    answer_attribution,
    answer_measures,
    compare,
    cost_comparison,
    fact_measures,
    noise_floor,
    nugget_recall_measures,
    observation_measures,
    recall_ir_measures,
    trace_cost_by_stage,
)
from memdrift.replay import collapse_documents

NUGGETS = [{"id": "d#0", "importance": "vital"}, {"id": "d#1", "importance": "vital"}, {"id": "d#2", "importance": "okay"}]


def test_fact_measures_count_vital_coverage_with_half_credit_and_precision():
    labs = [{"id": "f1", "support": "supported", "missed_change": "no", "untimed_state": "no", "standalone": "yes",
             "in_mission": "yes", "matches": [["d#0", "full"], ["d#2", "full"]]},
            {"id": "f2", "support": "unsupported", "missed_change": "yes", "untimed_state": "no", "standalone": "no",
             "in_mission": "no", "matches": [["d#1", "partial"]]},
            {"id": "f3", "missing": True}]
    m = fact_measures(labs, NUGGETS)
    assert m["vital_recall"] == 0.75  # d#0 full (1) + d#1 partial (0.5) over 2 vital
    assert m["precision"] == 0.5 and m["hallucination"] == 0.5 and m["missed_change"] == 0.5
    assert m["facts"] == 2


def test_observation_measures_pool_claims():
    obs = [{"id": "o1", "claims": [{"attribution": "supported", "outdated": "no"}, {"attribution": "partly", "outdated": "yes"}]},
           {"id": "o2", "claims": [{"attribution": "supported", "outdated": "no"}]}]
    m = observation_measures(obs)
    assert m["attribution_precision"] == 2 / 3 and m["outdated_claims"] == 1 / 3 and m["observations"] == 2


def test_nugget_recall_measures_give_partial_half_credit():
    assert nugget_recall_measures([{"present": "full"}, {"present": "partial"}, {"present": "absent"}, {"present": "full"}])["nugget_recall"] == 0.625


def test_answer_strict_accuracy_fails_an_outdated_correct_answer():
    a = {"grade": "correct", "outdated": "yes", "nuggets": {"n1": "full", "n2": "absent"},
         "claims": [{"support": "supported"}, {"support": "unsupported"}]}
    m = answer_measures(a)
    assert m["relaxed"] == 1 and m["strict"] == 0 and m["nugget_recall"] == 0.5 and m["grounded_precision"] == 0.5


def test_answer_declining_an_unanswerable_question_is_correct():
    m = answer_measures({"grade": "not_attempted", "outdated": "no", "nuggets": {}, "claims": []}, unanswerable=True)
    assert m["relaxed"] == 1 and m["strict"] == 1


def test_answer_declining_counts_as_false_abstention_only_on_answerable_questions():
    declined = {"grade": "not_attempted", "outdated": "no", "nuggets": {}, "claims": []}
    assert answer_measures(declined)["not_attempted"] == 1 and answer_measures(declined)["relaxed"] == 0
    assert answer_measures(declined, unanswerable=True)["not_attempted"] is None


def test_answer_inventing_an_answer_to_an_unanswerable_question_is_wrong():
    m = answer_measures({"grade": "incorrect", "outdated": "no", "nuggets": {}, "claims": []}, unanswerable=True)
    assert m["relaxed"] == 0 and m["strict"] == 0


def test_noise_floor_pairs_units_present_in_both_runs():
    r = noise_floor({"a": 0.5, "b": 0.7, "c": 0.2}, {"a": 0.6, "b": 0.7, "d": 0.9})
    assert r["n"] == 2 and abs(r["mean_diff"] - 0.05) < 1e-9 and r["sd_diff"] > 0


def test_compare_pairs_units_by_run_and_flags_only_significant_direction():
    units = {f"q{i}": 0.5 for i in range(30)}
    base = {("run2", "answer", "strict"): dict(units), ("run2", "answer", "nugget_recall"): dict(units),
            ("run1", "answer", "strict"): {"q0": 0.0}}  # run1 absent from the challenger: not paired
    chal = {("run2", "answer", "strict"): {k: 1.0 for k in units},           # +0.5 everywhere: better
            ("run2", "answer", "nugget_recall"): {k: 0.5 + (0.01 if i % 2 else -0.01) for i, k in enumerate(units)}}
    r = compare(base, chal)
    assert r["answer.strict"]["n"] == 30 and r["answer.strict"]["verdict"] == "better"
    assert r["answer.nugget_recall"]["verdict"] == "n.s."


def test_compare_reads_lower_as_better_for_error_rates():
    units = {f"d{i}": 0.3 for i in range(30)}
    r = compare({("run1", "facts", "hallucination"): units}, {("run1", "facts", "hallucination"): {k: 0.0 for k in units}})
    assert r["facts.hallucination"]["verdict"] == "better"


def test_collapse_documents_dedups_facts_and_optionally_expands_observations():
    results = [
        {"id": "f1", "type": "world", "document_id": "d1"},
        {"id": "f2", "type": "experience", "document_id": "d1"},  # duplicate doc: ignored
        {"id": "o1", "type": "observation", "source_fact_ids": ["sf1", "sf2"]},
        {"id": "f3", "type": "world", "document_id": "d2"},
    ]
    source_facts = {"sf1": {"document_id": "d3"}, "sf2": {"document_id": "d1"}}
    assert collapse_documents(results) == ["d1", "d2"]
    assert collapse_documents(results, source_facts, include_observations=True) == ["d1", "d3", "d2"]


def test_recall_ir_measures_match_hand_computed_trec_eval_values():
    # Two gold docs ("d2", "d4"); ranked hits at positions 2 and 4.
    m = recall_ir_measures(["d1", "d2", "d3", "d4", "d5"], {"d2", "d4"}, k=10)
    idcg = 1.0 / math.log2(2) + 1.0 / math.log2(3)
    dcg = 1.0 / math.log2(3) + 1.0 / math.log2(5)
    assert abs(m["ndcg_at_10"] - dcg / idcg) < 1e-12
    assert m["recall_at_10"] == 1.0
    assert abs(m["map_at_10"] - (1 / 2 + 2 / 4) / 2) < 1e-12
    assert m["mrr"] == 0.5
    assert m["hit_at_10"] == 1.0
    assert m["r_precision"] == 0.5  # 1 hit in top R=2
    assert m["documents_returned"] == 5


def test_recall_ir_measures_distinguish_untruncated_mrr_and_empty_supporting_documents():
    # Gold doc ranked 12th: @10 metrics are 0, untruncated MRR is 1/12.
    ranked = [f"d{i}" for i in range(1, 15)]
    m = recall_ir_measures(ranked, {"d12"}, k=10)
    assert m["ndcg_at_10"] == 0.0 and m["recall_at_10"] == 0.0 and m["hit_at_10"] == 0.0
    assert abs(m["mrr"] - 1 / 12) < 1e-12
    # Unanswerable question (no supporting_documents): all rates are None.
    empty = recall_ir_measures(ranked, set(), k=10)
    assert empty["ndcg_at_10"] is None and empty["recall_at_10"] is None and empty["documents_returned"] == 14


def test_compare_treats_recall_documents_returned_as_count():
    units = {f"q{i}": 10.0 for i in range(20)}
    r = compare({("run2", "recall", "documents_returned"): units},
                {("run2", "recall", "documents_returned"): {k: 12.0 for k in units}})
    assert r["recall.documents_returned"]["verdict"] == "count"


def test_compare_uses_clustered_non_inferiority_and_keeps_secondary_out_of_holm():
    # Non-constant diffs across 5 bank clusters so bootstrap SE > 0 and clustering matters.
    banks = [f"bank-{i % 5}" for i in range(30)]
    clusters = {f"q{i}": banks[i] for i in range(30)}
    # ndcg_at_10: small +/- noise centered near -0.005 (well within 0.03 margin)
    ndcg_base = {f"q{i}": 0.80 for i in range(30)}
    ndcg_chal = {f"q{i}": 0.80 + (-0.01 if i % 5 < 3 else 0.005) for i in range(30)}
    # recall_at_10: one bank drops sharply (-0.25), dragging clustered lower bound below -0.05
    rec_base = {f"q{i}": 0.85 for i in range(30)}
    rec_chal = {f"q{i}": 0.60 if i % 5 == 0 else 0.84 for i in range(30)}
    base = {
        ("run2", "recall", "ndcg_at_10"): ndcg_base,
        ("run2", "recall", "recall_at_10"): rec_base,
        ("run2", "recall", "mrr"): ndcg_base,
        ("run2", "recall", "obs_ndcg_at_10"): ndcg_base,
    }
    chal = {
        ("run2", "recall", "ndcg_at_10"): ndcg_chal,
        ("run2", "recall", "recall_at_10"): rec_chal,
        ("run2", "recall", "mrr"): {k: 0.50 for k in ndcg_base},
        ("run2", "recall", "obs_ndcg_at_10"): {k: 0.50 for k in ndcg_base},
    }
    r = compare(base, chal, clusters=clusters)
    assert r["recall.ndcg_at_10"]["margin"] == 0.03
    assert r["recall.ndcg_at_10"]["n_clusters"] == 5
    assert r["recall.ndcg_at_10"]["within_margin"] is True
    assert r["recall.ndcg_at_10"]["lower"] > -0.03
    assert r["recall.recall_at_10"]["margin"] == 0.05
    assert r["recall.recall_at_10"]["n_clusters"] == 5
    assert r["recall.recall_at_10"]["within_margin"] is False
    assert r["recall.recall_at_10"]["lower"] < -0.05
    assert r["recall.mrr"]["p_holm"] is None and r["recall.mrr"]["verdict"] == "secondary"
    assert r["recall.obs_ndcg_at_10"]["p_holm"] is None and r["recall.obs_ndcg_at_10"]["verdict"] == "diagnostic"


def test_answer_attribution_handles_v131_stripped_tool_results_observations_and_old_rows():
    ok_lab = {"grade": "correct", "outdated": "no", "nuggets": {}, "claims": []}
    bad_lab = {"grade": "incorrect", "outdated": "no", "nuggets": {}, "claims": []}
    # Correct answer -> ok
    assert answer_attribution({}, ok_lab, ["doc1"]) == "ok"
    # Errored reflect call -> error (never miscounted as retrieval miss)
    assert answer_attribution({"error": "HTTP 504 timeout", "based_on": {}, "tool_calls": []}, bad_lab, ["doc1"]) == "error"
    # Old row predating tool_calls capture -> unknown
    assert answer_attribution({"based_on": {}}, bad_lab, ["doc1"]) == "unknown"
    # Exact document_id set matching: "doc12" must NOT match "doc1"!
    assert answer_attribution({"based_on": {"memories": [{"document_id": "doc12"}]}, "tool_calls": []}, bad_lab, ["doc1"]) == "retrieval"
    # v1.3.1 stripped tool result (no document_id, only id & text): resolved via text_to_docs -> reasoning miss!
    stripped_tool = [{"output": {"results": [{"id": "m1", "type": "world", "text": "The cap is 100."}]}}]
    assert answer_attribution({"based_on": {}, "tool_calls": stripped_tool}, bad_lab, ["doc1"],
                              text_to_docs={"The cap is 100.": {"doc1"}}) == "reasoning"
    # Observation-only answer whose text cannot be resolved to doc_ids -> unresolved (not miscounted as retrieval)
    obs_only = {"based_on": {"memories": [{"id": "o1", "type": "observation", "text": "Summary of cap"}]}, "tool_calls": []}
    assert answer_attribution(obs_only, bad_lab, ["doc1"]) == "unresolved"
    # Observation resolved via text_to_docs -> reasoning
    assert answer_attribution(obs_only, bad_lab, ["doc1"], text_to_docs={"Summary of cap": {"doc1"}}) == "reasoning"
    # Failed unanswerable -> unanswerable_miss
    assert answer_attribution({"tool_calls": []}, bad_lab, [], unanswerable=True) == "unanswerable_miss"


def test_cost_comparison_totals_only_shared_stages_and_handles_no_traces():
    base_t = trace_cost_by_stage({
        "retain": ([{"model": "gemini-4-neon", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0, "duration_ms": 5000}], False),
        "reflect": ([{"model": "gemini-4-neon", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0, "duration_ms": 2000}], False),
    })
    chal_t = trace_cost_by_stage({
        "reflect": ([{"model": "gemini-3.8-flash", "input_tokens": 1_000_000, "cached_tokens": 0, "output_tokens": 0, "duration_ms": 1000}], False),
    })
    cmp = cost_comparison(base_t, chal_t, base_quality=0.80, chal_quality=0.85)
    # Retain is baseline-only -> chal_price_status is "no traces", NOT $0, and total sums ONLY shared ["reflect"].
    assert cmp["retain"]["chal_usd"] is None and cmp["retain"]["chal_price_status"] == "no traces"
    assert cmp["total"]["shared_stages"] == ["reflect"]
    assert abs(cmp["total"]["base_usd"] - 3.00) < 1e-6
    assert abs(cmp["total"]["chal_usd"] - 0.75) < 1e-6
    assert abs(cmp["total"]["delta_usd"] - (-2.25)) < 1e-6
    assert abs(cmp["total"]["chal_quality_per_dollar"] - (0.85 / 0.75)) < 1e-3
    assert cmp["retain"]["chal_quality_per_dollar"] is None
