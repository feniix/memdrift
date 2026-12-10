"""Seam: measures from stage labels (DESIGN.md §5), per document / question / page."""

from memdrift.measures import answer_measures, fact_measures, noise_floor, observation_measures, recall_measures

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


def test_recall_measures_give_partial_half_credit():
    assert recall_measures([{"present": "full"}, {"present": "partial"}, {"present": "absent"}, {"present": "full"}])["nugget_recall"] == 0.625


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
    from memdrift.measures import compare
    units = {f"q{i}": 0.5 for i in range(30)}
    base = {("run2", "answer", "strict"): dict(units), ("run2", "answer", "nugget_recall"): dict(units),
            ("run1", "answer", "strict"): {"q0": 0.0}}  # run1 absent from the challenger: not paired
    chal = {("run2", "answer", "strict"): {k: 1.0 for k in units},           # +0.5 everywhere: better
            ("run2", "answer", "nugget_recall"): {k: 0.5 + (0.01 if i % 2 else -0.01) for i, k in enumerate(units)}}
    r = compare(base, chal)
    assert r["answer.strict"]["n"] == 30 and r["answer.strict"]["verdict"] == "better"
    assert r["answer.nugget_recall"]["verdict"] == "n.s."


def test_compare_reads_lower_as_better_for_error_rates():
    from memdrift.measures import compare
    units = {f"d{i}": 0.3 for i in range(30)}
    r = compare({("run1", "facts", "hallucination"): units}, {("run1", "facts", "hallucination"): {k: 0.0 for k in units}})
    assert r["facts.hallucination"]["verdict"] == "better"
