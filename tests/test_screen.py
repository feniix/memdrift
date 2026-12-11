"""Seam: versioned screen-v1 selection and Holm-corrected early-stop evaluation (ADR 0003)."""

from memdrift.screen import SCREEN_VERSION, build_screen, evaluate_screen, select_documents, select_questions


def test_select_questions_is_stratified_across_banks_and_types_and_deterministic():
    qs = [
        {"id": f"q-{b}-{t}-{i}", "bank": f"bank::{b}", "type": t}
        for b in ("a", "b", "c", "d", "e")
        for t in ("multi-doc", "identifier", "current-state", "unanswerable")
        for i in range(6)
    ]
    picked = select_questions(qs, target=60, seed=1)
    assert len(picked) == 60
    assert picked == select_questions(qs, target=60, seed=1)  # deterministic
    by_id = {q["id"]: q for q in qs}
    assert len({by_id[i]["bank"] for i in picked}) == 5
    assert len({by_id[i]["type"] for i in picked}) == 4


def test_select_documents_never_splits_a_change_history():
    docs = [{"bank": f"bank::{b}", "id": f"d{i}"} for b in ("a", "b") for i in range(15)]
    histories = [
        {"bank": "bank::a", "subject": "h1", "states": [{"document_id": "d0"}, {"document_id": "d1"}, {"document_id": "d2"}]},
        {"bank": "bank::a", "subject": "h2", "states": [{"document_id": "d2"}, {"document_id": "d3"}]},  # chained to h1!
        {"bank": "bank::b", "subject": "h3", "states": [{"document_id": "d4"}, {"document_id": "d5"}]},
    ]
    picked = {tuple(x) for x in select_documents(docs, histories, target=6, seed=1)}
    assert len(picked) >= 6
    # Connected component (d0, d1, d2, d3) in bank::a must be all-in or all-out.
    comp_a = {("bank::a", f"d{i}") for i in range(4)}
    assert comp_a <= picked or comp_a.isdisjoint(picked)
    comp_b = {("bank::b", "d4"), ("bank::b", "d5")}
    assert comp_b <= picked or comp_b.isdisjoint(picked)


def test_build_screen_carries_version_tag():
    s = build_screen([{"bank": "b", "id": "d1"}], [], [{"id": "q1", "bank": "b", "type": "gold"}], target_docs=5, target_questions=5)
    assert s["version"] == SCREEN_VERSION and s["documents"] == [["b", "d1"]] and s["questions"] == ["q1"]


def test_evaluate_screen_enforces_failed_answer_gate():
    base = {("run2", "answer", "strict"): {f"q{i}": 0.9 for i in range(30)}}
    chal = {("run2", "answer", "strict"): {f"q{i}": 0.9 for i in range(30)}}
    rej = evaluate_screen(base, chal, failed_answers=1, allow_failed=False)
    assert rej["decision"] == "reject" and rej["can_recommend"] is False
    assert any("failed_answer_gate" in r for r in rej["reasons"])

    ok = evaluate_screen(base, chal, failed_answers=1, allow_failed=True)
    assert ok["decision"] == "proceed_to_full" and ok["can_recommend"] is False


def test_evaluate_screen_rejects_only_when_significantly_worse_than_margin_after_holm():
    n = 40
    # Equivalent / slightly within margin (-0.02 vs 0.05 margin) -> must NOT reject.
    base = {
        ("run2", "answer", "strict"): {f"q{i}": 0.85 for i in range(n)},
        ("run2", "observations", "outdated_claims"): {f"d{i}": 0.01 for i in range(n)},
    }
    within = {
        ("run2", "answer", "strict"): {f"q{i}": 0.83 for i in range(n)},
        ("run2", "observations", "outdated_claims"): {f"d{i}": 0.02 for i in range(n)},  # +0.01 <= 0.02 margin
    }
    res_ok = evaluate_screen(base, within)
    assert res_ok["decision"] == "proceed_to_full" and res_ok["can_recommend"] is False
    assert all(not r["rejected"] for r in res_ok["measures"].values())

    # Clearly worse than margin on a LOWER_IS_BETTER primary measure (outdated_claims +0.20 >> 0.02 margin) -> reject!
    worse_outdated = {
        ("run2", "answer", "strict"): {f"q{i}": 0.85 for i in range(n)},
        ("run2", "observations", "outdated_claims"): {f"d{i}": 0.21 for i in range(n)},
    }
    res_bad = evaluate_screen(base, worse_outdated)
    assert res_bad["decision"] == "reject" and res_bad["can_recommend"] is False
    assert res_bad["measures"]["observations.outdated_claims"]["rejected"] is True
    assert res_bad["measures"]["observations.outdated_claims"]["p_holm"] < 0.05
    assert res_bad["measures"]["answer.strict"]["rejected"] is False
