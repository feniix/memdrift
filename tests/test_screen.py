"""Seam: versioned screen-v1 selection, input-hash pinning, and Holm-corrected early-stop evaluation (ADR 0003)."""

import json
import pytest

from memdrift.build import _load_screen, _source, step_screen_estimate, step_screen_select
from memdrift.measures import answer_measures
from memdrift.screen import SCREEN_VERSION, build_screen, evaluate_screen, select_documents, select_questions


def test_select_questions_is_stratified_and_recall_mode_excludes_unanswerables():
    qs = [
        {"id": f"q-{b}-{t}-{i}", "bank": f"bank::{b}", "type": t,
         "supporting_documents": [] if t == "unanswerable" else [f"d{i}"]}
        for b in ("a", "b", "c", "d", "e")
        for t in ("multi-doc", "identifier", "current-state", "unanswerable")
        for i in range(6)
    ]
    picked = select_questions(qs, target=60, seed=1)
    assert len(picked) == 60 and picked == select_questions(qs, target=60, seed=1)
    by_id = {q["id"]: q for q in qs}
    assert len({by_id[i]["bank"] for i in picked}) == 5
    assert len({by_id[i]["type"] for i in picked}) == 4

    recall_picked = select_questions(qs, target=60, seed=1, answerable_only=True)
    assert len(recall_picked) == 60
    assert all(by_id[i]["supporting_documents"] for i in recall_picked)


def test_select_documents_never_splits_a_change_history_and_respects_max_docs_cap():
    docs = [{"bank": f"bank::{b}", "id": f"d{i}"} for b in ("a", "b") for i in range(40)]
    histories = [
        {"bank": "bank::a", "subject": "small", "states": [{"document_id": "d0"}, {"document_id": "d1"}]},
        # Huge 25-doc chain that exceeds max_docs=10 and must be skipped rather than blowing past cap.
        {"bank": "bank::a", "subject": "huge", "states": [{"document_id": f"d{i}"} for i in range(5, 30)]},
        {"bank": "bank::b", "subject": "pair", "states": [{"document_id": "d0"}, {"document_id": "d1"}]},
    ]
    picked = {tuple(x) for x in select_documents(docs, histories, target=8, seed=1, max_docs=10)}
    assert len(picked) <= 10
    assert ("bank::a", "d0") in picked and ("bank::a", "d1") in picked
    assert ("bank::b", "d0") in picked and ("bank::b", "d1") in picked
    assert not any(("bank::a", f"d{i}") in picked for i in range(5, 30))


def test_build_screen_ties_replay_questions_to_selected_documents():
    docs = [{"bank": "bank::a", "id": f"d{i}"} for i in range(6)]
    histories = [{"bank": "bank::a", "subject": "h", "states": [{"document_id": "d0"}, {"document_id": "d1"}]}]
    qs = [
        {"id": "q-in", "bank": "bank::a", "type": "multi-doc", "supporting_documents": ["d0", "d1"]},
        {"id": "q-out", "bank": "bank::a", "type": "multi-doc", "supporting_documents": ["d0", "d5"]},
    ]
    s = build_screen(docs, histories, qs, target_docs=2, max_docs=2, target_questions=10, seed=1)
    assert s["version"] == SCREEN_VERSION
    assert s["counts"]["documents"] == 2
    assert s["replay_questions"] == ["q-in"]  # q-out depends on d5 which is not in selected docs


def test_evaluate_screen_refuses_empty_data_and_enforces_failed_answer_and_recall_gates():
    # Empty data must raise ValueError (never silently proceed_to_full_corpus).
    with pytest.raises(ValueError, match="no paired primary measures"):
        evaluate_screen({}, {})

    base = {("run2", "answer", "strict"): {f"q{i}": 0.9 for i in range(30)}}
    chal = {("run2", "answer", "strict"): {f"q{i}": 0.9 for i in range(30)}}
    rej = evaluate_screen(base, chal, failed_answers=1, allow_failed=False)
    assert rej["decision"] == "reject" and rej["can_recommend"] is False
    assert any("failed_answer_gate" in r for r in rej["reasons"])

    ok = evaluate_screen(base, chal, failed_answers=1, allow_failed=True)
    assert ok["decision"] == "proceed_to_full_corpus" and ok["can_recommend"] is False

    # Deterministic Recall gate: failed recall query rejects even with identical scores.
    rbase = {("run2", "recall", "recall_at_10"): {f"q{i}": 0.90 for i in range(30)}}
    rchal = {("run2", "recall", "recall_at_10"): {f"q{i}": 0.90 for i in range(30)}}
    rrej = evaluate_screen(rbase, rchal, failed_recall=1, allow_failed=False)
    assert rrej["decision"] == "reject" and any("recall_gate" in r for r in rrej["reasons"])

    # Recall primary clearly worse than 5-pt margin (-0.10 across 30 queries) -> rejected via Holm!
    rbad = {("run2", "recall", "recall_at_10"): {f"q{i}": 0.80 for i in range(30)}}
    rhol = evaluate_screen(rbase, rbad)
    assert rhol["decision"] == "reject" and rhol["measures"]["recall.recall_at_10"]["rejected"] is True


def test_null_effect_challenger_with_noisy_recall_diffs_is_not_rejected():
    # Null-effect challenger (exact 0 overall mean diff, wide cluster spread across 5 banks):
    # non_inferior lower bound is < -0.05 (within_margin is False), yet Holm one-sided test must NOT reject!
    n = 60
    bank_offsets = [-0.20, -0.10, 0.0, 0.10, 0.20]
    base = {("run2", "recall", "recall_at_10"): {f"q{i}": 0.70 for i in range(n)}}
    chal = {("run2", "recall", "recall_at_10"): {f"q{i}": 0.70 + bank_offsets[i % 5] for i in range(n)}}
    clusters = {f"q{i}": f"bank-{i % 5}" for i in range(n)}
    res = evaluate_screen(base, chal, clusters=clusters)
    assert res["decision"] == "proceed_to_full_corpus"
    assert res["measures"]["recall.recall_at_10"]["rejected"] is False
    assert res["measures"]["recall.recall_at_10"]["within_margin"] is False  # informational only!


def test_constant_diffs_at_n2_do_not_reject_via_exact_sign_flip():
    # At n=2, even a large negative diff has exact one-sided p = 1/4 = 0.25 >= 0.05 -> must NOT reject!
    base = {("run2", "answer", "strict"): {"q1": 0.9, "q2": 0.9}}
    chal = {("run2", "answer", "strict"): {"q1": 0.5, "q2": 0.5}}
    res = evaluate_screen(base, chal)
    assert res["measures"]["answer.strict"]["p_one_sided"] == 0.25
    assert res["decision"] == "proceed_to_full_corpus"


def test_evaluate_screen_rejects_only_when_significantly_worse_than_margin_after_holm():
    n = 40
    base = {
        ("run2", "answer", "strict"): {f"q{i}": 0.85 for i in range(n)},
        ("run2", "observations", "outdated_claims"): {f"d{i}": 0.01 for i in range(n)},
    }
    within = {
        ("run2", "answer", "strict"): {f"q{i}": 0.83 for i in range(n)},
        ("run2", "observations", "outdated_claims"): {f"d{i}": 0.02 for i in range(n)},
    }
    res_ok = evaluate_screen(base, within)
    assert res_ok["decision"] == "proceed_to_full_corpus" and res_ok["can_recommend"] is False

    worse_outdated = {
        ("run2", "answer", "strict"): {f"q{i}": 0.85 for i in range(n)},
        ("run2", "observations", "outdated_claims"): {f"d{i}": 0.21 for i in range(n)},
    }
    res_bad = evaluate_screen(base, worse_outdated)
    assert res_bad["decision"] == "reject" and res_bad["can_recommend"] is False
    assert res_bad["measures"]["observations.outdated_claims"]["rejected"] is True
    assert res_bad["measures"]["observations.outdated_claims"]["p_holm"] < 0.05


def test_screen_without_challenger_is_refused_and_input_hash_mismatch_is_caught(tmp_path):
    class FakeCtx:
        root = tmp_path / "corpus-v1"

    FakeCtx.root.mkdir(parents=True)
    with pytest.raises(SystemExit, match="refused"):
        _source(FakeCtx(), None, screen_mode=True)

    # With explicit allow_baseline_screen, writes under baseline-v1/screen-v1 (never baseline-v1/<run>).
    bdir, _, _ = _source(FakeCtx(), None, screen_mode=True, allow_baseline_screen=True)
    assert bdir == tmp_path / "baseline-v1" / SCREEN_VERSION

    # Input-hash pinning catches changed corpus inputs.
    (FakeCtx.root / "documents").mkdir()
    (FakeCtx.root / "changes").mkdir()
    (FakeCtx.root / "questions").mkdir()
    (FakeCtx.root / "manifest.json").write_text(json.dumps([{"bank": "b", "id": "d1", "path": "documents/d1.json"}]))
    (FakeCtx.root / "documents/d1.json").write_text(json.dumps({"bank": "b", "id": "d1", "text": "t"}))
    (FakeCtx.root / "changes/confirmed.json").write_text("[]")
    (FakeCtx.root / "questions/confirmed.json").write_text(json.dumps([{"id": "q1", "bank": "b", "type": "gold", "supporting_documents": ["d1"]}]))
    # _load_screen is strictly read-only: missing screen-v1.json fails loudly rather than writing corpus-v1.
    with pytest.raises(SystemExit, match="screen-select"):
        _load_screen(FakeCtx())

    # Explicit step_screen_select dry-run does not write; --apply creates screen-v1.json; _load_screen validates hashes & seed/targets.
    step_screen_select(FakeCtx(), apply=False)
    assert not (FakeCtx.root / f"{SCREEN_VERSION}.json").exists()
    step_screen_select(FakeCtx(), apply=True)
    s = _load_screen(FakeCtx())
    assert s["input_hashes"]

    # Unpriced baseline and unpriced challenger are BOTH refused by step_screen_estimate (never skipped when usd is None).
    with pytest.raises(SystemExit, match="cannot enforce cap without a price"):
        step_screen_estimate(FakeCtx(), "all", cap=0.0)
    chal_dir = tmp_path / "challengers" / "unpriced-chal"
    chal_dir.mkdir(parents=True)
    (chal_dir / "challenger.conf").write_text("MODE=reflect\nMODEL=minimax/minimax-m4\nPROVIDER=openrouter\n")
    with pytest.raises(SystemExit, match="cannot enforce cap without a price"):
        step_screen_estimate(FakeCtx(), "reflect", challenger="unpriced-chal", cap=0.01)

    # Mutating questions invalidates the pinned screen-v1.json!
    (FakeCtx.root / "questions/confirmed.json").write_text(json.dumps([
        {"id": "q1", "bank": "b", "type": "gold", "supporting_documents": ["d1"]},
        {"id": "q2", "bank": "b", "type": "gold", "supporting_documents": ["d1"]},
    ]))
    with pytest.raises(SystemExit, match="input hashes do not match"):
        _load_screen(FakeCtx())


def test_screen_includes_reflect_outdated_claims_without_changing_compare_family():
    # compare's answer_measures does NOT include outdated_claims (preserving main's Holm family).
    am = answer_measures({"grade": "correct", "outdated": "yes", "nuggets": {}, "claims": []})
    assert "outdated_claims" not in am
    # Screen's evaluate_screen DOES include answer.outdated_claims (lower is better, 0.02 margin).
    n = 40
    base = {("run2", "answer", "outdated_claims"): {f"q{i}": 0.0 for i in range(n)}}
    chal = {("run2", "answer", "outdated_claims"): {f"q{i}": 0.20 for i in range(n)}}
    res = evaluate_screen(base, chal)
    assert res["decision"] == "reject" and res["measures"]["answer.outdated_claims"]["rejected"] is True


def _baseline_screen_replay(tmp_path, monkeypatch, base_env: str):
    """Run `build replay --screen --allow-baseline-screen` with `step_replay` stubbed; return its calls."""
    from memdrift import build

    home = tmp_path / "home"
    home.mkdir()
    (home / "base.env").write_text(base_env)
    monkeypatch.setattr(build, "MEMDRIFT_HOME", home)
    calls = []
    monkeypatch.setattr(build, "step_replay", lambda ctx, run, only, out, *, screen_mode=False: calls.append((run, out, screen_mode)))
    build.main(["replay", "--run", "run1", "--screen", "--allow-baseline-screen", "--root", str(tmp_path / "corpus-v1")])
    return calls


def test_baseline_screen_replay_on_codex_subscription_needs_no_price_or_cap(tmp_path, monkeypatch):
    # Codex is billed by subscription, not per token: like challenge.sh, no price/cap gate applies.
    calls = _baseline_screen_replay(tmp_path, monkeypatch, "HINDSIGHT_API_LLM_PROVIDER=openai-codex\nHINDSIGHT_API_LLM_MODEL=gpt-6.1-sol\n")
    assert calls == [("run1", tmp_path / "baseline-v1" / SCREEN_VERSION, True)]


@pytest.mark.parametrize("base_env", [
    "",  # no base.env provider: treated as metered
    "HINDSIGHT_API_LLM_PROVIDER=openrouter\n",
    # One metered role among subscription roles still costs money per token.
    "HINDSIGHT_API_LLM_PROVIDER=openai-codex\nHINDSIGHT_API_RETAIN_LLM_PROVIDER=openrouter\n",
])
def test_baseline_screen_replay_on_metered_providers_keeps_the_price_and_cap_gate(tmp_path, monkeypatch, base_env):
    from memdrift import build

    def gated(ctx, mode, *, challenger="", cap=None):
        raise SystemExit("gated")

    monkeypatch.setattr(build, "step_screen_estimate", gated)
    with pytest.raises(SystemExit, match="gated"):
        _baseline_screen_replay(tmp_path, monkeypatch, base_env)
