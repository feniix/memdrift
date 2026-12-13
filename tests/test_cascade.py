"""Seam: stage-labels-v3 3-tier scoring cascade (Code -> Jev -> ClaudeJudge + PPI, ADR 0003)."""

from memdrift import cascade, labels


class FakeJev:
    def __init__(self, answers: dict):
        self.answers = answers
        self.calls = []

    def classify(self, state, questions, rubric, label=""):
        self.calls.append((state, questions, rubric, label))
        return {"answers": {k: self.answers[k] for k in questions}, "usage": {"input_tokens": 100}, "cached": False}


def test_stage_labels_v2_frozen_rubric_hash_is_untouched():
    assert labels.rubric_hash() == labels.FROZEN_RUBRIC
    assert cascade.rubric_hash_v3().startswith("stage-labels-v3:")


def test_fact_small_state_accepts_high_confidence_jev_without_calling_claude():
    jev = FakeJev({"standalone": {"type": "noul", "noul": 0.96}, "in_mission": {"type": "noul", "noul": 0.04}})
    escalated = []
    out = cascade.label_fact_small_state(
        {"id": "f1", "text": "The reranker is hs-rerank-1.", "date": "2026-11-03"},
        "mission", jev, lambda *a: escalated.append(a) or {},
    )
    assert out["standalone"] == "yes" and out["in_mission"] == "no"
    assert out["tier"] == {"standalone": "jev", "in_mission": "jev"}
    assert escalated == [] and len(jev.calls) == 1  # both questions asked in one parallel Jev request


def test_fact_small_state_escalates_only_uncertain_fields_to_claude():
    # standalone prob=0.52 (inside 0.15..0.85 -> escalate), in_mission prob=0.95 (confident -> keep Jev)
    jev = FakeJev({"standalone": {"type": "noul", "noul": 0.52}, "in_mission": {"type": "noul", "noul": 0.95}})
    out = cascade.label_fact_small_state(
        {"id": "f1", "text": "It was updated.", "date": "2026-11-03"},
        "mission", jev, lambda fact, esc_st, esc_im: {"standalone": "no"} if esc_st else {},
    )
    assert out["standalone"] == "no" and out["tier"]["standalone"] == "claude"
    assert out["in_mission"] == "yes" and out["tier"]["in_mission"] == "jev"


def test_answer_small_state_escalates_low_choice_confidence_and_supports_custom_thresholds():
    jev = FakeJev({
        "grade": {"type": "choice", "choice": "correct", "confidence": 0.62, "probabilities": {"correct": 0.7, "incorrect": 0.3}},
        "outdated": {"type": "noul", "noul": 0.05},
    })
    q = {"id": "q1", "question": "What is the cap?", "type": "current-state", "answer": "100"}
    out = cascade.label_answer_small_state(
        q, "The cap is 100.", [{"text": "Cap is 100."}], [{"text": "Cap is 300."}],
        jev, lambda q_, a_, eg, eo: {"grade": "incorrect"} if eg else {},
    )
    assert out["grade"] == "incorrect" and out["tier"]["grade"] == "claude"
    assert out["outdated"] == "no" and out["tier"]["outdated"] == "jev"

    # Lowering threshold to 0.50 accepts Jev's 0.62 confidence without escalation.
    out2 = cascade.label_answer_small_state(
        q, "The cap is 100.", [{"text": "Cap is 100."}], [],
        jev, lambda *a: (_ for _ in ()).throw(AssertionError("should not escalate")),
        thresholds={"answer.grade": {"choice_confidence": 0.50}},
    )
    assert out2["grade"] == "correct" and out2["tier"]["grade"] == "jev" and out2["tier"]["outdated"] == "code"


def test_claude_escalate_helpers_call_claude_and_never_copy_v2():
    calls = []

    class FakeClaude:
        def call(self, prompt, schema, rubric, label=""):
            calls.append((prompt, rubric, label))
            return {"json": {"rationale": "r", "standalone": "no", "in_mission": "yes"}}

    jev = FakeJev({"standalone": {"type": "noul", "noul": 0.50}, "in_mission": {"type": "noul", "noul": 0.96}})
    claude = FakeClaude()
    out = cascade.label_fact_small_state(
        {"id": "f1", "text": "It changed.", "date": "2026-11-03"}, "mission", jev,
        lambda ff, _s, _i: cascade.claude_escalate_fact(ff, "mission", claude, label="run1/f1"),
    )
    assert len(calls) == 1 and calls[0][1] == cascade.rubric_hash_v3()
    assert out["standalone"] == "no" and out["tier"]["standalone"] == "claude"
    assert out["in_mission"] == "yes" and out["tier"]["in_mission"] == "jev"


def test_pilot_agreement_escalation_denominator_excludes_code_and_unpaired_and_ppi_matches_hand_math():
    # 4 paired items: 2 tier=claude, 1 tier=jev, 1 tier=code; plus 1 unpaired v3 item (tier=jev).
    # Model-graded paired items = 3 (2 claude + 1 jev) -> escalation_rate = 2/3, NOT 2/5!
    v2 = [{"id": f"i{k}", "outdated": "no"} for k in range(4)]
    v3 = [
        {"id": "i0", "outdated": "no", "tier": {"outdated": "claude"}},
        {"id": "i1", "outdated": "no", "tier": {"outdated": "claude"}},
        {"id": "i2", "outdated": "no", "tier": {"outdated": "jev"}},
        {"id": "i3", "outdated": "no", "tier": {"outdated": "code"}},
        {"id": "unpaired", "outdated": "yes", "tier": {"outdated": "jev"}},
    ]
    agr = cascade.pilot_agreement(v2, v3, ["outdated"])["outdated"]
    assert agr["n"] == 4 and agr["n_model_graded"] == 3
    assert abs(agr["escalation_rate"] - (2 / 3)) < 1e-12

    # Hand-computed PPI: surrogate_all mean = 0.60, gold mean = 0.80, surrogate_on_gold mean = 0.60
    # -> rectifier = +0.20 -> ppi_mean = 0.60 + 0.20 = 0.80 exactly!
    gold = [1.0, 1.0, 1.0, 1.0, 0.0]           # mean 0.80
    surr_gold = [1.0, 1.0, 1.0, 0.0, 0.0]      # mean 0.60 -> diff mean = +0.20
    surr_all = [1.0] * 12 + [0.0] * 8          # mean 0.60
    ppi = cascade.ppi_calibrate(gold, surr_gold, surr_all)
    assert abs(ppi["ppi_mean"] - 0.80) < 1e-12
    assert abs(ppi["raw_surrogate_mean"] - 0.60) < 1e-12
    assert ppi["lo"] < ppi["ppi_mean"] < ppi["hi"]


def test_pilot_v3_estimate_is_read_only_and_judge_error_marks_item_missing(tmp_path):
    import json, zipfile
    from memdrift.build import _pilot_inputs, step_pilot_v3
    from memdrift.judges import JudgeError

    root = tmp_path / "corpus-v1"
    for d in ("documents", "reference", "questions", "changes"):
        (root / d).mkdir(parents=True)
    (root / "manifest.json").write_text(json.dumps([{"bank": "b::x", "id": "d1", "path": "documents/d1.json"}]))
    (root / "documents/d1.json").write_text(json.dumps({"bank": "b::x", "id": "d1", "date": "2026-11-01", "text": "x" * 10000}))
    (root / "reference/d1.json").write_text(json.dumps({"bank": "b::x", "id": "d1", "nuggets": [{"id": "d1#0", "importance": "vital", "text": "n"}]}))
    (root / "questions/confirmed.json").write_text(json.dumps([{"id": "q1", "bank": "b::x", "kind": "gold", "type": "current-state", "question": "q?", "answer": "a", "answer_nuggets": ["d1#0"], "outdated": [], "supporting_documents": ["d1"]}]))
    (root / "changes/confirmed.json").write_text("[]")
    (root / "live.json").write_text(json.dumps({"b::x": {"config": {}, "pages": []}}))
    for run in ("run1", "run2"):
        rdir = tmp_path / "baseline-v1" / run
        (rdir / "snapshots").mkdir(parents=True)
        (rdir / "pages-x.json").write_text(json.dumps({"pages": []}))
        (rdir / "reflect-x.json").write_text(json.dumps({"answers": [{"id": "q1", "answer": "a"}]}))
        for kind in ("retained", "consolidated"):
            with zipfile.ZipFile(rdir / "snapshots" / f"x-{kind}.zip", "w") as z:
                z.writestr("documents/d1.json", json.dumps({"id": "d1", "facts": [{"text": "f1"}, {"text": "f2"}]}))
                z.writestr("observations.json", "[]")
        v2f = tmp_path / "pilot-v1" / "stage-labels-v2" / "labels" / "claude" / run / "facts"
        v2f.mkdir(parents=True)
        (v2f / "d1-0.json").write_text(json.dumps({"labels": [
            {"id": "d1#0", "standalone": "yes", "in_mission": "yes"},
            {"id": "d1#1", "standalone": "yes", "in_mission": "yes"},
        ]}))
        v2a = tmp_path / "pilot-v1" / "stage-labels-v2" / "labels" / "claude" / run / "answer"
        v2a.mkdir(parents=True)
        (v2a / "q1.json").write_text(json.dumps({"labels": {"id": "q1", "grade": "correct", "outdated": "no"}}))

    class FlakyJev:
        def classify(self, state, questions, rubric, label=""):
            if "d1#0" in label:
                raise JudgeError("HTTP 400 bad request")
            return {"answers": {k: ({"type": "choice", "choice": "correct", "confidence": 0.95} if q["type"] == "choice"
                                    else {"type": "noul", "noul": 0.95}) for k, q in questions.items()}}

    class FakeCtx:
        def __init__(self):
            self.root = root
            self.ledger = type("L", (), {"summary": lambda self: "ok"})()

        def jev(self):
            return FlakyJev()

        def claude(self):
            return type("C", (), {"call": lambda self, *a, **kw: {"json": {"standalone": "yes", "in_mission": "yes", "grade": "correct", "outdated": "no"}}})()

    ctx = FakeCtx()
    # read_only=True must NOT create pilot-v1/sample.json!
    _pilot_inputs(ctx, read_only=True)
    assert not (tmp_path / "pilot-v1" / "sample.json").exists()

    # JudgeError on d1#0 marks it missing and still completes and writes agreement.json!
    step_pilot_v3(ctx)
    agr = json.loads((tmp_path / "pilot-v1" / "stage-labels-v3" / "agreement.json").read_text())
    assert agr["agreement"]["facts"]["standalone"]["n"] == 2  # d1#1 across run1 + run2 succeeded
    # Complete pilot is fully paired -> PPI explicitly deferred to full scoring.
    assert agr["ppi"]["status"] == "deferred"
    missing_file = tmp_path / "pilot-v1" / "stage-labels-v3" / "labels" / "run1" / "facts" / "d1_0.json"
    saved_missing = json.loads(missing_file.read_text())
    assert saved_missing["missing"] is True and saved_missing["rubric"] == cascade.rubric_hash_v3()

    # Running a second pilot with tighter thresholds invalidates saved fingerprints and re-evaluates!
    tpath = tmp_path / "tight-thresholds.json"
    tpath.write_text(json.dumps({"facts.standalone": {"noul_low": 0.01, "noul_high": 0.99}}))
    step_pilot_v3(ctx, thresholds_path=tpath)
    re_row = json.loads((tmp_path / "pilot-v1" / "stage-labels-v3" / "labels" / "run1" / "facts" / "d1_1.json").read_text())
    # 0.95 is now inside (0.01, 0.99), so tier flips from jev -> claude, and explicit rubric hash is stored!
    assert re_row["tier"]["standalone"] == "claude" and re_row["rubric"] == cascade.rubric_hash_v3()


def test_pilot_ppi_handles_fully_paired_and_disjoint_mixed_samples():
    from memdrift.build import _pilot_ppi
    v2 = [{"id": f"i{k}", "standalone": "yes"} for k in range(4)]
    # Fully paired: 0 disjoint unlabelled -> unavailable
    v3_paired = [{"id": f"i{k}", "standalone": "yes"} for k in range(4)]
    assert _pilot_ppi(v2, v3_paired, "standalone", "yes")["status"] == "unavailable"
    # Mixed: 4 paired + 4 disjoint unlabelled -> ok with exact PPI estimate
    v3_mixed = v3_paired + [{"id": f"u{k}", "standalone": "yes" if k < 2 else "no"} for k in range(4)]
    res = _pilot_ppi(v2, v3_mixed, "standalone", "yes")
    assert res["status"] == "ok" and res["n_gold"] == 4 and res["n_all"] == 4
    assert abs(res["ppi_mean"] - 0.50) < 1e-12
