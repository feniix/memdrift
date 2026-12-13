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


def test_pilot_agreement_and_ppi_calibrate():
    v2 = [{"id": f"i{k}", "standalone": "yes"} for k in range(10)]
    v3 = [{"id": f"i{k}", "standalone": "yes" if k < 9 else "no",
           "tier": {"standalone": "claude" if k < 2 else "jev"}} for k in range(10)]
    agr = cascade.pilot_agreement(v2, v3, ["standalone"])["standalone"]
    assert agr["n"] == 10 and abs(agr["agreement"] - 0.90) < 1e-9
    assert abs(agr["pabak"] - 0.80) < 1e-9
    assert abs(agr["escalation_rate"] - 0.20) < 1e-9

    # PPI calibration matches stats.ppi_mean cleanly.
    ppi = cascade.ppi_calibrate([1.0, 1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0, 0.0], [1.0] * 20 + [0.0] * 5)
    assert ppi["n_gold"] == 5 and ppi["n_all"] == 25 and ppi["lo"] <= ppi["ppi_mean"] <= ppi["hi"]
