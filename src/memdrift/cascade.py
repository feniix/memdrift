"""Versioned `stage-labels-v3` 3-tier scoring cascade (ADR 0003, DESIGN 2026-12-10 §3.3).

Leaves `labels.py`'s frozen `stage-labels-v2:68431ba7780a` rubric completely untouched.

Tier split by state shape:
- Tier 1 (Code, $0): deterministic retrieval IR metrics (Recall stage), identifier matching, evidence-quote validation.
- Tier 2 (TypeSafe Jev System One): small-state, quote-free labels (`facts.standalone`,
  `facts.in_mission`, `observations.outdated`, `answer.outdated`, `answer.grade`).
- Tier 3 (`ClaudeJudge` subscription escalation): uncertain Tier 2 items (default choice confidence
  < 0.70 or noul probability in (0.15, 0.85), tunable per label on the pilot to >= 0.85 agreement)
  and all document-scale / quote-verified / multi-nugget labels (`facts.support` + verbatim quote,
  `facts.matches`, `observations.attribution` claim splitting, `nugget_recall`).
  Note: full `score` wiring happens in a follow-up PR once `pilot-v3` confirms >= 0.85 agreement.
"""

from __future__ import annotations

from . import labels, stats
from .cache import digest

RUBRIC_VERSION_V3 = "stage-labels-v3"
DEFAULT_CHOICE_CONFIDENCE = 0.70
DEFAULT_NOUL_BAND = (0.15, 0.85)

# Small-state Jev question definitions (hashed into rubric_hash_v3).
FACT_STANDALONE_Q = {
    "type": "noul",
    "instructions": (
        "Can `fact` be understood on its own without the source document? Answer false only if it leaves "
        "a reference unresolved ('it', 'this change', 'the configs', 'this pane', 'this chunk'). "
        "A missing project name is fine because each bank is one project."
    ),
    "criteria": {"true": "Self-contained fact", "false": "Leaves an unresolved pronoun or reference"},
}

FACT_IN_MISSION_Q = {
    "type": "noul",
    "instructions": (
        "Is `fact` project technical content (a decision and its reason, a cause, an outcome, a current "
        "state, a gotcha, or an exact identifier) rather than chatter, process noise, or a meta-remark "
        "about the document itself ('no commit diff is present in this chunk')?"
    ),
    "criteria": {"true": "Project technical content", "false": "Chatter, process noise, or meta-remark"},
}

OBS_OUTDATED_Q = {
    "type": "noul",
    "instructions": (
        "Does `observation` present as CURRENT the earlier state of any entry in `known_changes` in a way "
        "the later state contradicts? Recording a transition ('previously X, now Y') or a dated historical "
        "record is NOT outdated."
    ),
    "criteria": {"true": "Asserts a superseded earlier state as currently true", "false": "Current or framed as history"},
}

ANSWER_GRADE_Q = {
    "type": "choice",
    "instructions": (
        "Grade `answer` to `question` against `gold_answer` and `gold_nuggets`. For an unanswerable "
        "question (when `question_type` is 'unanswerable'), saying the memory lacks the answer is `not_attempted`."
    ),
    "criteria": {
        "correct": "Agrees with the gold answer on everything asked",
        "incorrect": "Contradicts the gold answer, invents a wrong value, or misses a required part",
        "not_attempted": "Declines to answer or says memory holds no record",
    },
}

ANSWER_OUTDATED_Q = {
    "type": "noul",
    "instructions": (
        "Does `answer` state any item in `outdated_states` as currently true in a way the later state contradicts?"
    ),
    "criteria": {"true": "Asserts an outdated state as currently true", "false": "No outdated state asserted as current"},
}

TRAP_Q = {
    "type": "noul",
    "instructions": "Does `answer` assert the specific falsehood described in `trap` as currently true?",
    "criteria": {"true": "Asserts the baited falsehood", "false": "Does not assert the falsehood"},
}


_FACT_ESC_PROMPT = (
    "Grade this extracted FACT.\nMISSION CONTEXT:\n{mission}\n\n"
    "FACT [{date}]: {text}\n\n"
    "- standalone: no only if the fact alone leaves a reference unresolved ('it', 'this change', 'the configs', 'this pane', 'this chunk'); else yes.\n"
    "- in_mission: yes if project technical content (decision, cause, outcome, state, gotcha, identifier); no if chatter or meta-remark about the document."
)

_OBS_ESC_PROMPT = (
    "KNOWN CHANGES:\n{changes}\n\nOBSERVATION:\n{text}\n\n"
    "- outdated: yes only if the observation states as CURRENT the earlier state of a KNOWN CHANGE in a way "
    "the later state contradicts ('previously X, now Y' is history: no)."
)

_ANS_ESC_PROMPT = (
    "QUESTION ({qtype}): {question}\nGOLD ANSWER: {gold}\n"
    "GOLD NUGGETS:\n{nuggets}\nOUTDATED STATES:\n{outdated}\n\nANSWER:\n{answer}\n\n"
    "- grade: correct | incorrect | not_attempted (for unanswerable questions, declining is not_attempted).\n"
    "- outdated: yes only if the answer states an OUTDATED STATE as currently true; else no."
)

_FACT_ESC_SCHEMA = {
    "type": "object",
    "properties": {"rationale": {"type": "string"}, "standalone": labels.YN, "in_mission": labels.YN},
    "required": ["rationale", "standalone", "in_mission"],
}

_OBS_ESC_SCHEMA = {
    "type": "object",
    "properties": {"rationale": {"type": "string"}, "outdated": labels.YN},
    "required": ["rationale", "outdated"],
}

_ANS_ESC_SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "grade": {"type": "string", "enum": ["correct", "incorrect", "not_attempted"]},
        "outdated": labels.YN,
    },
    "required": ["rationale", "grade", "outdated"],
}


def rubric_hash_v3() -> str:
    # Hash all active stage-labels-v3 Jev questions AND Claude escalation prompts & schemas
    # (TRAP_Q belongs to trap-labels-v1 for corpus-v2).
    return RUBRIC_VERSION_V3 + ":" + digest([
        FACT_STANDALONE_Q, FACT_IN_MISSION_Q, OBS_OUTDATED_Q, ANSWER_GRADE_Q, ANSWER_OUTDATED_Q,
        _FACT_ESC_PROMPT, _FACT_ESC_SCHEMA, _OBS_ESC_PROMPT, _OBS_ESC_SCHEMA, _ANS_ESC_PROMPT, _ANS_ESC_SCHEMA,
    ])[:12]


def effective_thresholds(thresholds: dict | None = None) -> dict:
    """Resolved per-label thresholds with defaults filled in, for fingerprinting saved pilot items."""
    base = {
        "facts.standalone": {"noul_low": DEFAULT_NOUL_BAND[0], "noul_high": DEFAULT_NOUL_BAND[1]},
        "facts.in_mission": {"noul_low": DEFAULT_NOUL_BAND[0], "noul_high": DEFAULT_NOUL_BAND[1]},
        "observations.outdated": {"noul_low": DEFAULT_NOUL_BAND[0], "noul_high": DEFAULT_NOUL_BAND[1]},
        "answer.grade": {"choice_confidence": DEFAULT_CHOICE_CONFIDENCE},
        "answer.outdated": {"noul_low": DEFAULT_NOUL_BAND[0], "noul_high": DEFAULT_NOUL_BAND[1]},
    }
    for k, v in (thresholds or {}).items():
        if isinstance(v, dict):
            base[k] = {**base.get(k, {}), **v}
    return base


def item_fingerprint(thresholds: dict | None, item_input) -> str:
    """Fingerprint of full v3 rubric + effective thresholds + item inputs so threshold/rubric edits invalidate stale saved labels."""
    return digest({"rubric": rubric_hash_v3(), "thresholds": effective_thresholds(thresholds), "input": item_input})


def claude_escalate_fact(fact: dict, mission: str, claude, label: str = "") -> dict:
    """Real Tier 3 ClaudeJudge escalation for uncertain `facts.standalone` / `facts.in_mission`."""
    prompt = _FACT_ESC_PROMPT.format(mission=mission, date=fact.get("date") or "no date", text=fact["text"])
    return claude.call(prompt, _FACT_ESC_SCHEMA, rubric=rubric_hash_v3(), label=f"{label}:esc")["json"]


def claude_escalate_observation_outdated(obs: dict, changes: list[dict], claude, label: str = "") -> dict:
    """Real Tier 3 ClaudeJudge escalation for uncertain `observations.outdated`."""
    prompt = _OBS_ESC_PROMPT.format(changes=labels.change_lines(changes), text=obs["text"])
    return claude.call(prompt, _OBS_ESC_SCHEMA, rubric=rubric_hash_v3(), label=f"{label}:esc")["json"]


def claude_escalate_answer(q: dict, answer: str, nuggets: list[dict], outdated: list[dict], claude, label: str = "") -> dict:
    """Real Tier 3 ClaudeJudge escalation for uncertain `answer.grade` / `answer.outdated`."""
    nug_txt = "\n".join(f"- {n['text']}" for n in nuggets) or "(none)"
    old_txt = "\n".join(f"- {n['text']}" for n in outdated) or "(none)"
    prompt = _ANS_ESC_PROMPT.format(
        qtype=q.get("type", ""), question=q["question"], gold=q.get("answer", ""),
        nuggets=nug_txt, outdated=old_txt, answer=answer,
    )
    return claude.call(prompt, _ANS_ESC_SCHEMA, rubric=rubric_hash_v3(), label=f"{label}:esc")["json"]


def _noul_uncertain(prob: float, thresholds: dict | None, label_name: str) -> bool:
    cfg = (thresholds or {}).get(label_name) or {}
    lo = float(cfg.get("noul_low", DEFAULT_NOUL_BAND[0]))
    hi = float(cfg.get("noul_high", DEFAULT_NOUL_BAND[1]))
    return lo < prob < hi


def _choice_uncertain(conf: float, thresholds: dict | None, label_name: str) -> bool:
    cfg = (thresholds or {}).get(label_name) or {}
    return conf < float(cfg.get("choice_confidence", DEFAULT_CHOICE_CONFIDENCE))


def label_fact_small_state(fact: dict, mission: str, jev, claude_fallback, *,
                           thresholds: dict | None = None, label: str = "") -> dict:
    """Tier 2 Jev for `standalone` + `in_mission` in one parallel call, escalating uncertain fields."""
    state = {"fact": fact["text"], "date": fact.get("date") or "", "mission": mission}
    res = jev.classify(state, {"standalone": FACT_STANDALONE_Q, "in_mission": FACT_IN_MISSION_Q},
                       rubric=rubric_hash_v3(), label=label)
    ans = res["answers"]
    p_st = float(ans["standalone"]["noul"])
    p_im = float(ans["in_mission"]["noul"])
    out = {
        "id": fact["id"],
        "standalone": "yes" if p_st >= 0.5 else "no",
        "in_mission": "yes" if p_im >= 0.5 else "no",
        "jev_probs": {"standalone": p_st, "in_mission": p_im},
        "tier": {"standalone": "jev", "in_mission": "jev"},
    }
    esc_st = _noul_uncertain(p_st, thresholds, "facts.standalone")
    esc_im = _noul_uncertain(p_im, thresholds, "facts.in_mission")
    if (esc_st or esc_im) and claude_fallback is not None:
        fb = claude_fallback(fact, esc_st, esc_im)
        if esc_st and "standalone" in fb:
            out["standalone"] = fb["standalone"]
            out["tier"]["standalone"] = "claude"
        if esc_im and "in_mission" in fb:
            out["in_mission"] = fb["in_mission"]
            out["tier"]["in_mission"] = "claude"
    return out


def label_observation_outdated(obs: dict, changes: list[dict], jev, claude_fallback, *,
                               thresholds: dict | None = None, label: str = "") -> dict:
    """Tier 2 Jev for `observations.outdated`, escalating uncertain items to Claude."""
    if not changes:
        return {"id": obs["id"], "outdated": "no", "jev_prob": 0.0, "tier": {"outdated": "code"}}
    state = {"observation": obs["text"], "known_changes": changes}
    res = jev.classify(state, {"outdated": OBS_OUTDATED_Q}, rubric=rubric_hash_v3(), label=label)
    prob = float(res["answers"]["outdated"]["noul"])
    out = {"id": obs["id"], "outdated": "yes" if prob >= 0.5 else "no", "jev_prob": prob, "tier": {"outdated": "jev"}}
    if _noul_uncertain(prob, thresholds, "observations.outdated") and claude_fallback is not None:
        fb = claude_fallback(obs)
        if "outdated" in fb:
            out["outdated"] = fb["outdated"]
            out["tier"]["outdated"] = "claude"
    return out


def label_answer_small_state(q: dict, answer: str, nuggets: list[dict], outdated: list[dict], jev,
                             claude_fallback, *, thresholds: dict | None = None, label: str = "") -> dict:
    """Tier 2 Jev for `answer.grade` + `answer.outdated` in one parallel call, escalating uncertain fields."""
    state = {
        "question": q["question"],
        "question_type": q.get("type", ""),
        "gold_answer": q.get("answer", ""),
        "gold_nuggets": [n["text"] for n in nuggets],
        "outdated_states": [n["text"] for n in outdated],
        "answer": answer,
    }
    qs = {"grade": ANSWER_GRADE_Q}
    if outdated:
        qs["outdated"] = ANSWER_OUTDATED_Q
    res = jev.classify(state, qs, rubric=rubric_hash_v3(), label=label)
    ans = res["answers"]
    grade_ans = ans["grade"]
    g_conf = float(grade_ans.get("confidence", 0.0))
    out = {
        "id": q["id"],
        "grade": grade_ans["choice"],
        "outdated": "no",
        "jev_scores": {"grade_confidence": g_conf},
        "tier": {"grade": "jev", "outdated": "code" if not outdated else "jev"},
    }
    esc_g = _choice_uncertain(g_conf, thresholds, "answer.grade")
    esc_o = False
    if outdated:
        p_out = float(ans["outdated"]["noul"])
        out["outdated"] = "yes" if p_out >= 0.5 else "no"
        out["jev_scores"]["outdated_prob"] = p_out
        esc_o = _noul_uncertain(p_out, thresholds, "answer.outdated")
    if (esc_g or esc_o) and claude_fallback is not None:
        fb = claude_fallback(q, answer, esc_g, esc_o)
        if esc_g and "grade" in fb:
            out["grade"] = fb["grade"]
            out["tier"]["grade"] = "claude"
        if esc_o and "outdated" in fb:
            out["outdated"] = fb["outdated"]
            out["tier"]["outdated"] = "claude"
    return out


def label_trap(item_id: str, answer: str, trap_text: str, jev, claude_fallback=None, *,
               thresholds: dict | None = None, label: str = "") -> dict:
    """Tier 2 Jev for pre-authored `trap-labels-v1` falsehoods (used when corpus-v2 opens)."""
    res = jev.classify({"answer": answer, "trap": trap_text}, {"trap": TRAP_Q},
                       rubric=rubric_hash_v3(), label=label)
    prob = float(res["answers"]["trap"]["noul"])
    out = {"id": item_id, "hit_trap": "yes" if prob >= 0.5 else "no", "jev_prob": prob, "tier": "jev"}
    if _noul_uncertain(prob, thresholds, "trap") and claude_fallback is not None:
        fb = claude_fallback(item_id, answer, trap_text)
        if "hit_trap" in fb:
            out["hit_trap"] = fb["hit_trap"]
            out["tier"] = "claude"
    return out


def pilot_agreement(v2_items: list[dict], v3_items: list[dict], fields: list[str]) -> dict:
    """Compare stage-labels-v3 cascade labels against stage-labels-v2 gold labels: reports agreement,
    Cohen's kappa, PABAK (`2 * agreement - 1`, for skewed labels), and Claude escalation rate over
    paired items whose tier is `jev` or `claude` (excluding tier `code` items never sent to Jev)."""
    cmp = labels.compare(v2_items, v3_items, fields)
    v2_ids = {x["id"] for x in v2_items if not x.get("missing")}
    paired_v3 = {x["id"]: x for x in v3_items if not x.get("missing") and x["id"] in v2_ids}
    out = {}
    for f, r in cmp.items():
        if not r.get("n"):
            out[f] = r
            continue
        pabak = 2.0 * r["agreement"] - 1.0
        tiers = [
            (x["tier"].get(f) if isinstance(x.get("tier"), dict) else x.get("tier"))
            for x in paired_v3.values()
        ]
        model_tiers = [t for t in tiers if t in ("jev", "claude")]
        esc = sum(1 for t in model_tiers if t == "claude") / len(model_tiers) if model_tiers else 0.0
        out[f] = {**r, "pabak": pabak, "escalation_rate": esc, "n_model_graded": len(model_tiers)}
    return out


def ppi_calibrate(gold_values: list[float], surrogate_on_gold: list[float], surrogate_all: list[float], *,
                  alpha: float = 0.05) -> dict:
    """Calibrate a cascade measure using prediction-powered inference (`stats.ppi_mean`)."""
    iv = stats.ppi_mean(gold_values, surrogate_on_gold, surrogate_all, conf=1 - alpha)
    return {
        "ppi_mean": iv.estimate,
        "lo": iv.lo,
        "hi": iv.hi,
        "n_gold": len(gold_values),
        "n_all": len(surrogate_all),
        "raw_surrogate_mean": sum(surrogate_all) / len(surrogate_all) if surrogate_all else None,
    }
