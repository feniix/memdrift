"""Versioned `screen-v1` tiered challenger screening (ADR 0003, DESIGN 2026-12-10 §3.1).

A Screen is a fixed, stratified subset of a corpus version (~30 documents in complete change-history
chains for `MODE=all`; ~60 stratified questions across all banks for `MODE=reflect`/`recall`).
A Screen can ONLY reject a configuration (stop early before paying for a full-corpus evaluation),
never recommend one on its own.

Rejection requires at least one of:
1. Failed-answer gate: `> 0` failed or empty answers after retry (unless `ALLOW_FAILED=1`).
2. Holm-corrected one-sided paired permutation test (`p_holm < alpha`) across the screened primary
   measures showing the configuration is worse than a primary margin (`mean_diff < -margin`,
   oriented so negative = worse).
"""

from __future__ import annotations

import random
import statistics
from collections import defaultdict

import numpy as np

from . import measures, stats

SCREEN_VERSION = "screen-v1"

# Primary non-inferiority margins across all five stages (DESIGN.md §1 + ADR 0002).
PRIMARY_MARGINS: dict[str, float] = {
    "facts.vital_recall": 0.05,
    "facts.precision": 0.02,
    "observations.outdated_claims": 0.02,
    "nugget_recall.nugget_recall": 0.05,
    "page.outdated_claims": 0.02,
    "answer.strict": 0.05,
    "answer.nugget_recall": 0.05,
    "recall.ndcg_at_10": 0.03,
    "recall.recall_at_10": 0.05,
}


def select_questions(questions: list[dict], target: int = 60, seed: int = 1) -> list[str]:
    """Deterministic stratified selection of `target` questions round-robin across `(bank, type)`."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for q in questions:
        strata[(q.get("bank", ""), q.get("type", ""))].append(q["id"])
    for key in sorted(strata):
        strata[key].sort()
        rng.shuffle(strata[key])
    picked: list[str] = []
    keys = sorted(strata)
    while len(picked) < target:
        added = False
        for key in keys:
            if strata[key] and len(picked) < target:
                picked.append(strata[key].pop(0))
                added = True
        if not added:
            break
    return sorted(picked)


def select_documents(docs: list[dict], histories: list[dict], target: int = 30, seed: int = 1) -> list[list[str]]:
    """Select complete multi-document change-history chains (~`target` docs) without splitting any
    change history. Connected components of documents sharing a history are added whole, round-robin
    across banks; remaining solo documents top up to `target` if needed."""
    rng = random.Random(seed)
    valid = {(d["bank"], d["id"]) for d in docs}
    # Build connected components per bank from confirmed change histories.
    adj: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    in_history: set[tuple[str, str]] = set()
    for h in histories:
        bank = h.get("bank", "")
        hdocs = [(bank, s["document_id"]) for s in (h.get("states") or [])
                 if s.get("document_id") and (bank, s["document_id"]) in valid]
        if len(hdocs) >= 2:
            for a in hdocs:
                in_history.add(a)
                for b in hdocs:
                    if a != b:
                        adj[a].add(b)
    seen: set[tuple[str, str]] = set()
    chains_by_bank: dict[str, list[list[tuple[str, str]]]] = defaultdict(list)
    for node in sorted(in_history):
        if node in seen:
            continue
        comp, stack = [], [node]
        while stack:
            cur = stack.pop()
            if cur in seen:
                continue
            seen.add(cur)
            comp.append(cur)
            stack.extend(sorted(adj[cur] - seen))
        chains_by_bank[node[0]].append(sorted(comp))

    for bank in sorted(chains_by_bank):
        rng.shuffle(chains_by_bank[bank])
        # Prefer smaller chains first so we stay close to target while covering multiple histories.
        chains_by_bank[bank].sort(key=len)

    chosen: set[tuple[str, str]] = set()
    banks = sorted(chains_by_bank)
    while len(chosen) < target:
        added = False
        for bank in banks:
            if chains_by_bank[bank] and len(chosen) < target:
                chosen.update(chains_by_bank[bank].pop(0))
                added = True
        if not added:
            break

    # Top up with solo docs round-robin across banks if complete chains did not reach target.
    if len(chosen) < target:
        solos: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for d in sorted(docs, key=lambda x: (x["bank"], x["id"])):
            key = (d["bank"], d["id"])
            if key not in chosen and key not in in_history:
                solos[d["bank"]].append(key)
        for bank in sorted(solos):
            rng.shuffle(solos[bank])
        sbanks = sorted(solos)
        while len(chosen) < target:
            added = False
            for bank in sbanks:
                if solos[bank] and len(chosen) < target:
                    chosen.add(solos[bank].pop(0))
                    added = True
            if not added:
                break

    return [[b, i] for b, i in sorted(chosen)]


def build_screen(docs: list[dict], histories: list[dict], questions: list[dict], *,
                 target_docs: int = 30, target_questions: int = 60, seed: int = 1) -> dict:
    return {
        "version": SCREEN_VERSION,
        "seed": seed,
        "documents": select_documents(docs, histories, target=target_docs, seed=seed),
        "questions": select_questions(questions, target=target_questions, seed=seed),
    }


def _one_sided_worse_p(diffs: list[float], margin: float, n_perm: int = 20_000, seed: int = 0) -> float:
    """One-sided paired sign-flip permutation p-value for H1: mean(diffs) < -margin.

    `diffs` must already be oriented so negative = worse. Shifting by +margin tests mean(d + margin) < 0."""
    shifted = np.asarray([x + margin for x in diffs], dtype=float)
    obs = float(shifted.mean())
    if obs >= 0.0:
        return 1.0
    if float(shifted.std()) == 0.0:
        return 0.0
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_perm, len(shifted)))
    perm_means = (signs * shifted).mean(axis=1)
    return float((np.sum(perm_means <= obs) + 1) / (n_perm + 1))


def evaluate_screen(base: dict, chal: dict, *, failed_answers: int = 0, allow_failed: bool = False,
                    alpha: float = 0.05) -> dict:
    """Evaluate a `screen-v1` challenger run against baseline.

    Returns `decision`: `"reject"` or `"proceed_to_full"` (NEVER `"recommend"`).
    Applies Holm correction across all screened primary measures (ADR 0003)."""
    reasons: list[str] = []
    if failed_answers > 0 and not allow_failed:
        reasons.append(f"failed_answer_gate: {failed_answers} failed/empty answer(s) (set ALLOW_FAILED=1 to override)")

    rows: dict[str, dict] = {}
    for key in sorted(PRIMARY_MARGINS):
        stage, measure = key.split(".", 1)
        b_vals, c_vals = [], []
        for (run, s2, m2), vals in chal.items():
            if (s2, m2) != (stage, measure):
                continue
            bv = base.get((run, stage, measure), {})
            for u, v in vals.items():
                if v is not None and bv.get(u) is not None:
                    b_vals.append(bv[u])
                    c_vals.append(v)
        if len(b_vals) < 2:
            continue
        lower_better = key in measures.LOWER_IS_BETTER
        raw_diffs = [c - b for b, c in zip(b_vals, c_vals)]
        # Orient diffs so negative = worse than baseline.
        oriented = [-x for x in raw_diffs] if lower_better else raw_diffs
        margin = PRIMARY_MARGINS[key]
        p_raw = _one_sided_worse_p(oriented, margin)
        rows[key] = {
            "n": len(b_vals),
            "mean_base": statistics.fmean(b_vals),
            "mean_chal": statistics.fmean(c_vals),
            "mean_diff": statistics.fmean(raw_diffs),
            "margin": margin,
            "lower_is_better": lower_better,
            "p_one_sided": p_raw,
        }

    keys = list(rows)
    if keys:
        for key, ph in zip(keys, stats.holm([rows[k]["p_one_sided"] for k in keys])):
            rows[key]["p_holm"] = ph
            rejected = ph < alpha
            rows[key]["rejected"] = rejected
            if rejected:
                reasons.append(f"{key}: worse than margin {rows[key]['margin']:.2f} (diff={rows[key]['mean_diff']:+.3f}, p_holm={ph:.3f})")

    decision = "reject" if reasons else "proceed_to_full"
    return {
        "version": SCREEN_VERSION,
        "decision": decision,
        "can_recommend": False,
        "note": "A Screen can only reject a configuration, never recommend one on its own.",
        "failed_answers": failed_answers,
        "reasons": reasons,
        "measures": rows,
    }
