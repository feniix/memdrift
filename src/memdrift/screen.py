"""Versioned `screen-v1` tiered challenger screening (ADR 0003, DESIGN 2026-12-10 §3.1).

A Screen is a fixed, stratified subset of a corpus version pinned to its input hashes:
- `questions`: ~60 stratified questions across all `(bank, type)` strata (`MODE=reflect` on full `run2` banks);
- `recall_questions`: ~60 stratified answerable questions with `supporting_documents` (`MODE=recall`);
- `documents`: ~30 documents in complete change-history chains, capped at `max_docs` (`MODE=all`);
- `replay_questions`: questions whose `supporting_documents` are all inside `documents` (`MODE=all`).

A Screen can ONLY reject a configuration (stop early before paying for a full-corpus evaluation),
never recommend one on its own. Knowledge-page primaries are excluded from screen-v1 early stopping.
Rejection requires at least one of:
1. Failed-answer gate: `> 0` failed or empty answers after retry (unless `ALLOW_FAILED=1`).
2. Deterministic Recall gate: `> 0` failed recall queries (unless `ALLOW_FAILED=1`), plus zero-LLM
   isolation and import-completeness checks enforced before querying.
3. Holm-corrected one-sided paired permutation test (`p_holm < alpha`, using `stats.paired_permutation`
   with exact enumeration up to `n = 20`) across all screened primary measures (including Recall
   primaries). Clustered `stats.non_inferior` lower bounds are reported for information only.
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
from collections import defaultdict

from . import measures, stats

SCREEN_VERSION = "screen-v1"
DEFAULT_SEED = 1
DEFAULT_TARGETS = {"docs": 30, "max_docs": 40, "questions": 60}
# Screen primaries: DESIGN §1 + ADR 0002 (includes Screen-only answer.outdated_claims without altering compare's Holm family).
PRIMARY_MARGINS = {**measures.ALL_PRIMARY_MARGINS, "answer.outdated_claims": 0.02}
SCREEN_LOWER_IS_BETTER = measures.LOWER_IS_BETTER | {"answer.outdated_claims"}
RECALL_PRIMARIES = tuple(measures.PRIMARY_MARGINS)


def _round_robin(buckets: dict, target: int) -> list:
    picked = []
    keys = sorted(buckets)
    while len(picked) < target:
        added = False
        for key in keys:
            if buckets[key] and len(picked) < target:
                picked.append(buckets[key].pop(0))
                added = True
        if not added:
            break
    return picked


def _input_hash(obj) -> str:
    raw = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()[:16]


def input_hashes(docs: list[dict], histories: list[dict], questions: list[dict]) -> dict[str, str]:
    """Stable hashes of the corpus inputs so a stale `screen-v1.json` is never silently reused."""
    return {
        "documents": _input_hash(sorted((d["bank"], d["id"]) for d in docs)),
        "histories": _input_hash(sorted((h.get("bank", ""), h.get("subject", ""),
                                         tuple(s.get("document_id", "") for s in (h.get("states") or [])))
                                        for h in histories)),
        "questions": _input_hash(sorted((q["id"], q.get("bank", ""), q.get("type", ""),
                                         tuple(q.get("supporting_documents") or ()))
                                        for q in questions)),
    }


def select_questions(questions: list[dict], target: int = 60, seed: int = 1, *,
                     answerable_only: bool = False, allowed_docs: set[tuple[str, str]] | None = None) -> list[str]:
    """Deterministic stratified selection of up to `target` questions round-robin across `(bank, type)`.

    - `answerable_only=True`: keep only questions with non-empty `supporting_documents` (for `MODE=recall`).
    - `allowed_docs`: keep only questions whose every supporting document is in `allowed_docs` (for `MODE=all`)."""
    rng = random.Random(seed)
    strata: dict[tuple[str, str], list[str]] = defaultdict(list)
    for q in questions:
        supp = q.get("supporting_documents") or []
        if answerable_only and not supp:
            continue
        if allowed_docs is not None:
            bank = q.get("bank", "")
            if supp and not all((bank, d) in allowed_docs for d in supp):
                continue
            if not supp and not any(b == bank for b, _ in allowed_docs):
                continue
        strata[(q.get("bank", ""), q.get("type", ""))].append(q["id"])
    for key in sorted(strata):
        strata[key].sort()
        rng.shuffle(strata[key])
    return sorted(_round_robin(strata, target))


def select_documents(docs: list[dict], histories: list[dict], target: int = 30, seed: int = 1, *,
                     max_docs: int | None = None) -> list[list[str]]:
    """Select complete multi-document change-history chains (~`target` docs, capped at `max_docs`)
    without splitting any change history. Chains that would push the selection past `max_docs` are
    skipped; remaining solo documents top up to `target` if needed."""
    cap = max_docs if max_docs is not None else max(target, target + 10)
    rng = random.Random(seed)
    valid = {(d["bank"], d["id"]) for d in docs}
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
        # Shuffle without sorting shortest-first so longer multi-doc change histories are also represented.
        rng.shuffle(chains_by_bank[bank])

    chosen: set[tuple[str, str]] = set()
    banks = sorted(chains_by_bank)
    while len(chosen) < target:
        added = False
        for bank in banks:
            if len(chosen) >= target:
                break
            fitting = [i for i, ch in enumerate(chains_by_bank[bank]) if len(chosen) + len(ch) <= cap]
            if fitting:
                chosen.update(chains_by_bank[bank].pop(fitting[0]))
                added = True
        if not added:
            break

    if len(chosen) < target:
        solos: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for d in sorted(docs, key=lambda x: (x["bank"], x["id"])):
            key = (d["bank"], d["id"])
            if key not in chosen and key not in in_history:
                solos[d["bank"]].append(key)
        for bank in sorted(solos):
            rng.shuffle(solos[bank])
        for item in _round_robin(solos, min(target, cap) - len(chosen)):
            chosen.add(item)

    if len(chosen) > cap:
        print(f"warning: screen-v1 selected {len(chosen)} docs (cap {cap})", file=sys.stderr)
    return [[b, i] for b, i in sorted(chosen)]


def build_screen(docs: list[dict], histories: list[dict], questions: list[dict], *,
                 target_docs: int = 30, max_docs: int | None = None,
                 target_questions: int = 60, seed: int = 1) -> dict:
    cap = max_docs if max_docs is not None else max(target_docs, target_docs + 10)
    selected_docs = select_documents(docs, histories, target=target_docs, seed=seed, max_docs=cap)
    doc_set = {tuple(x) for x in selected_docs}
    reflect_qs = select_questions(questions, target=target_questions, seed=seed)
    recall_qs = select_questions(questions, target=target_questions, seed=seed, answerable_only=True)
    replay_qs = select_questions(questions, target=target_questions, seed=seed, allowed_docs=doc_set)
    return {
        "version": SCREEN_VERSION,
        "seed": seed,
        "targets": {"docs": target_docs, "max_docs": cap, "questions": target_questions},
        "counts": {
            "documents": len(selected_docs),
            "questions": len(reflect_qs),
            "recall_questions": len(recall_qs),
            "replay_questions": len(replay_qs),
        },
        "input_hashes": input_hashes(docs, histories, questions),
        "documents": selected_docs,
        "questions": reflect_qs,
        "recall_questions": recall_qs,
        "replay_questions": replay_qs,
    }


def evaluate_screen(base: dict, chal: dict, *, failed_answers: int = 0, failed_recall: int = 0,
                    allow_failed: bool = False, alpha: float = 0.05,
                    clusters: dict[str, str] | None = None) -> dict:
    """Evaluate a `screen-v1` challenger run against baseline.

    Returns `decision`: `"reject"` or `"proceed_to_full_corpus"` (NEVER `"recommend"`).
    Raises `ValueError` if no primary measure has at least 2 paired units (never passes on empty data)."""
    reasons: list[str] = []
    if failed_answers > 0 and not allow_failed:
        reasons.append(f"failed_answer_gate: {failed_answers} failed/empty answer(s) (set ALLOW_FAILED=1 to override)")
    if failed_recall > 0 and not allow_failed:
        reasons.append(f"recall_gate: {failed_recall} failed recall query(ies) (set ALLOW_FAILED=1 to override)")

    rows: dict[str, dict] = {}
    dropped_measures: dict[str, int] = {}
    for key in sorted(PRIMARY_MARGINS):
        stage, measure = key.split(".", 1)
        b_vals, c_vals, unit_clusters = [], [], []
        seen_in_chal = False
        for (run, s2, m2), vals in chal.items():
            if (s2, m2) != (stage, measure):
                continue
            seen_in_chal = True
            bv = base.get((run, stage, measure), {})
            for u, v in vals.items():
                if v is not None and bv.get(u) is not None:
                    b_vals.append(bv[u])
                    c_vals.append(v)
                    if clusters and u in clusters:
                        unit_clusters.append(clusters[u])
        if len(b_vals) < 2:
            if seen_in_chal:
                dropped_measures[key] = len(b_vals)
            continue
        lower_better = key in SCREEN_LOWER_IS_BETTER
        raw_diffs = [c - b for b, c in zip(b_vals, c_vals)]
        oriented = [-x for x in raw_diffs] if lower_better else raw_diffs
        margin = PRIMARY_MARGINS[key]
        p_raw = stats.paired_permutation(oriented, n_perm=20_000, seed=0, alternative="less", margin=margin)
        row = {
            "n": len(b_vals),
            "n_clusters": len(set(unit_clusters)) if len(unit_clusters) == len(b_vals) else len(b_vals),
            "mean_base": statistics.fmean(b_vals),
            "mean_chal": statistics.fmean(c_vals),
            "mean_diff": statistics.fmean(raw_diffs),
            "margin": margin,
            "lower_is_better": lower_better,
            "p_one_sided": p_raw,
        }
        # Report clustered non-inferiority lower bound for information only; rejection is via Holm below.
        if key in RECALL_PRIMARIES:
            cl = unit_clusters if len(unit_clusters) == len(oriented) else None
            ni = stats.non_inferior(oriented, margin, clusters=cl, conf=1 - alpha)
            row["lower"] = ni.lower
            row["within_margin"] = ni.passed
        rows[key] = row

    if not rows and not reasons:
        raise ValueError("screen-check found no paired primary measures with n >= 2; refusing to proceed on empty data")

    keys = list(rows)
    if keys:
        for key, ph in zip(keys, stats.holm([rows[k]["p_one_sided"] for k in keys])):
            rows[key]["p_holm"] = ph
            rejected = ph < alpha
            rows[key]["rejected"] = rejected
            if rejected:
                reasons.append(
                    f"{key}: worse than margin {rows[key]['margin']:.2f} (diff={rows[key]['mean_diff']:+.3f}, p_holm={ph:.3f})"
                )

    decision = "reject" if reasons else "proceed_to_full_corpus"
    return {
        "version": SCREEN_VERSION,
        "decision": decision,
        "can_recommend": False,
        "note": "A Screen can only reject a configuration, never recommend one on its own. "
                "Knowledge-page primaries are excluded from screen-v1; permutation tests treat paired units as independent.",
        "failed_answers": failed_answers,
        "failed_recall": failed_recall,
        "dropped_measures": dropped_measures,
        "reasons": reasons,
        "measures": rows,
    }
