"""Measures from stage labels (DESIGN.md §5) and label-free Recall IR metrics (ADR 0002), one value
set per document, question or page, plus the noise floor (§9) and paired challenger comparison."""

from __future__ import annotations

import json
import math
import statistics

from . import budget, stats

CREDIT = {"full": 1.0, "partial": 0.5}


def _rate(xs: list, pred) -> float | None:
    return sum(1 for x in xs if pred(x)) / len(xs) if xs else None


def fact_measures(labels: list[dict], nuggets: list[dict]) -> dict:
    """One document's facts. Vital recall: each vital nugget's best match (full 1, partial 0.5)."""
    fs = [f for f in labels if not f.get("missing")]
    best: dict[str, float] = {}
    for f in fs:
        for nid, degree in f.get("matches", []):
            best[nid] = max(best.get(nid, 0.0), CREDIT.get(degree, 0.0))
    vital = [n["id"] for n in nuggets if n["importance"] == "vital"]
    return {"facts": len(fs),
            "vital_recall": sum(best.get(v, 0.0) for v in vital) / len(vital) if vital else None,
            "precision": _rate(fs, lambda f: f["support"] == "supported"),
            "hallucination": _rate(fs, lambda f: f["support"] in ("contradicted", "unsupported")),
            "missed_change": _rate(fs, lambda f: f["missed_change"] == "yes"),
            "untimed_state": _rate(fs, lambda f: f["untimed_state"] == "yes"),
            "standalone": _rate(fs, lambda f: f["standalone"] == "yes"),
            "in_mission": _rate(fs, lambda f: f["in_mission"] == "yes")}


def observation_measures(observations: list[dict]) -> dict:
    """Observations that draw on one document, their claims pooled."""
    obs = [o for o in observations if not o.get("missing")]
    claims = [c for o in obs for c in o.get("claims", [])]
    return {"observations": len(obs),
            "attribution_precision": _rate(claims, lambda c: c["attribution"] == "supported"),
            "outdated_claims": _rate(claims, lambda c: c.get("outdated") == "yes"),
            "wrong_merge": _rate(obs, lambda o: o.get("wrong_merge") == "yes")}


def nugget_recall_measures(labels: list[dict]) -> dict:
    ls = [x for x in labels if not x.get("missing")]
    return {"nugget_recall": sum(CREDIT.get(x["present"], 0.0) for x in ls) / len(ls) if ls else None}


def recall_ir_measures(ranked_docs: list[str], gold_docs: set[str] | list[str], *, k: int = 10,
                       prefix: str = "") -> dict:
    """Deterministic pytrec_eval-aligned IR metrics for one answerable question (ADR 0002).

    Linear gain for nDCG (grade / log2(rank + 1)), MAP@k divided by total relevant (map_cut),
    untruncated MRR, and cutoff-free R-precision. Empty gold_docs returns None for every rate."""
    gold = set(gold_docs)
    if not gold:
        raw = {"ndcg_at_10": None, "recall_at_10": None, "map_at_10": None, "mrr": None,
               "hit_at_10": None, "r_precision": None, "documents_returned": len(ranked_docs)}
        return {f"{prefix}{m}": v for m, v in raw.items()}
    n_rel = len(gold)
    dcg = 0.0
    ap_sum = 0.0
    hits_k = 0
    for rank, did in enumerate(ranked_docs[:k], 1):
        if did in gold:
            hits_k += 1
            dcg += 1.0 / math.log2(rank + 1)
            ap_sum += hits_k / rank
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(n_rel, k) + 1))
    mrr = next((1.0 / rank for rank, did in enumerate(ranked_docs, 1) if did in gold), 0.0)
    r_hits = sum(1 for did in ranked_docs[:n_rel] if did in gold)
    raw = {
        "ndcg_at_10": dcg / idcg if idcg else 0.0,
        "recall_at_10": hits_k / n_rel,
        "map_at_10": ap_sum / n_rel,
        "mrr": mrr,
        "hit_at_10": 1.0 if hits_k else 0.0,
        "r_precision": r_hits / n_rel,
        "documents_returned": len(ranked_docs),
    }
    return {f"{prefix}{m}": v for m, v in raw.items()}


def answer_measures(a: dict, unanswerable: bool = False) -> dict:
    """For an unanswerable question, declining is the right answer (the rubric's rule), and
    not_attempted, the false-abstention rate, is undefined."""
    ns = [v for v in (a.get("nuggets") or {}).values() if v]
    cl = a.get("claims", [])
    declined = a.get("grade") == "not_attempted"
    correct = a.get("grade") == "correct" or (unanswerable and declined)
    return {"relaxed": float(correct), "strict": float(correct and a.get("outdated") != "yes"),
            "not_attempted": None if unanswerable else float(declined),
            "nugget_recall": sum(CREDIT.get(v, 0.0) for v in ns) / len(ns) if ns else None,
            "grounded_precision": _rate(cl, lambda c: c["support"] == "supported")}


def page_measures(p: dict) -> dict:
    cl = p.get("claims", [])
    parts = p.get("parts", [])
    return {"claim_precision": _rate(cl, lambda c: c["support"] == "supported"),
            "contradicted": _rate(cl, lambda c: c["support"] == "contradicted"),
            "outdated_claims": _rate(cl, lambda c: c.get("outdated") == "yes"),
            "parts_covered": sum(CREDIT.get({"covered": "full"}.get(x.get("coverage"), x.get("coverage")), 0.0) for x in parts) / len(parts) if parts else None,
            "claims": len(cl)}


def noise_floor(run1: dict, run2: dict) -> dict:
    """Paired differences (run2 - run1) over units with a value in both runs: the noise floor of one
    measure, and the smallest effect a same-size comparison could detect (80% power, alpha 0.05)."""
    keys = sorted(k for k in run1 if k in run2 and run1[k] is not None and run2[k] is not None)
    d = [run2[k] - run1[k] for k in keys]
    if len(d) < 2:
        return {"n": len(d)}
    sd = statistics.stdev(d)
    return {"n": len(d), "mean_run1": statistics.fmean(run1[k] for k in keys), "mean_run2": statistics.fmean(run2[k] for k in keys),
            "mean_diff": statistics.fmean(d), "sd_diff": sd, "p": stats.paired_permutation(d, n_perm=20_000) if sd > 0 else 1.0,
            "detectable_effect": stats.detectable_effect(sd, len(d)) if sd > 0 else 0.0}


LOWER_IS_BETTER = {"facts.hallucination", "facts.missed_change", "facts.untimed_state", "observations.outdated_claims",
                   "observations.wrong_merge", "answer.not_attempted", "page.contradicted", "page.outdated_claims"}
COUNTS = {"facts.facts", "observations.observations", "page.claims",
          "recall.documents_returned", "recall.obs_documents_returned"}  # reported, never judged better or worse
# Non-inferiority margins for Recall stage primary measures (ADR 0002 / DESIGN 2026-12-10 §1).
PRIMARY_MARGINS = {"recall.ndcg_at_10": 0.03, "recall.recall_at_10": 0.05}
# Secondary and diagnostic IR measures are reported alongside primaries without entering the Holm family.
SECONDARY = {
    "recall.map_at_10", "recall.mrr", "recall.hit_at_10", "recall.r_precision",
    "recall.obs_ndcg_at_10", "recall.obs_recall_at_10", "recall.obs_map_at_10",
    "recall.obs_mrr", "recall.obs_hit_at_10", "recall.obs_r_precision",
}


def compare(base: dict, chal: dict, alpha: float = 0.05, clusters: dict[str, str] | None = None) -> dict:
    """Challenger vs baseline from {(run, stage, measure): {unit: value}}. Units pair within the same
    run (a challenger's runN is built on, or replays like, baseline runN) and pool over runs.
    Holm-corrected paired permutation p over primary judged measures (counts, secondary IR metrics
    and observation-inclusive diagnostics stay outside the Holm family); non-inferiority margins
    are evaluated via `stats.non_inferior` (clustered by bank when `clusters` is given)."""
    rows = {}
    for key in sorted({f"{s}.{m}" for (_, s, m) in chal}):
        s, m = key.split(".", 1)
        b, c, unit_clusters = [], [], []
        n_base, n_chal = 0, 0
        for (run, s2, m2), vals in chal.items():
            if (s2, m2) != (s, m):
                continue
            bv = base.get((run, s, m), {})
            n_chal += sum(1 for v in vals.values() if v is not None)
            n_base += sum(1 for v in bv.values() if v is not None)
            for u, v in vals.items():
                if v is not None and bv.get(u) is not None:
                    b.append(bv[u]); c.append(v)
                    if clusters and u in clusters:
                        unit_clusters.append(clusters[u])
        if len(b) < 2:
            continue
        d = [y - x for x, y in zip(b, c)]
        sd = statistics.stdev(d)
        row = {"n": len(d), "n_base": n_base, "n_chal": n_chal,
               "mean_run1": statistics.fmean(b), "mean_run2": statistics.fmean(c),
               "mean_diff": statistics.fmean(d), "sd_diff": sd,
               "p": stats.paired_permutation(d, n_perm=20_000) if sd > 0 else (1.0 if not any(d) else 0.0)}
        if key in PRIMARY_MARGINS:
            margin = PRIMARY_MARGINS[key]
            cl = unit_clusters if len(unit_clusters) == len(d) else None
            ni = stats.non_inferior(d, margin, clusters=cl, conf=1 - alpha)
            row.update(margin=ni.margin, lower=ni.lower, n_clusters=ni.n_clusters, within_margin=ni.passed)
        rows[key] = row
    judged = [k for k in rows if k not in COUNTS and k not in SECONDARY]
    for k, ph in zip(judged, stats.holm([rows[k]["p"] for k in judged])):
        r = rows[k]
        r["p_holm"] = ph
        up = r["mean_diff"] > 0
        r["verdict"] = "n.s." if ph >= alpha else ("better" if up != (k in LOWER_IS_BETTER) else "worse")
    for k in rows:
        if k in COUNTS:
            rows[k].update(p_holm=rows[k]["p"], verdict="count")
        elif k in SECONDARY:
            rows[k].update(p_holm=None, verdict="diagnostic" if k.startswith("recall.obs_") else "secondary")
    return rows


def answer_attribution(answer_row: dict, label_row: dict, supporting_documents: list[str], *,
                       unanswerable: bool = False) -> str:
    """Attribute a failed reflect answer to `retrieval` (not all supporting_documents reached the
    model) vs `reasoning` (all supporting_documents arrived, or unanswerable failed to abstain)."""
    if answer_measures(label_row, unanswerable=unanswerable)["strict"] == 1.0:
        return "ok"
    gold = set(supporting_documents or [])
    if unanswerable or not gold:
        return "reasoning"
    blob = json.dumps({"based_on": answer_row.get("based_on"), "tool_calls": answer_row.get("tool_calls")},
                      ensure_ascii=False, default=str)
    seen = {d for d in gold if d in blob}
    return "reasoning" if len(seen) == len(gold) else "retrieval"


def trace_cost_by_stage(traces_by_stage: dict[str, list[dict]],
                        prices: dict[str, dict[str, float]] | None = None,
                        override: dict[str, float] | None = None) -> dict[str, dict]:
    """Per-stage and total token/latency/USD summary from archived `/llm-requests` summaries."""
    out: dict[str, dict] = {}
    all_summaries: list[dict] = []
    for stage in sorted(traces_by_stage):
        ss = traces_by_stage[stage]
        out[stage] = budget.trace_cost_usd(ss, prices=prices, override=override)
        all_summaries.extend(ss)
    if all_summaries:
        out["total"] = budget.trace_cost_usd(all_summaries, prices=prices, override=override)
    return out


def cost_comparison(base_costs: dict[str, dict], chal_costs: dict[str, dict],
                    primary_quality: float | None = None) -> dict[str, dict]:
    """Compare baseline vs challenger per-stage USD and compute quality-per-dollar when priced."""
    out: dict[str, dict] = {}
    for stage in sorted(set(base_costs) | set(chal_costs)):
        b, c = base_costs.get(stage) or {}, chal_costs.get(stage) or {}
        b_usd, c_usd = b.get("usd"), c.get("usd")
        delta_usd = None if (b_usd is None or c_usd is None) else round(c_usd - b_usd, 6)
        qpd = round(primary_quality / c_usd, 4) if (primary_quality is not None and c_usd and c_usd > 0) else None
        out[stage] = {
            "base_calls": b.get("calls", 0), "chal_calls": c.get("calls", 0),
            "base_tokens": (b.get("input_tokens", 0) + b.get("output_tokens", 0)),
            "chal_tokens": (c.get("input_tokens", 0) + c.get("output_tokens", 0)),
            "chal_cached_tokens": c.get("cached_tokens", 0),
            "chal_duration_s": round((c.get("duration_ms", 0)) / 1000.0, 1),
            "base_usd": b_usd, "chal_usd": c_usd, "delta_usd": delta_usd,
            "quality_per_dollar": qpd,
            "price_status": c.get("price_status") or b.get("price_status") or "price: unset",
        }
    return out
