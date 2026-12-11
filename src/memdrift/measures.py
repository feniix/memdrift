"""Measures from stage labels (DESIGN.md §5) and label-free Recall IR metrics (ADR 0002), one value
set per document, question or page, plus the noise floor (§9) and paired challenger comparison."""

from __future__ import annotations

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
            "outdated_claims": float(a.get("outdated") == "yes"),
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
                   "observations.wrong_merge", "answer.not_attempted", "answer.outdated_claims",
                   "page.contradicted", "page.outdated_claims"}
COUNTS = {"facts.facts", "observations.observations", "page.claims",
          "recall.documents_returned", "recall.obs_documents_returned"}  # reported, never judged better or worse
# Single source of truth for primary non-inferiority margins across all five stages (DESIGN.md §1 + ADR 0002).
ALL_PRIMARY_MARGINS: dict[str, float] = {
    "facts.vital_recall": 0.05,
    "facts.precision": 0.02,
    "observations.outdated_claims": 0.02,
    "nugget_recall.nugget_recall": 0.05,
    "page.outdated_claims": 0.02,
    "page.parts_covered": 0.05,
    "answer.strict": 0.05,
    "answer.outdated_claims": 0.02,
    "answer.nugget_recall": 0.05,
    "recall.ndcg_at_10": 0.03,
    "recall.recall_at_10": 0.05,
}
# Recall primary margins evaluated in compare.md via clustered non_inferior (ADR 0002).
PRIMARY_MARGINS = {"recall.ndcg_at_10": ALL_PRIMARY_MARGINS["recall.ndcg_at_10"],
                   "recall.recall_at_10": ALL_PRIMARY_MARGINS["recall.recall_at_10"]}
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


def _resolve_recalled_docs(obj, memory_to_docs: dict[str, set[str]], text_to_docs: dict[str, set[str]]) -> tuple[set[str], bool]:
    """Recursively resolve recalled items in `based_on` and `tool_calls` to `document_id`s.

    In Hindsight v1.3.1, reflect strips `document_id` from tool results (`_UNREAD_RESULT_FIELDS`),
    keeping `id` and `text` (and `source_fact_ids` on observations). Returns `(resolved_docs, has_unresolved)`."""
    docs: set[str] = set()
    unresolved = False
    if isinstance(obj, dict):
        did = obj.get("document_id")
        if isinstance(did, str) and did:
            docs.add(did)
        elif "text" in obj and isinstance(obj.get("text"), str) and (
            "id" in obj or "type" in obj or "fact_type" in obj or "name" in obj
        ):
            matched: set[str] = set()
            mid = obj.get("id")
            if isinstance(mid, str) and mid in memory_to_docs:
                matched |= memory_to_docs[mid]
            for sfid in obj.get("source_fact_ids") or []:
                if isinstance(sfid, str) and sfid in memory_to_docs:
                    matched |= memory_to_docs[sfid]
            txt = obj["text"].strip()
            if txt in text_to_docs:
                matched |= text_to_docs[txt]
            if matched:
                docs |= matched
            else:
                unresolved = True
        elif "name" in obj and isinstance(obj.get("content"), str):
            unresolved = True
        for k, v in obj.items():
            if k in ("document_id", "text"):
                continue
            d2, u2 = _resolve_recalled_docs(v, memory_to_docs, text_to_docs)
            docs |= d2
            unresolved = unresolved or u2
    elif isinstance(obj, list):
        for item in obj:
            d2, u2 = _resolve_recalled_docs(item, memory_to_docs, text_to_docs)
            docs |= d2
            unresolved = unresolved or u2
    return docs, unresolved


def answer_attribution(answer_row: dict, label_row: dict, supporting_documents: list[str], *,
                       unanswerable: bool = False, memory_to_docs: dict[str, set[str]] | None = None,
                       text_to_docs: dict[str, set[str]] | None = None) -> str:
    """Attribute a reflect answer outcome:
    - `error`: the reflect call itself failed (HTTP/timeout error);
    - `ok`: strict accuracy == 1.0;
    - `unanswerable_miss`: failed to abstain on an unanswerable question;
    - `unknown`: row predates `tool_calls` capture;
    - `reasoning`: all supporting documents reached the model yet the answer failed;
    - `unresolved`: some recalled items (observations/mental models/stripped tool results) could not
      be mapped back to a document_id and not all supporting documents were resolved;
    - `retrieval`: all recalled items resolved and at least one supporting document was absent."""
    if answer_row.get("error"):
        return "error"
    if answer_measures(label_row, unanswerable=unanswerable)["strict"] == 1.0:
        return "ok"
    if unanswerable:
        return "unanswerable_miss"
    if "tool_calls" not in answer_row:
        return "unknown"
    gold = set(supporting_documents or [])
    if not gold:
        return "reasoning"
    m_map = memory_to_docs or {}
    t_map = text_to_docs or {}
    d_based, u_based = _resolve_recalled_docs(answer_row.get("based_on"), m_map, t_map)
    d_tools, u_tools = _resolve_recalled_docs(answer_row.get("tool_calls"), m_map, t_map)
    seen = d_based | d_tools
    if gold <= seen:
        return "reasoning"
    return "unresolved" if (u_based or u_tools) else "retrieval"


def trace_cost_by_stage(traces_by_stage: dict[str, tuple[list[dict], bool]],
                        prices: dict[str, dict[str, float]] | None = None,
                        override: dict[str, float] | None = None, *,
                        override_model: str | None = None) -> dict[str, dict]:
    """Per-stage token/latency/USD summary from `{stage: (summaries, has_error)}`."""
    out: dict[str, dict] = {}
    for stage in sorted(traces_by_stage):
        summaries, has_error = traces_by_stage[stage]
        out[stage] = budget.trace_cost_usd(summaries, prices=prices, override=override,
                                           override_model=override_model, has_error=has_error)
    return out


def cost_comparison(base_costs: dict[str, dict], chal_costs: dict[str, dict],
                    base_quality: float | None = None, chal_quality: float | None = None) -> dict[str, dict]:
    """Compare baseline vs challenger per-stage USD and compute totals over SHARED stages only.

    Quality-per-dollar is computed only on the shared `total` row (and `reflect` when present),
    for both baseline and challenger. Each side keeps its own `price_status` (`no traces` if absent)."""
    stages = sorted(set(base_costs) | set(chal_costs))
    shared = sorted(set(base_costs) & set(chal_costs))
    out: dict[str, dict] = {}
    for stage in stages:
        b = base_costs.get(stage)
        c = chal_costs.get(stage)
        b_usd = None if b is None else b.get("usd")
        c_usd = None if c is None else c.get("usd")
        b_status = "no traces" if b is None else b.get("price_status", "no traces")
        c_status = "no traces" if c is None else c.get("price_status", "no traces")
        delta_usd = None if (b_usd is None or c_usd is None) else round(c_usd - b_usd, 6)
        base_qpd = round(base_quality / b_usd, 4) if (stage == "reflect" and base_quality is not None and b_usd and b_usd > 0) else None
        chal_qpd = round(chal_quality / c_usd, 4) if (stage == "reflect" and chal_quality is not None and c_usd and c_usd > 0) else None
        out[stage] = {
            "base_calls": 0 if b is None else b.get("calls", 0),
            "chal_calls": 0 if c is None else c.get("calls", 0),
            "base_tokens": 0 if b is None else (b.get("input_tokens", 0) + b.get("output_tokens", 0)),
            "chal_tokens": 0 if c is None else (c.get("input_tokens", 0) + c.get("output_tokens", 0)),
            "chal_cached_tokens": 0 if c is None else c.get("cached_tokens", 0),
            "chal_duration_s": 0.0 if c is None else round(c.get("duration_ms", 0) / 1000.0, 1),
            "base_usd": b_usd, "chal_usd": c_usd, "delta_usd": delta_usd,
            "base_price_status": b_status, "chal_price_status": c_status,
            "base_quality_per_dollar": base_qpd, "chal_quality_per_dollar": chal_qpd,
        }
    if shared:
        b_all_priced = all(base_costs[s].get("usd") is not None for s in shared)
        c_all_priced = all(chal_costs[s].get("usd") is not None for s in shared)
        b_tot = round(sum(base_costs[s]["usd"] for s in shared), 6) if b_all_priced else None
        c_tot = round(sum(chal_costs[s]["usd"] for s in shared), 6) if c_all_priced else None
        b_st = "priced" if b_all_priced else next((base_costs[s]["price_status"] for s in shared if base_costs[s].get("usd") is None), "no traces")
        c_st = "priced" if c_all_priced else next((chal_costs[s]["price_status"] for s in shared if chal_costs[s].get("usd") is None), "no traces")
        out["total"] = {
            "shared_stages": shared,
            "base_calls": sum(base_costs[s].get("calls", 0) for s in shared),
            "chal_calls": sum(chal_costs[s].get("calls", 0) for s in shared),
            "base_tokens": sum(base_costs[s].get("input_tokens", 0) + base_costs[s].get("output_tokens", 0) for s in shared),
            "chal_tokens": sum(chal_costs[s].get("input_tokens", 0) + chal_costs[s].get("output_tokens", 0) for s in shared),
            "chal_cached_tokens": sum(chal_costs[s].get("cached_tokens", 0) for s in shared),
            "chal_duration_s": round(sum(chal_costs[s].get("duration_ms", 0) for s in shared) / 1000.0, 1),
            "base_usd": b_tot, "chal_usd": c_tot,
            "delta_usd": None if (b_tot is None or c_tot is None) else round(c_tot - b_tot, 6),
            "base_price_status": b_st, "chal_price_status": c_st,
            "base_quality_per_dollar": round(base_quality / b_tot, 4) if (base_quality is not None and b_tot and b_tot > 0) else None,
            "chal_quality_per_dollar": round(chal_quality / c_tot, 4) if (chal_quality is not None and c_tot and c_tot > 0) else None,
        }
    return out
