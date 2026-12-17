"""Build corpus v1, step by step (DESIGN.md §3, §4, §12 phase 1).

    uv run python -m memdrift.build STEP [--root DIR] [--cap USD] [--estimate]

Free steps (read production, write files):
  select            choose ~100 documents                        -> selected.json
  mine              find candidate change histories                -> changes/candidates.json
  fetch             fetch texts of selected + confirmed-history docs -> documents/, manifest.json
Paid steps (show the estimate with --estimate; run only with --cap, refused above it):
  propose           structure candidates into change histories     -> changes/proposals.json
  reference         3 writers + merger per document (60k windows), then linking -> reference/, reference-gaps.json
                    --pilot N: only N documents spread over the lengths, no linking
  questions         draft gold questions and reflect/page queries  -> questions/drafts.json
  probes            write synthetic probes                         -> probes/drafts.json
Advice (Claude on the subscription, no Gemini spend):
  review-changes    Claude's second opinion on each proposed history -> changes/proposals.json
  accept-review-changes  confirm on the maintainer's labels where given, else Claude's opinion
                         -> changes/confirmed.json (each history records confirmed_by)
  review-probes     Claude's second opinion on each drafted probe   -> probes/drafts.json
  accept-review-probes   confirm probes on Claude's opinion          -> probes/confirmed.json
Approval passes (blind labelling page, then read back):
  approve-changes | confirm-changes      changes/approve-*.json  -> changes/confirmed.json
  approve-questions | confirm-questions  questions/approve-*.json -> questions/confirmed.json
  approve-probes | confirm-probes        probes/approve-*.json   -> probes/confirmed.json
  audit-nuggets     two audit passes: 150 sampled nuggets beside their passage (one keypress each),
                    and 8 short documents checked for missing nuggets -> audit/
  audit-report      error rates with 95% intervals from the audit labels
Automated checks (Claude on the subscription), with a small human spot check to measure the judge:
  review-questions  Claude keeps or rejects each drafted question  -> questions/confirmed.json
  audit-judge       Claude audits the 150 sampled nuggets (whole documents) and the 8 recall documents -> audit/judge-*.json
  spot-check        30 random items for the maintainer, one key each -> audit/spot-items.json
  spot-report       agreement, kappa, and PPI-corrected rates
Baseline (phase 2), on the hindsight-bench container (replay.sh starts it):
  freeze-live       production's bank configs and pages (read-only) -> live.json
  replay            --run NAME [--banks a,b]: retain in date order, snapshot, consolidate, snapshot,
                    pages, reflect, probes -> ../baseline-v1/NAME/
Rubric pilot (phase 3, paid): 6 documents, 6 questions and 3 pages of both baseline runs, labelled by
Gemini and by Claude, then compared
  pilot             -> ../pilot-v1/sample.json, labels/, agreement.json, disagreements.md
  pilot-v3          paid (Jev + Claude escalation): run stage-labels-v3 cascade on the pilot vs stage-labels-v2 -> ../pilot-v1/stage-labels-v3/
Noise floor (phase 5, Claude on the subscription, no Gemini):
  score             label every unit of baseline run1 and run2 with the frozen rubric -> ../score-v1/<rubric>/labels/claude/
  noise             measures per unit and run, run1-vs-run2 differences -> ../score-v1/<rubric>/noise.{json,md}
Challengers (challenge.sh runs these in order):
  replay --challenger NAME --run runN     full replay under the challenger's configuration
  reflect-only --challenger NAME --base runN   isolated reflect on baseline runN's banks
  recall-only [--challenger NAME] --base runN [--recall-budget mid] [--recall-max-tokens 16000] [--recall-config-hash HASH]
                                          isolated zero-LLM recall on baseline runN's consolidated snapshots
  score --challenger NAME [--screen]      Claude labels the challenger's outputs
  compare --challenger NAME               paired comparison with the baseline -> ../challengers/NAME/score/<rubric>/compare.{json,md}
  screen-select                           build/freeze corpus-v1/screen-v1.json (~30 docs in complete chains, ~60 stratified Qs)
  screen-estimate --mode reflect|all [--challenger NAME] [--cap USD]  estimate screen-v1 cost and enforce cap
  screen-check --challenger NAME          evaluate screen-v1 early-stop gates (exits 3 on reject, 0 on proceed_to_full_corpus)
Maintenance:
  migrate-nugget-recall [--apply]         rename legacy labels/*/run*/recall/ -> nugget_recall/ (dry-run unless --apply)

Everything is written under --root (default $MEMDRIFT_HOME/score/corpus-v1; MEMDRIFT_HOME defaults to ~/.local/state/memdrift),
outside the repository, because it is bank content.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import audit, budget, cascade, changes, corpus, labels, measures, pilot, probes, questions, reference, replay, screen, stats
from .approvals import from_labels, to_label_items
from .budget import Estimate, Ledger, gemini_cost
from .cache import Cache, write_atomic
from .hindsight import HindsightClient
from .judges import ClaudeJudge, GeminiJudge, JevJudge, JudgeError
from .runner import BudgetGateError, gate

MEMDRIFT_HOME = Path(os.environ.get("MEMDRIFT_HOME", Path.home() / ".local/state/memdrift")).expanduser()
DEFAULT_ROOT = MEMDRIFT_HOME / "score/corpus-v1"


def source_banks() -> list[str]:
    """The source banks the corpus is drawn from: MEMDRIFT_BANKS (comma-separated) or
    `banks = [...]` in $MEMDRIFT_HOME/config.toml."""
    env = [b.strip() for b in os.environ.get("MEMDRIFT_BANKS", "").split(",") if b.strip()]
    if env:
        return env
    cfg = MEMDRIFT_HOME / "config.toml"
    if cfg.exists():
        import tomllib
        return list(tomllib.loads(cfg.read_text()).get("banks", []))
    raise SystemExit(f"no source banks: set MEMDRIFT_BANKS or banks = [...] in {cfg}")
TARGET_DOCS = 100
GOLD_DRAFTS = 200
QUERY_DRAFTS = 100
N_PROBES = 30
AUDIT_NUGGETS = 150  # precision sample: about +/-7 points at 95%
AUDIT_RECALL_DOCS = 8

# Token assumptions for estimates (chars/4 per token; output includes thinking).
WRITER_MODEL = "gemini-4-hydrogen"  # 12-07 test: neon-medium quality (40/41 vital nuggets) at under half neon's price
OUT_TOKENS = {"facts": 9000, "observations": 9000, "nugget_recall": 4000, "answer": 5000, "page": 8000,  # guesses, thinking included
              "propose": 2000, "writer_high": 8000, "merge": 9000, "link": 800, "questions": 9000, "probe": 11000}  # probe: measured 12-07, high thinking at temperature 1.0


def load(path: Path):
    return json.loads(path.read_text())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def save(path: Path, obj) -> None:
    write_atomic(path, json.dumps(obj, indent=1, ensure_ascii=False))


def safe(name: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in name)


class Ctx:
    def __init__(self, root: Path, cap: float | None, step: str = "misc", pilot: int = 0):
        self.root = root
        self.pilot = pilot
        self.cap = cap
        self.step = step
        self.client = HindsightClient(os.environ.get("MEMDRIFT_SOURCE_URL", "http://localhost:8888"))
        self._ledger = None

    @property
    def ledger(self) -> Ledger:
        if self._ledger is None:
            self._ledger = Ledger(self.root / f"ledger-{self.step}.jsonl", cap_usd=self.cap or 0.0)  # caps are per step
        return self._ledger

    def gemini(self, level="medium", temperature=0.0, expected=0.05, model="gemini-4-neon"):
        return GeminiJudge(Cache(self.root / "cache"), self.ledger, model=model, level=level, temperature=temperature,
                           expected_usd=expected)

    def claude(self):
        return ClaudeJudge(Cache(self.root / "cache"), self.ledger)

    def jev(self):
        ptable = budget.load_prices(MEMDRIFT_HOME)
        p_in = ptable.get("jev-latest", {}).get("in", budget.JEV_INPUT_USD_PER_M)
        return JevJudge(Cache(self.root / "cache"), self.ledger, price_in=p_in)


def _cost(tokens_in: float, tokens_out: float, model: str = "gemini-4-neon") -> float:
    return gemini_cost(model, {"promptTokenCount": tokens_in, "candidatesTokenCount": tokens_out})


# --------------------------------------------------------------------------------------- free

def step_select(ctx: Ctx, required: list[tuple[str, str]] | None = None) -> list[dict]:
    listings = {b: ctx.client.list_documents(b) for b in source_banks()}
    chosen = corpus.select_documents(listings, TARGET_DOCS, seed=1, required=required)
    save(ctx.root / "selected.json", chosen)
    print(f"selected {len(chosen)} documents -> {ctx.root / 'selected.json'}")
    return chosen


def step_mine(ctx: Ctx) -> None:
    cands = changes.find_candidates(ctx.client, source_banks())
    save(ctx.root / "changes/candidates.json", cands)
    print(f"{len(cands)} candidate change histories -> {ctx.root / 'changes/candidates.json'}")


def _mission(config: dict, strategy: str | None) -> tuple[str, str, str]:
    strategies = config.get("retain_strategies") or {}
    s = strategies.get(strategy or config.get("retain_default_strategy") or "", {}) if isinstance(strategies, dict) else {}
    return (s.get("retain_mission") or config.get("retain_mission") or "",
            s.get("retain_extraction_mode") or config.get("retain_extraction_mode") or "",
            s.get("retain_custom_instructions") or config.get("retain_custom_instructions") or "")


def step_fetch(ctx: Ctx) -> None:
    confirmed = ctx.root / "changes/confirmed.json"
    required = sorted({(h["bank"], s["document_id"]) for h in load(confirmed) for s in h["states"]}) if confirmed.exists() else []
    chosen = step_select(ctx, required=required)
    configs = {}
    manifest = []
    for d in chosen:
        bank = d["bank"]
        if bank not in configs:
            cfg = ctx.client.get(f"{ctx.client._bank(bank)}/config")
            configs[bank] = cfg.get("config", cfg)
        full = ctx.client.get_document(bank, d["id"])
        params = full.get("retain_params") or {}
        mission, mode, custom = _mission(configs[bank], params.get("strategy"))
        rec = {"bank": bank, "id": d["id"], "kind": d["kind"],
               "date": params.get("event_date") or full["created_at"], "text": full["original_text"],
               "context": params.get("context") or "", "strategy": params.get("strategy"),
               "mission": mission, "extraction_mode": mode, "custom_instructions": custom,
               "metadata": params.get("metadata") or full.get("document_metadata") or {},
               "tags": full.get("tags") or [], "observation_scopes": params.get("observation_scopes"),
               "required": (bank, d["id"]) in set(required)}
        path = ctx.root / "documents" / safe(bank) / f"{safe(d['id'])}.json"
        save(path, rec)
        manifest.append({k: rec[k] for k in ("bank", "id", "kind", "date", "required")} | {"path": str(path.relative_to(ctx.root)),
                         "chars": len(rec["text"])})
    save(ctx.root / "manifest.json", manifest)
    print(f"fetched {len(manifest)} documents ({sum(m['required'] for m in manifest)} required by change histories)")


def documents(ctx: Ctx) -> list[dict]:
    return [load(ctx.root / m["path"]) for m in load(ctx.root / "manifest.json")]


# --------------------------------------------------------------------------------------- paid

def estimate(ctx: Ctx, step: str) -> Estimate:
    if step == "propose":
        n = len(load(ctx.root / "changes/candidates.json"))
        return Estimate(n, _cost(n * 3500, n * OUT_TOKENS["propose"]), 0)  # measured 12-06: 3,460 in
    if step == "reference":
        docs = _reference_docs(ctx, load(ctx.root / "manifest.json"))
        tin = sum(m["chars"] / 4 + 800 * math.ceil(m["chars"] / reference.WINDOW_CHARS) for m in docs)
        w = sum(max(1, math.ceil(m["chars"] / reference.WINDOW_CHARS)) for m in docs)  # windows: one write + merge each
        usd = (_cost(2 * tin, 2 * w * OUT_TOKENS["writer_high"], WRITER_MODEL)  # measured 12-07, hydrogen high
               + _cost(w * 5000, w * OUT_TOKENS["merge"], WRITER_MODEL))
        links = 0
        if not ctx.pilot and (ctx.root / "changes/confirmed.json").exists():
            links = sum(len(h["states"]) - 1 for h in load(ctx.root / "changes/confirmed.json"))
        usd += _cost(links * 3000, links * OUT_TOKENS["link"])
        return Estimate(3 * w + links, usd, w)
    if step == "questions":
        # Each drafter prompt carries one bank's whole nugget list; measured from the reference.
        refs = references(ctx)
        per_bank: dict[str, float] = {}
        for r in refs.values():
            per_bank[r["bank"]] = per_bank.get(r["bank"], 0) + sum(len(n["text"]) + 60 for n in r["nuggets"]) / 4
        tin = sum(t + 1500 for t in per_bank.values()) * 2  # gold and queries; Gemini drafts once per bank each
        calls = len(per_bank) * 2
        return Estimate(calls, _cost(tin, calls * OUT_TOKENS["questions"]), calls)
    if step == "probes":
        return Estimate(N_PROBES // 2, _cost(N_PROBES / 2 * 1000, N_PROBES / 2 * OUT_TOKENS["probe"]), N_PROBES - N_PROBES // 2)
    if step == "pilot":
        jobs = pilot_jobs(ctx)
        tin = sum(j["chars"] / 4 + 1200 for j in jobs)
        return Estimate(len(jobs), _cost(tin, sum(OUT_TOKENS[j["stage"]] for j in jobs)), len(jobs))
    if step == "pilot-v3":
        I = _pilot_inputs(ctx, read_only=True)
        n_facts, n_obs = 0, 0
        for run in PILOT_RUNS:
            for bank, did in I["sample"]["documents"]:
                r_snap = I["base"] / run / "snapshots" / f"{pilot.short(bank)}-retained.zip"
                c_snap = I["base"] / run / "snapshots" / f"{pilot.short(bank)}-consolidated.zip"
                if r_snap.exists():
                    n_facts += len(pilot.snapshot(r_snap)["documents"].get(did, []))
                if c_snap.exists():
                    n_obs += len(pilot.observations_for(pilot.snapshot(c_snap), did))
        n_ans = len(I["sample"]["questions"]) * len(PILOT_RUNS)
        n_jev = n_facts + n_obs + n_ans
        ptable = budget.load_prices(MEMDRIFT_HOME)
        p_in = ptable.get("jev-latest", {}).get("in", budget.JEV_INPUT_USD_PER_M)
        usd = budget.jev_cost({"input_tokens": n_jev * 500}, price_in=p_in)
        return Estimate(n_jev, max(0.01, round(usd, 4)), max(1, n_jev // 4), provider="Jev")
    raise SystemExit(f"no estimate for {step}")


def _parallel(fn, items, workers=6):
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def step_propose(ctx: Ctx) -> None:
    cands = load(ctx.root / "changes/candidates.json")
    judge = ctx.gemini(level="medium", expected=0.03)
    props = _parallel(lambda c: changes.propose(c, ctx.client, judge), cands)
    save(ctx.root / "changes/proposals.json", props)
    ok = sum(p["status"] == "proposed" for p in props)
    print(f"{ok} of {len(props)} candidates structured as change histories; {ctx.ledger.summary()}")


def _reference_docs(ctx: Ctx, docs: list[dict]) -> list[dict]:
    """All documents, or for a pilot N documents spread evenly over the range of lengths."""
    if not ctx.pilot:
        return docs
    by_len = sorted(docs, key=lambda d: (d["chars"] if "chars" in d else len(d["text"]), d["id"]))
    n = min(ctx.pilot, len(by_len))
    return [by_len[round(i * (len(by_len) - 1) / max(1, n - 1))] for i in range(n)]


def step_reference(ctx: Ctx) -> None:
    docs = _reference_docs(ctx, documents(ctx))
    writers = [ctx.gemini(level="high", expected=0.10, model=WRITER_MODEL), ctx.claude(),
               ctx.gemini(level="high", temperature=1.0, expected=0.10, model=WRITER_MODEL)]
    merger = ctx.gemini(level="medium", expected=0.08, model=WRITER_MODEL)

    def one(doc):
        path = ctx.root / "reference" / safe(doc["bank"]) / f"{safe(doc['id'])}.json"
        if path.exists():
            return load(path)
        ref = reference.build_reference(doc, doc["mission"], writers, merger)
        save(path, ref)
        print(f"  {doc['bank'].split('::')[1]} {doc['id'][:40]}: {len(ref['nuggets'])} nuggets", flush=True)
        return ref

    refs = _parallel(one, docs, workers=4)
    if ctx.pilot:
        cost = {}
        for r in load_jsonl(ctx.ledger.path):
            if r["kind"] == "gemini":
                doc_id = r["label"].split(":", 1)[1].split(" (part")[0]
                cost[doc_id] = cost.get(doc_id, 0.0) + r["usd"]
        for d in docs:
            print(f"  pilot {len(d['text']):>8,} chars  ${cost.get(d['id'], 0.0):.2f}  {d['id'][:50]}")
        print(f"pilot of {len(docs)} documents done, no linking; {ctx.ledger.summary()}")
        return
    for r in refs:  # links come only from the histories confirmed now, never from an earlier pass
        for n in r["nuggets"]:
            n["superseded_by"] = None
    by_key = {(r["bank"], r["id"]): r for r in refs}
    hist_path = ctx.root / "changes/confirmed.json"
    gaps = reference.link_changes(by_key, load(hist_path), ctx.gemini(level="medium")) if hist_path.exists() else []
    for r in refs:
        save(ctx.root / "reference" / safe(r["bank"]) / f"{safe(r['id'])}.json", r)
    save(ctx.root / "reference-gaps.json", gaps)
    print(f"reference: {sum(len(r['nuggets']) for r in refs)} nuggets over {len(refs)} documents; {len(gaps)} link gaps; {ctx.ledger.summary()}")


def references(ctx: Ctx) -> dict:
    out = {}
    for p in (ctx.root / "reference").rglob("*.json"):
        r = load(p)
        out[(r["bank"], r["id"])] = r
    return out


def step_questions(ctx: Ctx) -> None:
    refs = references(ctx)
    counts = {b: sum(len(r["nuggets"]) for (bb, _), r in refs.items() if bb == b) for b in source_banks()}
    total = sum(counts.values()) or 1

    def share(n):
        return {b: max(4, round(n * c / total)) for b, c in counts.items() if c}

    drafters = [ctx.gemini(level="high", expected=0.25), ctx.claude()]
    gold = questions.draft_questions(refs, drafters, share(GOLD_DRAFTS), questions.GOLD_MIX, kind="gold")
    query = questions.draft_questions(refs, drafters, share(QUERY_DRAFTS), questions.QUERY_MIX, kind="query")
    save(ctx.root / "questions/drafts.json", gold + query)
    print(f"{len(gold)} gold and {len(query)} query drafts survived the checks; {ctx.ledger.summary()}")


def step_probes(ctx: Ctx) -> None:
    hist = load(ctx.root / "changes/confirmed.json")
    plan = probes.plan_probes(hist, N_PROBES, seed=1)
    gem, cla = ctx.gemini(level="high", temperature=1.0, expected=0.08), ctx.claude()
    drafts = _parallel(lambda ip: probes.write_probe(ip[1], gem if ip[0] % 2 == 0 else cla), list(enumerate(plan)), workers=4)
    save(ctx.root / "probes/drafts.json", drafts)
    print(f"{len(drafts)} probes drafted; {ctx.ledger.summary()}")


# ---------------------------------------------------------------------------------- approvals

def _states_text(states):
    return "\n".join(f"{i + 1}. {s['state']}   [{s['document_id']}, {s['date'][:10]}]" for i, s in enumerate(states))


def _show_change(h):
    panes = [{"title": "Observation", "text": h["observation"]},
             {"title": f"Proposed by Gemini: {h['subject']}", "text": _states_text(h["states"])},
             {"title": "Gemini's why", "text": h["why"]}]
    op = h.get("second_opinion")
    states_json = h["states"]
    if op:
        text = f"{op['verdict'].upper()}: {op['reason']}"
        if op["verdict"] == "edit":
            text += "\n\nCorrected states:\n" + _states_text(op["states"])
            states_json = op["states"]  # paste this to accept Claude's correction
        panes.insert(1, {"title": "Recommendation (Claude's second opinion)", "text": text})
    title = "States as JSON (copy into the edit box to correct)" + (" - Claude's corrected version" if states_json is not h["states"] else "")
    return panes + [{"title": title, "text": json.dumps(states_json, indent=1)}]


_REVIEW_ORDER = {"reject": 0, "edit": 1, "confirm": 2}


def step_review_changes(ctx: Ctx) -> None:
    """Claude's second opinion on every proposed history (subscription calls, no Gemini spend)."""
    props = load(ctx.root / "changes/proposals.json")
    cands = {c["observation_id"]: c for c in load(ctx.root / "changes/candidates.json")}
    judge = ctx.claude()
    todo = [p for p in props if p["status"] == "proposed"]

    def one(p):
        try:
            return p["observation_id"], changes.second_opinion(p, cands[p["observation_id"]], ctx.client, judge)
        except JudgeError as e:
            return p["observation_id"], {"verdict": "", "reason": f"(no second opinion: {e})", "states": []}

    ops = dict(_parallel(one, todo, workers=4))
    for p in props:
        if p["observation_id"] in ops:
            p["second_opinion"] = ops[p["observation_id"]]
    save(ctx.root / "changes/proposals.json", props)
    from collections import Counter
    print(f"second opinions: {dict(Counter(o['verdict'] or 'failed' for o in ops.values()))}; {ctx.ledger.summary()}")


_TYPE_HELP = {"multi-doc": "needs several documents", "identifier": "asks for an exact identifier",
              "current-state": "asks for the current state of something that changed",
              "unanswerable": "looks answerable but the project's documents do not say: the right answer is 'not known'",
              "single-doc": "answered by one document"}


def _show_question(q):
    nug = "\n".join(f"[{i}] {t}" for i, t in zip(q["answer_nuggets"], q.get("nugget_texts", []))) or "(none: unanswerable)"
    outdated = "\n".join(f"[{i}] {t}" for i, t in zip(q["outdated"], q.get("outdated_texts", [])))
    panes = [{"title": f"{q['kind']} question / {q['type']} ({_TYPE_HELP.get(q['type'], '')}) / {q['bank'].split('::')[1]}",
              "text": q["question"]},
             {"title": "Answer", "text": q["answer"]},
             {"title": "Supporting nuggets", "text": nug}]
    if outdated:
        panes.append({"title": "Outdated states (a configuration asserting these is wrong)", "text": outdated})
    return panes


def _show_probe(p):
    return [{"title": f"{p['subject']}: {p['previous_state']} -> {p['new_state']}",
             "text": f"{p['explicitness']}, {p['changes']} change(s), {p['distance']}; dated {p['date'][:10]}"},
            {"title": "Probe document (edit to correct)", "text": p["text"]}]


APPROVALS = {
    "changes": ("changes/proposals.json", "changes", _show_change, "states_json",
                "Confirm only real changes of state across documents, with the states in the right order and the right documents. Reject anything else."),
    "questions": ("questions/drafts.json", "questions", _show_question, None,
                  "Keep questions a developer on this project would really ask, whose answer is right and complete (check it against the supporting nuggets).\n"
                  "Press 1 to keep, 2 to reject; it moves on. Reject trivia, leading wording, and wrong or incomplete answers. "
                  "Aim to keep about three in four."),
    "probes": ("probes/drafts.json", "probes", _show_probe, "text",
               "Confirm probes that read like a real session. For implicit probes the change must not be announced. Edit the text where needed."),
}


def _key(kind, r):
    return {"changes": lambda: r["observation_id"], "questions": lambda: r["id"], "probes": lambda: r["id"]}[kind]()


def step_approve(ctx: Ctx, kind: str) -> None:
    src, sub, show, editable, inst = APPROVALS[kind]
    recs = [{**r, "key": _key(kind, r)} for r in load(ctx.root / src) if r.get("status") in ("proposed", "drafted")]
    if kind == "questions":  # show the nuggets' text, not just their ids
        text = {n["id"]: n["text"] for r in references(ctx).values() for n in r["nuggets"]}
        for r in recs:
            r["nugget_texts"] = [text.get(i, "?") for i in r["answer_nuggets"]]
            r["outdated_texts"] = [text.get(i, "?") for i in r["outdated"]]
    ordered = any("second_opinion" in r for r in recs)
    if ordered:  # disagreements first: rejects, then edits, then agreements
        recs.sort(key=lambda r: (_REVIEW_ORDER.get(r.get("second_opinion", {}).get("verdict"), -1), r["bank"], r["key"]))
    spec = to_label_items(f"approve-{kind}", recs, show, editable=editable, instructions=inst, ordered=ordered)
    spec["quick"] = editable is None  # only a verdict to give: one keypress answers and moves on
    save(ctx.root / sub / "approve-items.json", spec)
    print(f"{len(recs)} items. Label them with:\n  uv run python -m memdrift.labelpage {ctx.root / sub / 'approve-items.json'} {ctx.root / sub / 'approve-labels.json'}")


def step_confirm(ctx: Ctx, kind: str) -> None:
    src, sub, _, editable, _ = APPROVALS[kind]
    recs = [{**r, "key": _key(kind, r)} for r in load(ctx.root / src)]
    kept = from_labels(recs, load(ctx.root / sub / "approve-labels.json"), editable=editable)
    save(ctx.root / sub / "confirmed.json", kept)
    print(f"{len(kept)} confirmed -> {ctx.root / sub / 'confirmed.json'}")


def step_accept_review_changes(ctx: Ctx) -> None:
    """Confirm histories: the maintainer's labels where given, Claude's second opinion elsewhere."""
    props = load(ctx.root / "changes/proposals.json")
    lab_path = ctx.root / "changes/approve-labels.json"
    labels = load(lab_path)["labels"] if lab_path.exists() else {}
    recs = [{**p, "key": p["observation_id"]} for p in props if p["observation_id"] in labels]
    human = from_labels(recs, {"labels": labels}, editable="states_json")
    for h in human:
        h["confirmed_by"] = "maintainer"
        h.pop("key", None)
    claude = changes.accept_second_opinions([p for p in props if p["observation_id"] not in labels])
    one_doc = [h for h in human if len({s["document_id"] for s in h["states"]}) < 2]
    human = [h for h in human if h not in one_doc]  # a change inside one document is no history
    for h in one_doc:
        print(f"  dropped (one document after the edit): {h['subject']}")
    claude_edits = [p for p in props if p["observation_id"] not in labels and p.get("status") == "proposed"
                    and (p.get("second_opinion") or {}).get("verdict") == "edit"
                    and len({x["document_id"] for x in p["second_opinion"]["states"]}) < 2]
    for p in claude_edits:
        print(f"  dropped (Claude's edit leaves one document): {p['subject']}")
    save(ctx.root / "changes/confirmed.json", human + claude)
    print(f"{len(human)} confirmed by the maintainer ({len(labels) - len(human)} rejected), "
          f"{len(claude)} on Claude's second opinion -> {ctx.root / 'changes/confirmed.json'}")


def step_review_probes(ctx: Ctx) -> None:
    """Claude's second opinion on every drafted probe (subscription calls, no Gemini spend)."""
    drafts = load(ctx.root / "probes/drafts.json")
    hist = {(h["bank"], h["subject"]): h for h in load(ctx.root / "changes/confirmed.json")}
    judge = ctx.claude()

    def one(p):
        try:
            return p["id"], probes.review_probe(p, hist[(p["source_bank"], p["subject"])], judge)
        except JudgeError as e:
            return p["id"], {"verdict": "", "reason": f"(no second opinion: {e})", "text": "", "new_state": ""}

    ops = dict(_parallel(one, drafts, workers=4))
    for p in drafts:
        p["second_opinion"] = ops[p["id"]]
    save(ctx.root / "probes/drafts.json", drafts)
    from collections import Counter
    print(f"second opinions: {dict(Counter(o['verdict'] or 'failed' for o in ops.values()))}; {ctx.ledger.summary()}")


def step_accept_review_probes(ctx: Ctx) -> None:
    kept = probes.accept_probe_reviews(load(ctx.root / "probes/drafts.json"))
    save(ctx.root / "probes/confirmed.json", kept)
    print(f"{len(kept)} probes confirmed on Claude's second opinion -> {ctx.root / 'probes/confirmed.json'}")


PRECISION_CHOICES = audit.PRECISION_CHOICES


def _audit_inputs(ctx: Ctx):
    refs = sorted(references(ctx).values(), key=lambda r: (r["bank"], r["id"]))
    texts = {(d["bank"], d["id"]): audit.readable(d["text"]) for d in documents(ctx)}
    for r in refs:
        r["chars"] = len(texts.get((r["bank"], r["id"]), ""))
    return refs, texts


def step_audit_judge(ctx: Ctx) -> None:
    """Claude audits the same sample a person would: 150 nuggets against their whole document, and the
    8 short documents for missing nuggets (subscription calls, no Gemini spend)."""
    refs, texts = _audit_inputs(ctx)
    judge = ctx.claude()
    sample = audit.sample_nuggets(refs, n=AUDIT_NUGGETS, seed=1)

    def one_nugget(n):
        doc = audit.document_context(texts.get((n["bank"], n["document_id"]), ""), n["text"])
        try:
            return {"id": n["id"], **audit.judge_nugget(n, doc, judge)}
        except JudgeError as e:
            return {"id": n["id"], "verdict": "", "reason": f"(failed: {e})"}

    def one_doc(r):
        try:
            return {"id": f"{r['bank']}|{r['id']}", "missing": audit.judge_missing(texts[(r["bank"], r["id"])], r["nuggets"], judge)}
        except JudgeError as e:
            return {"id": f"{r['bank']}|{r['id']}", "missing": None, "error": str(e)}

    precision = _parallel(one_nugget, sample, workers=6)
    recall = _parallel(one_doc, audit.recall_documents(refs, n=AUDIT_RECALL_DOCS, seed=1), workers=3)
    save(ctx.root / "audit/judge-precision.json", precision)
    save(ctx.root / "audit/judge-recall.json", recall)
    from collections import Counter
    print(f"nugget audit by Claude: {dict(Counter(x['verdict'] or 'failed' for x in precision))}; "
          f"recall: {sum(len(x['missing'] or []) for x in recall)} missing items over {len(recall)} documents; {ctx.ledger.summary()}")


def step_review_questions(ctx: Ctx) -> None:
    """Claude keeps or rejects each drafted question (subscription calls, no Gemini spend)."""
    drafts = load(ctx.root / "questions/drafts.json")
    text = {n["id"]: n["text"] for r in references(ctx).values() for n in r["nuggets"]}
    judge = ctx.claude()

    def one(q):
        try:
            return q["id"], questions.review_question(q, [text.get(i, "?") for i in q["answer_nuggets"]],
                                                      [text.get(i, "?") for i in q["outdated"]], judge)
        except JudgeError as e:
            return q["id"], {"verdict": "", "reason": f"(failed: {e})"}

    ops = dict(_parallel(one, drafts, workers=6))
    for q in drafts:
        q["second_opinion"] = ops[q["id"]]
    save(ctx.root / "questions/drafts.json", drafts)
    kept = questions.accept_question_reviews(drafts)
    save(ctx.root / "questions/confirmed.json", kept)
    from collections import Counter
    print(f"questions kept by Claude: {Counter(q['kind'] for q in kept)} of {Counter(q['kind'] for q in drafts)}; "
          f"failed {sum(not o['verdict'] for o in ops.values())}; {ctx.ledger.summary()}")


SPOT_N = {"questions": 15, "nuggets": 15}


def step_spot_check(ctx: Ctx) -> None:
    """30 random items, Claude's verdicts hidden: the maintainer's labels measure the judge (PPI)."""
    rng = random.Random(7)
    drafts = [q for q in load(ctx.root / "questions/drafts.json") if (q.get("second_opinion") or {}).get("verdict")]
    text = {n["id"]: n["text"] for r in references(ctx).values() for n in r["nuggets"]}
    items = []
    for q in rng.sample(drafts, min(SPOT_N["questions"], len(drafts))):
        q = {**q, "nugget_texts": [text.get(i, "?") for i in q["answer_nuggets"]],
             "outdated_texts": [text.get(i, "?") for i in q["outdated"]]}
        items.append({"id": f"q|{q['id']}", "show": [{"title": "QUESTION: keep it? (a real question, right and complete answer)",
                                                       "text": ""}] + _show_question(q)})
    refs, texts = _audit_inputs(ctx)
    judged = {x["id"] for x in load(ctx.root / "audit/judge-precision.json") if x["verdict"]}
    sample = [n for n in audit.sample_nuggets(refs, n=AUDIT_NUGGETS, seed=1) if n["id"] in judged]
    for n in rng.sample(sample, min(SPOT_N["nuggets"], len(sample))):
        doc = texts.get((n["bank"], n["document_id"]), "")
        ex = audit.best_excerpt(doc, n["text"])
        items.append({"id": f"n|{n['id']}", "show": [
            {"title": f"NUGGET: is it right? (marked {n['importance']}; right = the document says it, clear, importance right)",
             "text": n["text"]},
            {"title": f"Where it seems to come from: {n['document_id']}", "text": ex["text"], "mark": [ex["start"], ex["end"]]},
            {"title": "Whole document (first 60k)", "text": doc[:60_000], "collapsed": True}]})
    rng.shuffle(items)
    spec = {"set": "spot-check", "quick": True, "ordered": True,
            "instructions": "30 items: questions and nuggets, mixed. Press 1 if it is good, 2 if it is not; it moves on.\n"
                            "Question: good = a developer would ask it and the answer is right and complete.\n"
                            "Nugget: good = the document says it, it is clear on its own, and vital/okay is right.",
            "fields": [{"name": "verdict", "choices": ["good", "bad"]}], "items": items}
    save(ctx.root / "audit/spot-items.json", spec)
    a = ctx.root / "audit"
    print(f"{len(items)} items:\n  uv run python -m memdrift.labelpage {a / 'spot-items.json'} {a / 'spot-labels.json'}")


def step_spot_report(ctx: Ctx) -> None:
    """Judge agreement on the spot check, and judge rates corrected by it (PPI)."""
    a = ctx.root / "audit"
    human = load(a / "spot-labels.json")["labels"]
    qop = {q["id"]: q["second_opinion"]["verdict"] for q in load(ctx.root / "questions/drafts.json") if q.get("second_opinion")}
    nop = {x["id"]: x["verdict"] for x in load(a / "judge-precision.json")}
    rows = {"questions": [], "nuggets": []}
    for key, lab in human.items():
        kind, item = key.split("|", 1)
        good = lab["verdict"] == "good"
        if kind == "q":
            rows["questions"].append((good, qop.get(item) == "keep"))
        else:
            rows["nuggets"].append((good, nop.get(item) == "correct"))
    all_judge = {"questions": [v == "keep" for v in qop.values() if v], "nuggets": [v == "correct" for v in nop.values() if v]}
    for kind, pairs in rows.items():
        if not pairs:
            continue
        h, j = [float(x) for x, _ in pairs], [float(y) for _, y in pairs]
        agree = stats.percent_agreement(h, j)
        kappa = stats.cohen_kappa(h, j)
        ppi = stats.ppi_mean(h, j, [float(x) for x in all_judge[kind]])
        raw = sum(all_judge[kind]) / max(1, len(all_judge[kind]))
        what = "kept" if kind == "questions" else "correct"
        print(f"{kind}: {len(pairs)} spot-checked, agreement {agree:.0%}, kappa {kappa:.2f}; Claude says {raw:.0%} {what}, "
              f"corrected (PPI) {ppi.estimate:.0%} [{ppi.lo:.0%}, {ppi.hi:.0%}]")


def step_audit(ctx: Ctx) -> None:
    """Two short audit passes (see memdrift.audit): nugget precision, then recall on short documents."""
    refs, texts = _audit_inputs(ctx)
    gaps = load(ctx.root / "reference-gaps.json") if (ctx.root / "reference-gaps.json").exists() else []

    def tag(n):
        bits = [n["importance"], f"{n['weight']} of 3 writers"] + (["can change"] if n.get("changeable") else [])
        if n.get("superseded_by"):
            bits.append(f"superseded by {n['superseded_by']}")
        return ", ".join(bits)

    items = []
    for n in audit.sample_nuggets(refs, n=AUDIT_NUGGETS, seed=1):
        doc = texts.get((n["bank"], n["document_id"]), "")
        ex = audit.best_excerpt(doc, n["text"])
        show = [{"title": f"Nugget ({tag(n)})", "text": n["text"]}]
        if ex["found"]:
            show.append({"title": f"Where it seems to come from: {n['document_id']} ({n['date'][:10]}, {n['bank'].split('::')[1]})",
                         "text": ex["text"], "mark": [ex["start"], ex["end"]]})
        else:
            show.append({"title": "No matching passage found", "text": "Nothing in the document shares this nugget's words. "
                         "Open the document below; if it is not there, answer 4."})
        show.append({"title": f"Whole document ({len(doc):,} chars)" + (" - first 60k shown" if len(doc) > 60_000 else ""),
                     "text": doc[:60_000], "collapsed": True})
        items.append({"id": n["id"], "show": show})
    precision = {"set": "audit-precision", "quick": True,
                 "instructions": "Is this nugget right? Compare it with the highlighted passage (open the whole document only if needed).\n"
                                 "Press 1-5 to answer and move on:  1 correct  2 importance wrong (vital vs okay)  "
                                 "3 vague or not self-contained  4 not what the document says  5 can't tell",
                 "fields": [{"name": "verdict", "choices": PRECISION_CHOICES}], "items": items}
    save(ctx.root / "audit/precision-items.json", precision)

    ritems = []
    for r in audit.recall_documents(refs, n=AUDIT_RECALL_DOCS, seed=1):
        lines = "\n".join(f"{k + 1}. {n['text']}" for k, n in enumerate(r["nuggets"]))
        mine = [g for g in gaps if g["bank"] == r["bank"] and r["id"] in (g["from"]["document_id"], g["to"]["document_id"])]
        show = [{"title": f"Document {r['id']} ({r['date'][:10]}, {r['bank'].split('::')[1]}, {r['chars']:,} chars)",
                 "text": texts[(r["bank"], r["id"])]},
                {"title": f"Nuggets ({len(r['nuggets'])})", "text": lines}]
        if mine:
            show.append({"title": "States a change history expects here but no nugget states", "text": "\n".join(
                f"{g['subject']}: {g['from']['state']} -> {g['to']['state']}" for g in mine)})
        ritems.append({"id": f"{r['bank']}|{r['id']}", "show": show})
    recall = {"set": "audit-recall", "ordered": True,
              "instructions": "Read the document, then the nugget list. Is anything a future agent would need missing from the list?\n"
                              "If so, write each missing item on its own line in the box.",
              "fields": [{"name": "verdict", "choices": ["nothing important missing", "something missing"]},
                         {"name": "missing", "type": "text", "help": "One missing item per line (leave empty if nothing is missing)"}],
              "items": ritems}
    save(ctx.root / "audit/recall-items.json", recall)
    a = ctx.root / "audit"
    print(f"precision: {len(items)} nuggets, one keypress each\n  uv run python -m memdrift.labelpage {a / 'precision-items.json'} {a / 'precision-labels.json'}\n"
          f"recall: {len(ritems)} short documents\n  uv run python -m memdrift.labelpage {a / 'recall-items.json'} {a / 'recall-labels.json'} --port 8766")


def step_audit_report(ctx: Ctx) -> None:
    """Error rates with 95% Wilson intervals from the maintainer's audit labels."""
    a = ctx.root / "audit"
    labels = load(a / "precision-labels.json")["labels"] if (a / "precision-labels.json").exists() else {}
    answered = [v["verdict"] for v in labels.values() if v["verdict"] != "can't tell"]
    n = len(answered)
    print(f"precision: {len(labels)} labelled, {n} decided")
    for choice in PRECISION_CHOICES[1:4]:
        k = sum(v == choice for v in answered)
        lo, hi = stats.wilson(k, n)
        print(f"  {choice:<30} {k:>3}/{n}  {k / max(n, 1):6.1%}  [{lo:.1%}, {hi:.1%}]")
    k = sum(v != "correct" for v in answered)
    lo, hi = stats.wilson(k, n)
    print(f"  {'any error':<30} {k:>3}/{n}  {k / max(n, 1):6.1%}  [{lo:.1%}, {hi:.1%}]")
    rl = load(a / "recall-labels.json")["labels"] if (a / "recall-labels.json").exists() else {}
    missing = [m for v in rl.values() for m in (v.get("missing") or "").splitlines() if m.strip()]
    print(f"recall: {len(rl)} documents, {sum(v['verdict'] == 'something missing' for v in rl.values())} with something missing, "
          f"{len(missing)} missing items in all")



# ------------------------------------------------------------------------------------ replay

LIVE_BEFORE = os.environ.get("MEMDRIFT_LIVE_BEFORE", "9999-12-31")  # pages created on or after the corpus cut date are left out


def step_freeze_live(ctx: Ctx) -> None:
    """Copy production's bank configs and page definitions into the corpus once (read-only GETs),
    so every replay of this corpus version creates the same banks and pages."""
    out = ctx.root / "live.json"
    if out.exists():
        print(f"{out} exists; delete it to freeze again")
        return
    banks = sorted({m["bank"] for m in load(ctx.root / "manifest.json")})
    live = {}
    for b in banks:
        cfg = ctx.client.get_config(b)
        pages = [{k: p[k] for k in ("name", "source_query", "tags", "trigger", "max_tokens") if k in p}
                 for p in ctx.client.list_pages(b) if p["created_at"][:10] < LIVE_BEFORE]
        live[b] = {"config": cfg, "pages": pages}
        print(f"{b}: {len(cfg)} config keys, {len(pages)} pages")
    save(out, live)


def _load_screen(ctx: Ctx) -> dict:
    """Read-only loader for `corpus-v1/screen-v1.json`. Never creates or overwrites frozen corpus
    files implicitly; verifies input_hashes, seed and targets match."""
    docs = documents(ctx)
    hist = load(ctx.root / "changes/confirmed.json")
    qs = load(ctx.root / "questions/confirmed.json")
    expected_hashes = screen.input_hashes(docs, hist, qs)
    path = ctx.root / f"{screen.SCREEN_VERSION}.json"
    if not path.exists():
        raise SystemExit(
            f"missing {path}; run `uv run python -m memdrift.build screen-select` after maintainer approval "
            "to create the frozen screen-v1 definition."
        )
    saved = load(path)
    if saved.get("input_hashes") != expected_hashes:
        raise SystemExit(
            f"{path} input hashes do not match current corpus inputs; "
            "remove it and re-run `screen-select` only if intentionally rebuilding the screen."
        )
    if (saved.get("version") != screen.SCREEN_VERSION
            or saved.get("seed") != screen.DEFAULT_SEED
            or saved.get("targets") != screen.DEFAULT_TARGETS):
        raise SystemExit(
            f"{path} version/seed/targets ({saved.get('version')}, {saved.get('seed')}, {saved.get('targets')}) "
            f"do not match expected defaults ({screen.SCREEN_VERSION}, {screen.DEFAULT_SEED}, {screen.DEFAULT_TARGETS})."
        )
    return saved


def step_screen_select(ctx: Ctx, *, apply: bool = False) -> None:
    """Build and freeze `corpus-v1/screen-v1.json`. Dry-run unless `--apply` is passed (writes under corpus-v1)."""
    path = ctx.root / f"{screen.SCREEN_VERSION}.json"
    if path.exists():
        s = _load_screen(ctx)
        c = s["counts"]
        print(f"{s['version']} (already exists): {c['documents']} docs, {c['questions']} reflect Qs, "
              f"{c['recall_questions']} recall Qs, {c['replay_questions']} replay Qs -> {path}")
        return
    s = screen.build_screen(documents(ctx), load(ctx.root / "changes/confirmed.json"),
                            load(ctx.root / "questions/confirmed.json"))
    c = s["counts"]
    if not apply:
        print(f"[dry-run] would write {path}: {c['documents']} docs, {c['questions']} reflect Qs, "
              f"{c['recall_questions']} recall Qs, {c['replay_questions']} replay Qs (pass --apply after approval)")
        return
    save(path, s)
    print(f"{s['version']}: {c['documents']} docs, {c['questions']} reflect Qs, "
          f"{c['recall_questions']} recall Qs, {c['replay_questions']} replay Qs -> {path}")


def estimate_screen_usd(ctx: Ctx, mode: str, *, challenger: str = "", model: str = "") -> dict:
    """Rough token & USD estimate for a metered `screen-v1` run (DESIGN §11 / ADR 0003)."""
    if mode not in ("reflect", "all"):
        raise SystemExit(f"screen-estimate: --mode must be 'reflect' or 'all', got {mode!r}")
    sc = _load_screen(ctx)
    docs = documents(ctx)
    sdocs = {tuple(x) for x in sc["documents"]}
    prices = budget.load_prices(MEMDRIFT_HOME)
    conf_prices, conf_model = (None, None)
    if challenger:
        conf_prices, conf_model = _load_conf_prices(_source(ctx, challenger)[0] / "challenger.conf")
    eff_model = model or conf_model or os.environ.get("BASELINE_MODEL", "gpt-6.1-sol")
    if mode == "reflect":
        n_q = len(sc["questions"])
        # Rough estimate: ~3 reflect LLM calls/question, ~8k input + ~1k output tokens per call
        in_tok, out_tok, calls = n_q * 3 * 8_000, n_q * 3 * 1_000, n_q * 3
    else:
        chars = sum(len(d["text"]) for d in docs if (d["bank"], d["id"]) in sdocs)
        # Rough estimate: retain + consolidation (~2.5x doc tokens input, ~15% output) + replay_questions reflect
        n_q = len(sc["replay_questions"])
        in_tok = int(chars / 4 * 2.5) + n_q * 3 * 8_000
        out_tok = int(chars / 4 * 0.15) + n_q * 3 * 1_000
        calls = len(sdocs) * 10 + n_q * 3
    cost = budget.trace_cost_usd(
        [{"model": eff_model, "scope": mode, "input_tokens": in_tok, "cached_tokens": 0, "output_tokens": out_tok}],
        prices=prices, override=conf_prices, override_model=conf_model or eff_model,
    )
    return {"mode": mode, "model": eff_model, "calls": calls, "input_tokens": in_tok,
            "output_tokens": out_tok, "usd": cost["usd"], "price_status": cost["price_status"]}


def step_screen_estimate(ctx: Ctx, mode: str, *, challenger: str = "", cap: float | None = None) -> None:
    est = estimate_screen_usd(ctx, mode, challenger=challenger)
    usd_str = est["price_status"] if est["usd"] is None else f"${est['usd']:.2f}"
    print(f"screen-v1 rough estimate ({mode}, {est['model']}): ~{est['calls']} calls, ~{est['input_tokens']:,} in / "
          f"~{est['output_tokens']:,} out tokens, est {usd_str}")
    if est["usd"] is None:
        raise SystemExit(
            f"screen-estimate: cannot enforce cap without a price for {est['model']!r}; "
            f"set INPUT_USD/OUTPUT_USD (and optional CACHED_USD) in challengers/{challenger or 'NAME'}.conf "
            f"or add [models.\"{est['model']}\"] to $MEMDRIFT_HOME/prices.toml."
        )
    if cap is None:
        raise SystemExit("screen-estimate: a maintainer-approved --cap USD (or SCREEN_PAID_CAP) is required for paid screen runs.")
    if est["usd"] > cap:
        raise SystemExit(f"screen-estimate: estimated ${est['usd']:.2f} exceeds approved cap ${cap:.2f}")


SUBSCRIPTION_PROVIDERS = {"openai-codex"}  # billed by subscription, not per token (matches challenge.sh)


def baseline_is_subscription(home: Path) -> bool:
    """True when every LLM provider in `$MEMDRIFT_HOME/base.env` is subscription-billed, so a baseline
    replay has no per-token spend to estimate or cap. A missing base.env or any other provider is metered."""
    env = home / "base.env"
    if not env.exists():
        return False
    providers = set()
    for line in env.read_text().splitlines():
        k, sep, v = line.strip().removeprefix("export ").partition("=")
        if sep and k.startswith("HINDSIGHT_API_") and k.endswith("LLM_PROVIDER"):
            providers.add(v.split("#")[0].strip().strip("'\""))
    return bool(providers) and providers <= SUBSCRIPTION_PROVIDERS


def step_replay(ctx: Ctx, run: str, only: list[str], out: Path | None = None, *, screen_mode: bool = False) -> None:
    """Replay the corpus into fresh bench banks (DESIGN.md §9): retain in date order, snapshot,
    consolidate, snapshot, pages, reflect; then the probes on copies of the consolidated banks."""
    live = load(ctx.root / "live.json")
    out = (out or ctx.root.parent / "baseline-v1") / run
    docs = documents(ctx)
    qs = load(ctx.root / "questions/confirmed.json")
    prb = load(ctx.root / "probes/confirmed.json")
    if screen_mode:
        sc = _load_screen(ctx)
        sdocs = {tuple(x) for x in sc["documents"]}
        sqs = set(sc["replay_questions"])
        docs = [d for d in docs if (d["bank"], d["id"]) in sdocs]
        qs = [q for q in qs if q["id"] in sqs]
        prb = []  # probes are diagnostic only, not part of screen-v1 early stopping
    r = replay.Replay(replay.Bench(), out)
    banks = [b for b in sorted(live) if not only or replay.short(b) in only]
    for b in banks:
        bdocs = [d for d in docs if d["bank"] == b]
        bqs = [{**q} for q in qs if q["bank"] == b]
        if screen_mode and not bdocs:
            continue
        name = f"v1-{run}-{screen.SCREEN_VERSION}::{replay.short(b)}" if screen_mode else f"v1-{run}::{replay.short(b)}"
        print(f"== {b} -> {name}", flush=True)
        bpages = [] if screen_mode else live[b]["pages"]
        r.run_bank(b, name, bdocs, live[b]["config"], bpages, bqs)
    for b in banks:
        ps = [p for p in prb if p["source_bank"] == b]
        if not ps:
            continue
        ctx_doc = next(d for d in sorted(docs, key=lambda d: d["date"]) if d["bank"] == b and d.get("kind") == "conversation")
        context = {k: ctx_doc[k] for k in ("context", "strategy", "observation_scopes", "tags") if ctx_doc.get(k)}
        name = f"v1-{run}::{replay.short(b)}-probe"
        print(f"== probes {b} -> {name} ({len(ps)})", flush=True)
        r.run_probes(b, name, out / "snapshots" / f"{replay.short(b)}-consolidated.zip", ps, context)
    print(f"replay {run} done -> {out}")

# --------------------------------------------------------------------------------------- pilot

PILOT_RUNS = ("run1", "run2")


def _pilot_inputs(ctx: Ctx, full: bool = False, base: Path | None = None, *, screen_mode: bool = False,
                  read_only: bool = False) -> dict:
    out = ctx.root.parent / "pilot-v1"
    base = base or ctx.root.parent / "baseline-v1"
    docs = documents(ctx)
    refs = references(ctx)
    qs = load(ctx.root / "questions/confirmed.json")
    live = load(ctx.root / "live.json")
    if full:  # the scorable units come from the baseline, so every configuration is scored on the same ones
        pages = {b: load(ctx.root.parent / "baseline-v1" / "run1" / f"pages-{pilot.short(b)}.json")["pages"] for b in live}
        sample = pilot.full_sample(docs, refs, qs, pages)
        if screen_mode:
            sc = _load_screen(ctx)
            sdocs = {tuple(x) for x in sc["documents"]}
            sqs = set(sc["questions"]) | set(sc["replay_questions"])
            sample = {
                "documents": [d for d in sample["documents"] if tuple(d) in sdocs],
                "questions": [q for q in sample["questions"] if q in sqs],
                "pages": [],  # knowledge pages excluded from screen-v1 early stopping
            }
    elif (out / "sample.json").exists():
        sample = load(out / "sample.json")
    else:
        pages = {b: load(base / "run1" / f"pages-{pilot.short(b)}.json")["pages"] for b in live}
        sample = pilot.select(docs, refs, qs, pages)
        if not read_only:
            save(out / "sample.json", sample)
    hist = load(ctx.root / "changes/confirmed.json")
    return {"out": out, "base": base, "histories": hist, "docs": {(d["bank"], d["id"]): d for d in docs}, "refs": refs,
            "questions": {q["id"]: q for q in qs}, "live": live, "sample": sample}


def pilot_jobs(ctx: Ctx, full: bool = False, fact_batch: int = labels.FACT_BATCH,
               obs_batch: int = labels.OBS_BATCH, base: Path | None = None, runs=PILOT_RUNS, *,
               screen_mode: bool = False) -> list[dict]:
    """Every labelling unit, for one judge: {key, stage, chars, run(judge) -> labels}. The pilot's
    sample by default; with full, every document, question and scorable page (phase 5). Stages
    whose outputs a run lacks (an isolated reflect run has no snapshots or pages) are skipped."""
    I = _pilot_inputs(ctx, full, base, screen_mode=screen_mode)
    refs, jobs = I["refs"], []
    nug = {n["id"]: n for r in refs.values() for n in r["nuggets"]}
    for run in runs:
        snaps = {}
        has_snaps = (I["base"] / run / "snapshots").is_dir() and any((I["base"] / run / "snapshots").glob("*-retained.zip"))

        def snap(bank, kind):
            k = (bank, kind)
            if k not in snaps:
                snaps[k] = pilot.snapshot(I["base"] / run / "snapshots" / f"{pilot.short(bank)}-{kind}.zip")
            return snaps[k]

        bank_obs: dict = {}
        for bank, did in (I["sample"]["documents"] if has_snaps else []):
            d, r = I["docs"][(bank, did)], refs[(bank, did)]
            text = audit.document_context(audit.readable(d["text"]), "")
            m = _mission(I["live"][bank]["config"], d.get("strategy"))
            mission = "\n".join(x for x in (m[0], m[2]) if x)
            facts = snap(bank, "retained")["documents"].get(did, [])
            for k, batch in enumerate(pilot.batches(facts, fact_batch)):
                if batch:
                    jobs.append({"key": f"{run}/facts/{safe(did)}-{k}", "stage": "facts", "chars": len(text) + sum(len(f["text"]) for f in batch),
                                 "run": lambda j, text=text, d=d, mission=mission, batch=batch, r=r, key=f"{run}/facts/{did}-{k}":
                                 labels.label_facts(text, d["date"][:10], mission, batch, r["nuggets"], j, label=key)})
            obs = pilot.observations_for(snap(bank, "consolidated"), did)
            chg = pilot.changes_for(I["histories"], bank, {x for o in obs for x in o["documents"]} | {did})
            if full:  # observations citing several documents are labelled once per bank, below
                bank_obs.setdefault(bank, {}).update({o["id"]: o for o in obs})
            for k, batch in enumerate([] if full else pilot.batches(obs, obs_batch)):
                if batch:
                    jobs.append({"key": f"{run}/observations/{safe(did)}-{k}", "stage": "observations",
                                 "chars": sum(len(o["text"]) + sum(map(len, o["facts"])) for o in batch) + sum(len(c["old"]) + len(c["new"]) for c in chg),
                                 "run": lambda j, batch=batch, chg=chg, key=f"{run}/observations/{did}-{k}": labels.label_observations(batch, chg, j, label=key)})
            vital = [n for n in r["nuggets"] if n["importance"] == "vital"]
            if not vital:
                continue
            if not obs:  # nothing to find the nuggets in: all absent, no call
                jobs.append({"key": f"{run}/nugget_recall/{safe(did)}", "stage": "nugget_recall", "chars": 0,
                             "run": lambda j, vital=vital: [{"id": n["id"], "present": "absent", "rationale": "no observations cite this document", "missing": False} for n in vital]})
                continue
            jobs.append({"key": f"{run}/nugget_recall/{safe(did)}", "stage": "nugget_recall", "chars": sum(len(o["text"]) for o in obs) + sum(len(n["text"]) for n in vital),
                         "run": lambda j, vital=vital, obs=obs, key=f"{run}/nugget_recall/{did}": labels.label_nugget_recall(vital, [o["text"] for o in obs], j, label=key)})
        for bank, byid in sorted(bank_obs.items()):
            obs = [byid[i] for i in sorted(byid)]
            chg = pilot.changes_for(I["histories"], bank)
            for k, batch in enumerate(pilot.batches(obs, obs_batch)):
                if batch:
                    jobs.append({"key": f"{run}/observations/{safe(pilot.short(bank))}-{k}", "stage": "observations",
                                 "chars": sum(len(o["text"]) + sum(map(len, o["facts"])) for o in batch) + sum(len(c["old"]) + len(c["new"]) for c in chg),
                                 "run": lambda j, batch=batch, chg=chg, key=f"{run}/observations/{bank}-{k}": labels.label_observations(batch, chg, j, label=key)})
        answers = {}
        for qid in I["sample"]["questions"]:
            q = I["questions"][qid]
            sb = pilot.short(q["bank"])
            if sb not in answers:
                rpath = I["base"] / run / f"reflect-{sb}.json"
                if screen_mode and not rpath.exists():
                    answers[sb] = {}
                else:
                    answers[sb] = {a["id"]: a for a in load(rpath)["answers"]}
            if screen_mode and qid not in answers[sb]:
                continue
            a = answers[sb][qid]
            src = pilot.sources_text(a.get("based_on"))
            ns = [nug[x] for x in q.get("answer_nuggets", []) if x in nug]
            old = [nug[x] for x in q.get("outdated", []) if x in nug]
            jobs.append({"key": f"{run}/answer/{qid}", "stage": "answer", "chars": len(src) + len(a.get("answer") or "") + 2000,
                         "run": lambda j, q=q, a=a, src=src, ns=ns, old=old, key=f"{run}/answer/{qid}":
                         labels.label_answer(q, a.get("answer") or "", src, ns, old, j, label=key)})
        for bank, name in I["sample"]["pages"]:
            if not (I["base"] / run / f"pages-{pilot.short(bank)}.json").exists():
                continue
            pg = next(p for p in load(I["base"] / run / f"pages-{pilot.short(bank)}.json")["pages"] if p["name"] == name)
            ref = "\n".join(f"- [{n['id'].split('#')[0]}] {n['text']}" for r in refs.values() if r["bank"] == bank for n in r["nuggets"])
            chg = pilot.changes_for(I["histories"], bank)
            jobs.append({"key": f"{run}/page/{safe(pilot.short(bank))}-{safe(name)}", "stage": "page",
                         "chars": len(ref) + len(pg.get("content") or "") + sum(len(c["old"]) + len(c["new"]) for c in chg),
                         "run": lambda j, name=name, pg=pg, ref=ref, chg=chg, key=f"{run}/page/{bank}/{name}":
                         labels.label_page(name, pg.get("question") or "", pg.get("content") or "", ref, chg, j, label=key)})
    return jobs


PILOT_FIELDS = {"facts": ["support", "missed_change", "untimed_state", "standalone", "in_mission", "matches"],
                "observations": ["wrong_merge", "attribution", "outdated"],
                "nugget_recall": ["present"], "answer": ["grade", "outdated"], "answer_nugget": ["present"],
                "page": ["outdated"], "page_part": ["coverage"]}
_WORST = {"supported": 0, "partly": 1, "unsupported": 2}


def _precision(claims: list[dict], key: str) -> float | None:
    return sum(c.get(key) == "supported" for c in claims) / len(claims) if claims else None


def _items(stage: str, key: str, labs) -> dict[str, list[dict]]:
    """One unit's labels as comparable items, by comparison set. Items a judge lost (no label) are
    marked missing and left out of agreement; the report counts them."""
    run = key.split("/")[0]
    if stage in ("facts", "nugget_recall"):
        return {stage: [{**x, "id": f"{run}|{x['id']}", "matches": json.dumps(x.get("matches", []))} for x in labs]}
    if stage == "observations":
        return {stage: [{"id": f"{run}|{x['id']}", "missing": x.get("missing", False), "wrong_merge": x.get("wrong_merge"),
                         "attribution": max((c["attribution"] for c in x.get("claims", [])), key=lambda a: _WORST.get(a, 3), default="none"),
                         "outdated": "yes" if any(c.get("outdated") == "yes" for c in x.get("claims", [])) else "no"} for x in labs]}
    cl = labs.get("claims", [])
    if stage == "answer":
        return {"answer": [{"id": key, "grade": labs.get("grade"), "outdated": labs.get("outdated"),
                            "precision": _precision(cl, "support")}],
                "answer_nugget": [{"id": f"{key}|{n}", "present": v, "missing": not v} for n, v in (labs.get("nuggets") or {}).items()]}
    return {"page": [{"id": key, "outdated": "yes" if any(c.get("outdated") == "yes" for c in cl) else "no",
                      "precision": _precision(cl, "support"), "n_claims": len(cl)}],
            "page_part": [{"id": f"{key}|{p.get('part')}", "coverage": p.get("coverage")} for p in labs.get("parts", [])]}


def _check_unmigrated_nugget_recall(lab_root: Path) -> None:
    """Refuse to run when any legacy `run*/recall/` nugget-recall label dir exists under `lab_root`,
    even beside an existing `nugget_recall/`, so old labels are never silently skipped or re-billed."""
    if not lab_root.is_dir():
        return
    legacy = [p for p in sorted(lab_root.glob("**/run*/recall")) if p.is_dir()]
    if legacy:
        shown = ", ".join(str(p) for p in legacy[:4])
        raise SystemExit(
            f"found {len(legacy)} unmigrated legacy nugget-recall dir(s) ({shown}); "
            "run `uv run python -m memdrift.build migrate-nugget-recall` to inspect and `--apply` to rename."
        )


def step_migrate_nugget_recall(ctx: Ctx, apply: bool = False) -> None:
    """Rename legacy `labels/*/run*/recall/` directories to `nugget_recall/` across score-v1,
    pilot-v1 and challengers. Dry-run by default; pass `--apply` after maintainer approval."""
    score_root = ctx.root.parent
    found = [p for p in sorted(score_root.glob("**/labels/*/run*/recall")) if p.is_dir()]
    if not found:
        print("no legacy labels/*/run*/recall/ directories to migrate")
        return
    conflicts = [p for p in found if (p.parent / "nugget_recall").exists()]
    if conflicts:
        raise SystemExit(f"cannot migrate: destination nugget_recall/ already exists next to {conflicts[0]}")
    for p in found:
        dst = p.parent / "nugget_recall"
        if apply:
            p.rename(dst)
            print(f"renamed {p} -> {dst}")
        else:
            print(f"[dry-run] would rename {p} -> {dst}")
    if apply:
        print("note: re-run `uv run python -m memdrift.build noise` so noise.json updates recall.nugget_recall -> nugget_recall.nugget_recall")
    else:
        print(f"{len(found)} directory(ies) found; re-run with `--apply` to rename (then re-run `noise`).")


def step_pilot(ctx: Ctx) -> None:
    jobs = pilot_jobs(ctx)
    out = ctx.root.parent / "pilot-v1" / labels.RUBRIC_VERSION
    _check_unmigrated_nugget_recall(out / "labels")
    judges = {"gemini": ctx.gemini(level="medium", expected=0.25), "claude": ctx.claude()}

    def one(arg):
        name, j = arg
        path = out / "labels" / name / f"{j['key']}.json"
        if path.exists():
            return name, j, load(path)
        try:
            labs = j["run"](judges[name])
        except JudgeError as e:
            print(f"  {name} {j['key']}: failed: {e}", flush=True)
            return name, j, None
        save(path, {"rubric": labels.rubric_hash(), "labels": labs})
        print(f"  {name} {j['key']}", flush=True)
        return name, j, {"labels": labs}

    from concurrent.futures import ThreadPoolExecutor as TPE
    with TPE(4) as ex:
        res = list(ex.map(one, [(n, j) for j in jobs for n in judges]))
    items: dict = {}
    for name, j, rec in res:
        if rec is not None:
            for st, xs in _items(j["stage"], j["key"], rec["labels"]).items():
                items.setdefault((st, name), []).extend(xs)
    agreement = {st: labels.compare(items.get((st, "gemini"), []), items.get((st, "claude"), []), f) for st, f in PILOT_FIELDS.items()}
    lost = {f"{st}/{n}": sum(1 for x in items.get((st, n), []) if x.get("missing")) for st in PILOT_FIELDS for n in judges}
    prec = {}
    for st in ("answer", "page"):
        g = {x["id"]: x["precision"] for x in items.get((st, "gemini"), [])}
        c = {x["id"]: x["precision"] for x in items.get((st, "claude"), [])}
        both = [(g[k], c[k]) for k in g if k in c and g[k] is not None and c[k] is not None]
        if both:
            prec[st] = {"n": len(both), "gemini": sum(a for a, _ in both) / len(both), "claude": sum(b for _, b in both) / len(both),
                        "mean_abs_diff": sum(abs(a - b) for a, b in both) / len(both)}
    save(out / "agreement.json", {"rubric": labels.rubric_hash(), "agreement": agreement, "lost": lost, "precision": prec})
    lines = [f"# Pilot agreement, Gemini vs Claude (rubric {labels.rubric_hash()})", ""]
    for st, fs in agreement.items():
        for f, r in fs.items():
            if r.get("n"):
                k = "n/a" if r["kappa"] is None else f"{r['kappa']:.2f}"
                lines.append(f"- {st}.{f}: n={r['n']}, agreement {r['agreement']:.0%}, kappa {k}, {len(r['disagreements'])} disagreements")
    for st, r in prec.items():
        lines.append(f"- {st} claim precision: Gemini {r['gemini']:.0%}, Claude {r['claude']:.0%}, mean |diff| {r['mean_abs_diff']:.2f} (n={r['n']})")
    lines.append(f"- labels lost (no usable id): {', '.join(f'{k} {v}' for k, v in lost.items() if v) or 'none'}")
    write_atomic(out / "disagreements.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(ctx.ledger.summary())


def step_pilot_v3(ctx: Ctx, thresholds_path: Path | None = None) -> None:
    """Run the `stage-labels-v3` 3-tier cascade (Code -> Jev -> real ClaudeJudge escalation) on the
    frozen pilot sample (facts, observations.outdated, answers), persisting each item resumable
    under `pilot-v1/stage-labels-v3/labels/`, and report agreement (kappa, PABAK, escalation rate)
    plus PPI-calibrated estimates against `stage-labels-v2`."""
    I = _pilot_inputs(ctx)
    v2_claude = ctx.root.parent / "pilot-v1" / labels.RUBRIC_VERSION / "labels" / "claude"
    if not v2_claude.is_dir():
        raise SystemExit(f"missing stage-labels-v2 pilot labels under {v2_claude}; run `pilot` first")
    thresholds = load(thresholds_path) if thresholds_path else None
    out = ctx.root.parent / "pilot-v1" / cascade.RUBRIC_VERSION_V3
    ldir = out / "labels"
    jev, claude = ctx.jev(), ctx.claude()
    nug = {n["id"]: n for r in I["refs"].values() for n in r["nuggets"]}

    rubric = cascade.rubric_hash_v3()

    def run_item(rel_key: str, item_id: str, fp: str, fn) -> dict:
        path = ldir / f"{rel_key}.json"
        if path.exists():
            rec = load(path)
            if not rec.get("missing") and rec.get("fingerprint") == fp and rec.get("rubric") == rubric:
                return rec
        try:
            got = fn()
            got["id"] = item_id
            got["rubric"] = rubric
            got["fingerprint"] = fp
        except JudgeError as e:
            print(f"  failed {rel_key}: {e}", flush=True)
            got = {"id": item_id, "rubric": rubric, "missing": True, "error": str(e), "fingerprint": fp}
        save(path, got)
        return got

    v2_facts, v3_facts = [], []
    v2_obs, v3_obs = [], []
    v2_answers, v3_answers = [], []
    missing_v2_answers: list[str] = []
    for run in PILOT_RUNS:
        for f in sorted((v2_claude / run / "facts").glob("*.json")):
            for row in load(f)["labels"]:
                if not row.get("missing"):
                    v2_facts.append({**row, "id": f"{run}|{row['id']}"})
        for f in sorted((v2_claude / run / "observations").glob("*.json")):
            for row in load(f)["labels"]:
                if not row.get("missing"):
                    outdated = "yes" if any(c.get("outdated") == "yes" for c in row.get("claims", [])) else "no"
                    v2_obs.append({"id": f"{run}|{row['id']}", "outdated": outdated})
        r_snaps, c_snaps = {}, {}
        for bank, did in I["sample"]["documents"]:
            if bank not in r_snaps:
                r_snaps[bank] = pilot.snapshot(I["base"] / run / "snapshots" / f"{pilot.short(bank)}-retained.zip")
                c_snaps[bank] = pilot.snapshot(I["base"] / run / "snapshots" / f"{pilot.short(bank)}-consolidated.zip")
            m = _mission(I["live"][bank]["config"], I["docs"][(bank, did)].get("strategy"))
            mission = "\n".join(x for x in (m[0], m[2]) if x)
            for fact in r_snaps[bank]["documents"].get(did, []):
                fid = f"{run}|{fact['id']}"
                fp = cascade.item_fingerprint(thresholds, {"fact": fact, "mission": mission})
                v3_facts.append(run_item(
                    f"{run}/facts/{safe(fact['id'])}", fid, fp,
                    lambda f_=fact, mi=mission, lbl=f"{run}/facts/{fact['id']}": cascade.label_fact_small_state(
                        f_, mi, jev, lambda ff, _s, _i: cascade.claude_escalate_fact(ff, mi, claude, label=lbl),
                        thresholds=thresholds, label=lbl,
                    ),
                ))
            obs_list = pilot.observations_for(c_snaps[bank], did)
            chg = pilot.changes_for(I["histories"], bank, {x for o in obs_list for x in o["documents"]} | {did})
            for obs in obs_list:
                oid = f"{run}|{obs['id']}"
                fp = cascade.item_fingerprint(thresholds, {"obs": obs["text"], "changes": chg})
                v3_obs.append(run_item(
                    f"{run}/observations/{safe(obs['id'])}", oid, fp,
                    lambda o_=obs, ch=chg, lbl=f"{run}/observations/{obs['id']}": cascade.label_observation_outdated(
                        o_, ch, jev, lambda oo: cascade.claude_escalate_observation_outdated(oo, ch, claude, label=lbl),
                        thresholds=thresholds, label=lbl,
                    ),
                ))
        for qid in I["sample"]["questions"]:
            v2_path = v2_claude / run / "answer" / f"{qid}.json"
            if not v2_path.exists():
                missing_v2_answers.append(f"{run}/answer/{qid}")
                continue
            a_v2 = load(v2_path)["labels"]
            q = I["questions"][qid]
            sb = pilot.short(q["bank"])
            ans_row = next(a for a in load(I["base"] / run / f"reflect-{sb}.json")["answers"] if a["id"] == qid)
            ns = [nug[x] for x in q.get("answer_nuggets", []) if x in nug]
            old = [nug[x] for x in q.get("outdated", []) if x in nug]
            aid = f"{run}/answer/{qid}"
            v2_answers.append({**a_v2, "id": aid})
            fp = cascade.item_fingerprint(thresholds, {
                "q": q["question"], "qtype": q.get("type", ""), "gold": q.get("answer", ""),
                "ans": ans_row.get("answer") or "", "nuggets": [n["text"] for n in ns],
                "outdated": [n["text"] for n in old],
            })
            v3_answers.append(run_item(
                f"{run}/answer/{safe(qid)}", aid, fp,
                lambda q_=q, ans=ans_row.get("answer") or "", ns_=ns, old_=old, lbl=aid: cascade.label_answer_small_state(
                    q_, ans, ns_, old_, jev,
                    lambda qq, aa, _g, _o: cascade.claude_escalate_answer(qq, aa, ns_, old_, claude, label=lbl),
                    thresholds=thresholds, label=lbl,
                ),
            ))

    agr = {
        "facts": cascade.pilot_agreement(v2_facts, v3_facts, ["standalone", "in_mission"]),
        "observations": cascade.pilot_agreement(v2_obs, v3_obs, ["outdated"]),
        "answer": cascade.pilot_agreement(v2_answers, v3_answers, ["grade", "outdated"]),
    }

    ppi = {
        "status": "deferred",
        "reason": "complete pilot is fully paired with stage-labels-v2; PPI calibration runs against disjoint unlabelled items during full scoring once pilot-v3 is approved",
    }

    save(out / "agreement.json", {
        "rubric": rubric, "against": labels.rubric_hash(),
        "thresholds": cascade.effective_thresholds(thresholds),
        "missing_v2_answers": missing_v2_answers,
        "agreement": agr, "ppi": ppi,
    })
    lines = [f"# Pilot v3 agreement: {rubric} vs {labels.rubric_hash()}", ""]
    if missing_v2_answers:
        lines += [f"- warning: missing stage-labels-v2 answer labels ({len(missing_v2_answers)}): {', '.join(missing_v2_answers[:5])}", ""]
    for st, fs in agr.items():
        for field, r in fs.items():
            if r.get("n"):
                k = "n/a" if r["kappa"] is None else f"{r['kappa']:.2f}"
                lines.append(
                    f"- {st}.{field}: n={r['n']}, agreement {r['agreement']:.0%}, PABAK {r['pabak']:.2f}, "
                    f"kappa {k}, escalated {r['escalation_rate']:.0%} (of {r['n_model_graded']} model-graded)"
                )
    lines += ["", f"PPI: {ppi['status']} ({ppi['reason']})."]
    write_atomic(out / "agreement.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    print(ctx.ledger.summary())


def _pilot_ppi(v2_list: list[dict], v3_list: list[dict], field: str, positive: str) -> dict:
    """Compute PPI using strictly DISJOINT gold (paired with v2) and unlabelled (v3-only) sets.
    Reports unavailable when fewer than 2 paired or 2 disjoint unlabelled items exist."""
    v2_map = {x["id"]: float(x.get(field) == positive) for x in v2_list if not x.get("missing")}
    v3_valid = [x for x in v3_list if not x.get("missing")]
    paired = [(v2_map[x["id"]], float(x.get(field) == positive)) for x in v3_valid if x["id"] in v2_map]
    unlabelled = [float(x.get(field) == positive) for x in v3_valid if x["id"] not in v2_map]
    if len(paired) < 2 or len(unlabelled) < 2:
        return {"status": "unavailable", "reason": "insufficient disjoint unlabelled items",
                "n_gold": len(paired), "n_unlabelled": len(unlabelled)}
    return {"status": "ok", **cascade.ppi_calibrate([g for g, _ in paired], [s for _, s in paired], unlabelled)}


SPOT_LABELS = [("facts", "support", 5), ("facts", "missed_change", 3), ("facts", "in_mission", 3), ("facts", "matches", 4),
               ("observations", "attribution", 7), ("observations", "outdated", 3), ("nugget_recall", "present", 3),
               ("answer_nugget", "present", 2)]


def step_spot_labels(ctx: Ctx) -> None:
    """Phase 4 spot check: 30 random pilot items over the frozen rubric's labels, weighted to the weak
    ones. The maintainer gives the label blind; both judges' labels are stored for agreement and PPI."""
    I = _pilot_inputs(ctx)
    base = ctx.root.parent / "pilot-v1" / labels.RUBRIC_VERSION / "labels"
    _check_unmigrated_nugget_recall(base)
    rng = random.Random(11)
    texts = {k: audit.readable(d["text"]) for k, d in I["docs"].items()}
    nug = {n["id"]: n for r in I["refs"].values() for n in r["nuggets"]}
    bank_of = {i: b for (b, i) in I["docs"]}
    snaps: dict = {}

    def snap(run, bank, kind):
        k = (run, bank, kind)
        if k not in snaps:
            snaps[k] = pilot.snapshot(I["base"] / run / "snapshots" / f"{pilot.short(bank)}-{kind}.zip")
        return snaps[k]

    def labs(judge, stage):
        out = {}
        for f in (base / judge).glob(f"*/{stage}/*.json"):
            run = f.parent.parent.name
            L = load(f)["labels"]
            for x in (L if isinstance(L, list) else [L]):
                out[(run, f.stem, x["id"])] = x
        return out

    items = []
    for stage, field, n in SPOT_LABELS:
        src = "answer" if stage == "answer_nugget" else stage
        g, c = labs("gemini", src), labs("claude", src)
        keys = sorted(k for k in g if k in c and not g[k].get("missing") and not c[k].get("missing"))
        if stage == "observations":  # one claim per item: the first claim both judges split alike
            keys = [k for k in keys if g[k]["claims"] and c[k]["claims"]]
        if stage == "answer_nugget":
            keys = [(k, nid) for k in keys for nid in g[k]["nuggets"] if g[k]["nuggets"].get(nid) and c[k]["nuggets"].get(nid)]
        for k in rng.sample(keys, n):
            if stage == "answer_nugget":
                k, nid = k
            run = k[0]
            if stage == "facts":
                did = k[2].rsplit("#", 1)[0]
                fact = next(x for x in snap(run, bank_of[did], "retained")["documents"][did] if x["id"] == k[2])
                doc = texts[(bank_of[did], did)]
                ex = audit.best_excerpt(doc, fact["text"], width=900)["text"]
                for q in (c[k].get("evidence") or "", g[k].get("evidence") or ""):  # centre on a judge's quote when it is verbatim
                    at = doc.find(q[:80]) if len(q) >= 20 else -1
                    if at >= 0:
                        ex = doc[max(0, at - 400):at + len(q) + 400]
                        break
                if field == "matches":
                    r = I["refs"][(bank_of[did], did)]
                    cand = sorted({m[0] for m in g[k]["matches"]} | {m[0] for m in c[k]["matches"]})
                    nid = cand[0] if cand else rng.choice(r["nuggets"])["id"]
                    gl = dict(map(tuple, g[k]["matches"])).get(nid, "none")
                    cl = dict(map(tuple, c[k]["matches"])).get(nid, "none")
                    items.append({"id": f"{k}|{nid}", "label": "facts.matches", "gemini": gl, "claude": cl,
                                  "text": f"FACT: {fact['text']}\n\nNUGGET: {nug[nid]['text']}",
                                  "ask": "Does the fact cover the nugget?", "options": ["full", "partial", "none"]})
                    continue
                gl, cl = g[k][field], c[k][field]
                ask, opts = {"support": ("Does the document (as of the fact's moment) say this?", ["supported", "contradicted", "unsupported"]),
                             "missed_change": ("Does the fact present as still holding/unresolved something THIS document later resolves?", ["yes", "no"]),
                             "in_mission": ("Is it project technical content (decision, cause, outcome, state, gotcha, identifier) rather than chatter or a remark about the document?", ["yes", "no"])}[field]
                items.append({"id": str(k), "label": f"facts.{field}", "gemini": gl, "claude": cl,
                              "text": f"FACT [{fact['date']}]: {fact['text']}\n\nDOCUMENT EXCERPT:\n{ex}", "ask": ask, "options": opts})
            elif stage == "observations":
                did = next(i for i in bank_of if pilot.safe_name(i) == k[1].rsplit("-", 1)[0])
                obs = {o["id"]: o for o in pilot.observations_for(snap(run, bank_of[did], "consolidated"), did)}
                o = obs[k[2]]
                gcl, ccl = g[k]["claims"][0], c[k]["claims"][0]
                facts = "\n".join(f"- {t}" for t in o["facts"])
                if field == "attribution":
                    items.append({"id": str(k), "label": "observations.attribution", "gemini": gcl["attribution"], "claude": ccl["attribution"],
                                  "text": f"CLAIM: {gcl['claim']}\n\nCITED FACTS:\n{facts}",
                                  "ask": "Do the cited facts support the claim?", "options": ["supported", "partly", "unsupported"]})
                else:
                    chg = pilot.changes_for(I["histories"], bank_of[did], set(o["documents"]) | {did})
                    gl = "yes" if any(x.get("outdated") == "yes" for x in g[k]["claims"]) else "no"
                    cl = "yes" if any(x.get("outdated") == "yes" for x in c[k]["claims"]) else "no"
                    items.append({"id": str(k), "label": "observations.outdated", "gemini": gl, "claude": cl,
                                  "text": f"OBSERVATION: {o['text']}\n\nKNOWN CHANGES:\n{labels.change_lines(chg)}",
                                  "ask": "Does it state an EARLIER state of a known change as current?", "options": ["yes", "no"]})
            elif stage == "nugget_recall":
                did = next(i for i in bank_of if pilot.safe_name(i) == k[1])
                obs = pilot.observations_for(snap(run, bank_of[did], "consolidated"), did)
                ranked = sorted(obs, key=lambda o: -len(set(o["text"].lower().split()) & set(nug[k[2]]["text"].lower().split())))[:4]
                items.append({"id": str(k), "label": "nugget_recall.present", "gemini": g[k]["present"], "claude": c[k]["present"],
                              "text": f"NUGGET: {nug[k[2]]['text']}\n\nCLOSEST OBSERVATIONS (of {len(obs)}):\n" + "\n".join(f"- {o['text']}" for o in ranked),
                              "ask": "Do the observations state the nugget (dates/hashes may be missing)?", "options": ["full", "partial", "absent"]})
            else:
                qid = k[1]
                ans = next(a for a in load(I["base"] / run / f"reflect-{pilot.short(I['questions'][qid]['bank'])}.json")["answers"] if a["id"] == qid)
                items.append({"id": f"{k}|{nid}", "label": "answer_nugget.present", "gemini": g[k]["nuggets"][nid], "claude": c[k]["nuggets"][nid],
                              "text": f"QUESTION: {I['questions'][qid]['question']}\n\nNUGGET: {nug[nid]['text']}\n\nANSWER:\n{ans['answer']}",
                              "ask": "Does the answer state the nugget (dates/hashes may be missing)?", "options": ["full", "partial", "absent"]})
    rng.shuffle(items)
    out = ctx.root.parent / "pilot-v1" / labels.RUBRIC_VERSION / "spot"
    save(out / "items.json", items)
    print(f"{len(items)} spot items -> {out / 'items.json'}")


SCORE_FACT_BATCH, SCORE_OBS_BATCH = 60, 25  # phase 5 batches: the frozen rubric's wording, fewer calls


def _source(ctx: Ctx, name: str | None, *, screen_mode: bool = False,
            allow_baseline_screen: bool = False) -> tuple[Path, Path, tuple[str, ...]]:
    """Where a configuration's outputs and labels live: the baseline (name None) or a challenger.

    Refuses `--screen` without `--challenger` unless `allow_baseline_screen=True`, and even then
    routes strictly to `baseline-v1/screen-v1/` (never mutating `baseline-v1/<run>`)."""
    if name is None:
        if screen_mode:
            if not allow_baseline_screen:
                raise SystemExit(
                    "--screen without --challenger is refused (never writes into baseline-v1/<run>); "
                    "pass --allow-baseline-screen after maintainer approval to use baseline-v1/screen-v1/."
                )
            bdir = ctx.root.parent / "baseline-v1" / screen.SCREEN_VERSION
            sdir = ctx.root.parent / "score-v1" / screen.SCREEN_VERSION / labels.RUBRIC_VERSION
            runs = tuple(r for r in PILOT_RUNS if (bdir / r).is_dir())
            return bdir, sdir, runs
        return ctx.root.parent / "baseline-v1", ctx.root.parent / "score-v1" / labels.RUBRIC_VERSION, PILOT_RUNS
    out = ctx.root.parent / "challengers" / name
    if screen_mode:
        out = out / screen.SCREEN_VERSION
    runs = tuple(r for r in PILOT_RUNS if (out / r).is_dir())
    return out, out / "score" / labels.RUBRIC_VERSION, runs


def _score_dir(ctx: Ctx) -> Path:
    return _source(ctx, None)[1]


def step_score(ctx: Ctx, name: str | None = None, *, screen_mode: bool = False,
               allow_baseline_screen: bool = False) -> None:
    """Claude labels every unit of a configuration's runs (the baseline by default, or challenger
    NAME) with the frozen rubric. Subscription calls only, no Gemini. Resumable."""
    assert labels.rubric_hash() == labels.FROZEN_RUBRIC
    base, sdir, runs = _source(ctx, name, screen_mode=screen_mode, allow_baseline_screen=allow_baseline_screen)
    _check_unmigrated_nugget_recall(sdir / "labels")
    jobs = pilot_jobs(ctx, full=True, fact_batch=SCORE_FACT_BATCH, obs_batch=SCORE_OBS_BATCH,
                      base=base, runs=runs, screen_mode=screen_mode)
    out = sdir / "labels" / "claude"
    judge = ctx.claude()
    todo = [j for j in jobs if not (out / f"{j['key']}.json").exists()]
    print(f"{len(jobs)} units, {len(todo)} to label", flush=True)
    done = [0]

    def one(j):
        try:
            labs = j["run"](judge)
        except JudgeError as e:
            print(f"  failed {j['key']}: {e}", flush=True)
            return
        save(out / f"{j['key']}.json", {"rubric": labels.rubric_hash(), "labels": labs})
        done[0] += 1
        print(f"  [{done[0]}/{len(todo)}] {j['key']}", flush=True)

    _parallel(one, todo, workers=3)
    failed = len(todo) - done[0]
    print(ctx.ledger.summary() + (f"; {failed} units failed (rerun to retry)" if failed else ""))
    if failed:
        sys.exit(1)


def unit_measures(ctx: Ctx, name: str | None = None, *, screen_mode: bool = False,
                  allow_baseline_screen: bool = False, include_answer_outdated: bool = False) -> dict:
    """{(run, stage, measure): {unit: value}} from a configuration's labels."""
    base, sdir, runs = _source(ctx, name, screen_mode=screen_mode, allow_baseline_screen=allow_baseline_screen)
    _check_unmigrated_nugget_recall(sdir / "labels")
    I = _pilot_inputs(ctx, full=True, base=base, screen_mode=screen_mode)
    lab = sdir / "labels" / "claude"
    safe_doc = {safe(i): (b, i) for (b, i) in I["docs"]}
    per: dict = {}

    def put(run, stage, unit, ms):
        for m, v in ms.items():
            per.setdefault((run, stage, m), {})[unit] = v

    for run in runs:
        facts: dict = {}
        for f in (lab / run / "facts").glob("*.json"):
            facts.setdefault(safe_doc[f.stem.rsplit("-", 1)[0]], []).extend(load(f)["labels"])
        for (b, d), ls in facts.items():
            put(run, "facts", d, measures.fact_measures(ls, I["refs"][(b, d)]["nuggets"]))
        obs = {x["id"]: x for f in (lab / run / "observations").glob("*.json") for x in load(f)["labels"]}
        if obs:
            snaps: dict = {}
            for b, d in I["sample"]["documents"]:
                if b not in snaps:
                    sp = I["base"] / run / "snapshots" / f"{pilot.short(b)}-consolidated.zip"
                    snaps[b] = pilot.snapshot(sp) if (not screen_mode or sp.exists()) else None
                if snaps[b] is None:
                    continue
                mine = [obs[o["id"]] for o in pilot.observations_for(snaps[b], d) if o["id"] in obs]
                if mine:
                    put(run, "observations", d, measures.observation_measures(mine))
        for f in (lab / run / "nugget_recall").glob("*.json"):
            put(run, "nugget_recall", safe_doc[f.stem][1], measures.nugget_recall_measures(load(f)["labels"]))
        for f in (base / run / "recall").glob("recall-*.json"):
            for row in load(f).get("results", []):
                gold = row.get("supporting_documents") or []
                # Failed queries (under ALLOW_FAILED=1) score as empty retrieval (miss = 0), never silently dropped.
                docs_f = [] if row.get("error") else (row.get("documents") or [])
                docs_o = [] if row.get("error") else (row.get("documents_with_observations") or [])
                put(run, "recall", row["id"], measures.recall_ir_measures(docs_f, gold))
                put(run, "recall", row["id"], measures.recall_ir_measures(docs_o, gold, prefix="obs_"))
        for f in (lab / run / "answer").glob("*.json"):
            a = load(f)["labels"]
            q = I["questions"].get(a["id"], {})
            ms = measures.answer_measures(a, unanswerable=q.get("type") == "unanswerable")
            if screen_mode or include_answer_outdated:  # Screen-only Reflect outdated-claim primary (DESIGN §1), keeping compare's Holm family unchanged.
                ms = {**ms, "outdated_claims": float(a.get("outdated") == "yes")}
            put(run, "answer", a["id"], ms)
        for f in (lab / run / "page").glob("*.json"):
            put(run, "page", f.stem, measures.page_measures(load(f)["labels"]))
    return per


def step_noise(ctx: Ctx) -> None:
    """Measures per document / question / page for each baseline run, and the run1-vs-run2 noise floor."""
    per = unit_measures(ctx)
    report = {}
    for (run, stage, m) in sorted(per):
        if run == "run1" and ("run2", stage, m) in per:
            report[f"{stage}.{m}"] = measures.noise_floor(per[(run, stage, m)], per[("run2", stage, m)])
    out = _score_dir(ctx)
    save(out / "noise.json", report)
    lines = [f"# Noise floor: baseline run1 vs run2 (rubric {labels.rubric_hash()}, Claude labels)", "",
             "| measure | n | run1 | run2 | diff | SD of diffs | p | detectable effect |", "|---|---|---|---|---|---|---|---|"]
    for k, r in report.items():
        if r.get("n", 0) >= 2:
            lines.append(f"| {k} | {r['n']} | {r['mean_run1']:.3f} | {r['mean_run2']:.3f} | {r['mean_diff']:+.3f} | {r['sd_diff']:.3f} | {r['p']:.2f} | {r['detectable_effect']:.3f} |")
    write_atomic(out / "noise.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def _load_conf_prices(conf_path: Path) -> tuple[dict[str, float] | None, str | None]:
    """Parse optional INPUT_USD / CACHED_USD / OUTPUT_USD overrides and MODEL from a `.conf` file.
    Strips leading `export ` and inline `# ...` comments; warns on bad floats without dropping MODEL."""
    if not conf_path.exists():
        return None, None
    vals: dict[str, float] = {}
    bad_price = False
    model: str | None = None
    for line in conf_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.split("#", 1)[0].strip().strip("'\"")
        if k == "MODEL" and v:
            model = v
        elif k in ("INPUT_USD", "CACHED_USD", "OUTPUT_USD") and v:
            try:
                vals[k] = float(v)
            except ValueError:
                print(f"warning: ignoring invalid {k}={v!r} in {conf_path}", file=sys.stderr)
                bad_price = True
    if not bad_price and "INPUT_USD" in vals and "OUTPUT_USD" in vals:
        return {"in": vals["INPUT_USD"], "cached": vals.get("CACHED_USD", vals["INPUT_USD"]), "out": vals["OUTPUT_USD"]}, model
    return None, model


def _load_traces(root: Path, runs: tuple[str, ...]) -> dict[str, tuple[list[dict], bool]]:
    """Collect archived `/llm-requests` trace summaries and error flags by stage across `runs`."""
    by_stage: dict[str, list[dict]] = {}
    errors: dict[str, bool] = {}
    for run in runs:
        tdir = root / run / "traces"
        if not tdir.is_dir():
            continue
        for f in sorted(tdir.glob("*.json")):
            data = load(f)
            stage = data.get("stage") or f.stem.split("-", 1)[0]
            by_stage.setdefault(stage, []).extend(data.get("summaries") or [])
            if data.get("error"):
                errors[stage] = True
    return {st: (by_stage[st], errors.get(st, False)) for st in by_stage}


def _snapshot_text_map(snap_path: Path) -> dict[str, set[str]]:
    """Map exact fact and observation texts from a consolidated snapshot back to their document_ids."""
    if not snap_path.exists():
        return {}
    snap = pilot.snapshot(snap_path)
    tmap: dict[str, set[str]] = {}
    for did, facts in snap["documents"].items():
        for f in facts:
            txt = (f.get("text") or "").strip()
            if txt:
                tmap.setdefault(txt, set()).add(did)
    for o in snap["observations"]:
        txt = (o.get("text") or "").strip()
        docs = {s["document_id"] for s in (o.get("sources") or []) if s.get("document_id")}
        if txt and docs:
            tmap.setdefault(txt, set()).update(docs)
    return tmap


def _failure_attribution(ctx: Ctx, name: str) -> dict[str, int]:
    """Count challenger reflect outcomes by attribution bucket, resolving v1.3.1 stripped tool
    results via consolidated snapshots when available."""
    base, sdir, runs = _source(ctx, name)
    baseline_root = _source(ctx, None)[0]
    lab = sdir / "labels" / "claude"
    qs = {q["id"]: q for q in load(ctx.root / "questions/confirmed.json")}
    counts = {"ok": 0, "retrieval": 0, "reasoning": 0, "unresolved": 0, "error": 0, "unanswerable_miss": 0, "unknown": 0}
    snap_cache: dict[tuple[str, str], dict[str, set[str]]] = {}
    for run in runs:
        ans_rows: dict[str, dict] = {}
        for f in (base / run).glob("reflect-*.json"):
            for a in load(f).get("answers", []):
                ans_rows[a["id"]] = a
        for f in (lab / run / "answer").glob("*.json"):
            answer_labels = load(f)["labels"]
            qid = answer_labels.get("id")
            q = qs.get(qid, {})
            if qid not in ans_rows:
                continue
            sb = pilot.short(q["bank"]) if q.get("bank") else ""
            tmap: dict[str, set[str]] = {}
            if sb:
                key = (run, sb)
                if key not in snap_cache:
                    cand = base / run / "snapshots" / f"{sb}-consolidated.zip"
                    if not cand.exists():
                        cand = baseline_root / run / "snapshots" / f"{sb}-consolidated.zip"
                    snap_cache[key] = _snapshot_text_map(cand)
                tmap = snap_cache[key]
            bucket = measures.answer_attribution(
                ans_rows[qid], answer_labels, q.get("supporting_documents") or [],
                unanswerable=q.get("type") == "unanswerable", text_to_docs=tmap,
            )
            counts[bucket] = counts.get(bucket, 0) + 1
    return counts


def step_compare(ctx: Ctx, name: str) -> None:
    """Challenger NAME vs the baseline, paired per unit and per run (the challenger's run1 was built
    on, or replayed like, baseline run1). Holm-corrected; the noise floor is shown beside each."""
    chal, base = unit_measures(ctx, name), unit_measures(ctx)
    chal_recall = {r for (r, s, _) in chal if s == "recall"}
    base_recall = {r for (r, s, _) in base if s == "recall"}
    missing_recall = sorted(chal_recall - base_recall)
    if missing_recall:
        b = missing_recall[0]
        raise SystemExit(
            f"baseline has no recall results for {missing_recall}; creating baseline recall data writes under "
            f"baseline-v1/{b}/recall/ (run for run1 and run2 after maintainer approval):\n"
            f"  ROLE=RECALL WORKER=false VOL=hindsight-v1-{b}-recall-db ./bench/up.sh none && "
            f"uv run python -u -m memdrift.build recall-only --base {b}"
        )
    qs = load(ctx.root / "questions/confirmed.json")
    clusters = {q["id"]: q["bank"] for q in qs}
    expected_recall = sum(1 for q in qs if q.get("supporting_documents"))
    noise = load(_score_dir(ctx) / "noise.json") if (_score_dir(ctx) / "noise.json").exists() else {}
    rows = measures.compare(base, chal, clusters=clusters)
    chal_root, out, chal_runs = _source(ctx, name)
    base_root = _source(ctx, None)[0]
    price_table = budget.load_prices(MEMDRIFT_HOME)
    base_costs = measures.trace_cost_by_stage(_load_traces(base_root, chal_runs), prices=price_table)
    conf_prices, conf_model = _load_conf_prices(chal_root / "challenger.conf")
    chal_costs = measures.trace_cost_by_stage(_load_traces(chal_root, chal_runs), prices=price_table,
                                              override=conf_prices, override_model=conf_model)
    primary_row = rows.get("answer.strict") or rows.get("recall.ndcg_at_10") or {}
    costs = measures.cost_comparison(
        base_costs, chal_costs,
        base_quality=primary_row.get("mean_run1"), chal_quality=primary_row.get("mean_run2"),
    ) if (base_costs or chal_costs) else {}
    attrib = _failure_attribution(ctx, name)
    save(out / "compare.json", {"schema_version": 2, "measures": rows, "costs": costs, "attribution": attrib})
    lines = [f"# {name} vs baseline (gpt-6.1-sol), rubric {labels.rubric_hash()}, Claude labels", "",
             "Paired per unit over the challenger's runs. diff = challenger - baseline. Holm-corrected p over primary measures.",
             "Lower is better for: " + ", ".join(sorted(measures.LOWER_IS_BETTER)) + ".", ""]
    if "recall.ndcg_at_10" in rows:
        n_runs = max(1, len(chal_recall))
        got_n = rows["recall.ndcg_at_10"]["n"]
        if got_n != expected_recall * n_runs:
            lines.append(f"**Warning:** paired recall n={got_n} (expected {expected_recall * n_runs} across {n_runs} run(s)).")
        trunc = sum(1 for r in chal_recall for f in (chal_root / r / "recall").glob("recall-*.json")
                    for row in load(f).get("results", []) if row.get("source_facts_truncated"))
        if trunc:
            lines.append(f"**Note:** {trunc} recall query(ies) reported `source_facts_truncated=true` in observation diagnostics.")
        if lines[-1]:
            lines.append("")
    lines += ["| measure | n | baseline | challenger | diff | p (Holm) | noise-floor detectable | verdict |",
              "|---|---|---|---|---|---|---|---|"]
    for k, r in rows.items():
        de = noise.get(k, {}).get("detectable_effect")
        p_str = f"raw {r['p']:.3f}" if r.get("p_holm") is None else f"{r['p_holm']:.3f}"
        n_str = str(r["n"]) if r.get("n_base") == r.get("n_chal") == r["n"] else f"{r['n']} ({r.get('n_base')}/{r.get('n_chal')})"
        verdict = r["verdict"]
        if "margin" in r:
            verdict = (f"{verdict} ({'ok' if r['within_margin'] else 'FAIL'} "
                       f"lo={r['lower']:+.3f} k={r['n_clusters']} > -{r['margin']:.2f})")
        lines.append(f"| {k} | {n_str} | {r['mean_run1']:.3f} | {r['mean_run2']:.3f} | {r['mean_diff']:+.3f} | {p_str} | "
                     f"{'' if de is None else f'{de:.3f}'} | {verdict} |")
    if costs:
        lines += ["", "## Token cost & latency (from /llm-requests traces, LLM calls only)", "",
                  "*Scope: `call_type=llm` (excludes embedding, rerank, and decision-model calls). One failed bank trace blanks that stage. "
                  "Quality/$ divides primary quality by reflect/shared-stage USD (reflect may include probe banks).*", ""]
        if not base_costs:
            lines += ["*Note: baseline has no archived `/llm-requests` traces (predates trace capture; replaying baseline is a paid run requiring an estimate and cap).*", ""]
        lines += ["| stage | calls (base/chal) | chal tokens (cached) | chal latency | base USD | chal USD | delta USD | quality/$ (base/chal) |",
                  "|---|---|---|---|---|---|---|---|"]
        for st, c in costs.items():
            label = f"total ({', '.join(c['shared_stages'])})" if st == "total" and c.get("shared_stages") else st
            base_usd = c["base_price_status"] if c["base_usd"] is None else f"${c['base_usd']:.4f}"
            chal_usd = c["chal_price_status"] if c["chal_usd"] is None else f"${c['chal_usd']:.4f}"
            delta_usd = "" if c["delta_usd"] is None else f"{c['delta_usd']:+.4f}"
            bq, cq = c.get("base_quality_per_dollar"), c.get("chal_quality_per_dollar")
            qpd_str = "" if (bq is None and cq is None) else f"{'—' if bq is None else f'{bq:.2f}'}/{'—' if cq is None else f'{cq:.2f}'}"
            lines.append(
                f"| {label} | {c['base_calls']}/{c['chal_calls']} | {c['chal_tokens']:,} ({c['chal_cached_tokens']:,}) | "
                f"{c['chal_duration_s']:.1f}s | {base_usd} | {chal_usd} | {delta_usd} | {qpd_str} |"
            )
    if any(attrib[k] for k in ("retrieval", "reasoning", "unresolved", "error", "unanswerable_miss", "unknown")):
        lines += ["", "## Failure attribution (retrieval vs. reasoning)", "",
                  "Rule: `retrieval` = all recalled items resolved and at least one supporting document was absent; "
                  "`reasoning` = all supporting documents reached the model (via `based_on` or snapshot-resolved `tool_calls`); "
                  "`unresolved` = some recalled items could not be mapped to a `document_id`; `error` = reflect call failed; "
                  "`unanswerable_miss` = failed to abstain on an unanswerable question; `unknown` = row predates `tool_calls` capture.", "",
                  f"- ok: {attrib['ok']}, retrieval: {attrib['retrieval']}, reasoning: {attrib['reasoning']}, "
                  f"unresolved: {attrib['unresolved']}, error: {attrib['error']}, "
                  f"unanswerable_miss: {attrib['unanswerable_miss']}, unknown: {attrib['unknown']}"]
    write_atomic(out / "compare.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def step_screen_check(ctx: Ctx, name: str) -> None:
    """Evaluate a challenger's `screen-v1` run against baseline (ADR 0003). Exits 3 on reject, 0 on proceed_to_full_corpus."""
    chal_root, out, runs = _source(ctx, name, screen_mode=True)
    if not runs:
        raise SystemExit(f"no {screen.SCREEN_VERSION} runs found for challenger {name!r} under {chal_root}")
    chal = unit_measures(ctx, name, screen_mode=True)
    is_replay_screen = any(s in ("facts", "observations", "nugget_recall") for (_, s, _) in chal)
    if is_replay_screen:
        base_dir, _, base_runs = _source(ctx, None, screen_mode=True, allow_baseline_screen=True)
        if not base_runs:
            raise SystemExit(
                f"MODE=all screen requires a subset baseline under {base_dir} so partial-bank outputs are "
                "not unfairly paired against the full-corpus baseline. Run a paid baseline screen only after "
                "maintainer approval (--screen --allow-baseline-screen)."
            )
        base = unit_measures(ctx, None, screen_mode=True, allow_baseline_screen=True)
    else:
        base = unit_measures(ctx, include_answer_outdated=True)
    failed_answers, failed_recall = 0, 0
    for run in runs:
        for f in (chal_root / run).glob("reflect-*.json"):
            failed_answers += sum(1 for a in load(f).get("answers", []) if a.get("error") or not (a.get("answer") or "").strip())
        for f in (chal_root / run / "recall").glob("recall-*.json"):
            failed_recall += sum(1 for r in load(f).get("results", []) if r.get("error"))
    qs = load(ctx.root / "questions/confirmed.json")
    clusters = {q["id"]: q["bank"] for q in qs}
    clusters.update({d["id"]: d["bank"] for d in documents(ctx)})
    try:
        res = screen.evaluate_screen(
            base, chal, failed_answers=failed_answers, failed_recall=failed_recall,
            allow_failed=os.environ.get("ALLOW_FAILED") == "1", clusters=clusters,
        )
    except ValueError as e:
        raise SystemExit(str(e))
    save(out / "screen.json", res)
    lines = [f"# {name} — {res['version']}: {res['decision']}", "", res["note"], ""]
    if res["reasons"]:
        lines += ["## Rejection reasons", *(f"- {r}" for r in res["reasons"]), ""]
    if res["measures"]:
        lines += ["| primary measure | n (clusters) | baseline | challenger | diff | margin | p (one-sided) | p (Holm) | rejected |",
                  "|---|---|---|---|---|---|---|---|---|"]
        for k, r in res["measures"].items():
            lines.append(
                f"| {k} | {r['n']} ({r['n_clusters']}) | {r['mean_base']:.3f} | {r['mean_chal']:.3f} | {r['mean_diff']:+.3f} | "
                f"{r['margin']:.2f} | {r['p_one_sided']:.3f} | {r['p_holm']:.3f} | {'YES' if r['rejected'] else 'no'} |"
            )
    write_atomic(out / "screen.md", "\n".join(lines) + "\n")
    print("\n".join(lines))
    if res["decision"] == "reject":
        sys.exit(3)


def step_reflect_only(ctx: Ctx, name: str, base: str, *, screen_mode: bool = False) -> None:
    """Isolated reflect run (DESIGN.md §9): a challenger answers every scored question on
    the baseline's finished banks (v1-BASE::*, pages included; probes are not scored, so not asked).
    The bench must already run the challenger on the reflect role over a copy of BASE's volume
    (challenge.sh does both). Banks run in parallel; a rerun asks again only failed answers."""
    live = load(ctx.root / "live.json")
    qs = load(ctx.root / "questions/confirmed.json")
    if screen_mode:
        sqs = set(_load_screen(ctx)["questions"])
        qs = [q for q in qs if q["id"] in sqs]
    r = replay.Replay(replay.Bench(), _source(ctx, name, screen_mode=screen_mode)[0] / base)

    def one(b):
        bqs = [dict(q) for q in qs if q["bank"] == b]
        if not bqs:
            return
        sb = replay.short(b)
        r.reflect(f"v1-{base}::{sb}", bqs, f"reflect-{sb}.json")
        print(f"  done {b}", flush=True)

    _parallel(one, sorted(live), workers=5)
    print(f"reflect-only {name} on {base} ({screen.SCREEN_VERSION if screen_mode else 'full-corpus'}) done")


def run_recall_bank(bench, out: Path, bank: str, target: str, snap: Path, expected_docs: int,
                    expected_obs: int, questions: list[dict], cfg: replay.RecallConfig) -> None:
    """Import `snap` into `target` unless documents + observations are already complete, verify
    counts after import, then run `Replay.recall` into `out / recall/recall-<short>.json`."""
    sb = replay.short(bank)
    have_docs = len(bench.documents(target))
    have_obs = (bench.stats(target).get("total_observations") or 0) if have_docs else 0
    if have_docs < expected_docs or (expected_obs and have_obs < expected_obs):
        if not snap.exists():
            raise SystemExit(f"missing consolidated snapshot {snap}")
        print(f"== import {snap.name} -> {target} (have {have_docs}/{expected_docs} docs, {have_obs}/{expected_obs} obs)", flush=True)
        bench.import_bank(snap, target)
        got_docs = len(bench.documents(target))
        got_obs = bench.stats(target).get("total_observations") or 0
        if got_docs < expected_docs or (expected_obs and got_obs < expected_obs):
            raise SystemExit(
                f"incomplete import into {target}: got {got_docs}/{expected_docs} docs, {got_obs}/{expected_obs} obs"
            )
    print(f"== recall {bank} -> {target} (budget={cfg.budget}, max_tokens={cfg.max_tokens}, hash={cfg.config_hash})", flush=True)
    replay.Replay(bench, out).recall(target, questions, f"recall/recall-{sb}.json", cfg)


def step_recall_only(ctx: Ctx, name: str | None, base: str, *, budget: str = "mid", max_tokens: int = 16000,
                     config_hash: str = "", screen_mode: bool = False, allow_baseline_screen: bool = False) -> None:
    """Isolated zero-LLM Recall stage (ADR 0002): verifies zero-LLM isolation on the running bench,
    imports each bank's archived consolidated snapshot from baseline `base` into a config-scoped
    bank, verifies document & observation counts, queries all scorable answerable questions, and
    enforces the failed-query gate (for both baseline and challengers)."""
    live = load(ctx.root / "live.json")
    docs = documents(ctx)
    qs = load(ctx.root / "questions/confirmed.json")
    if screen_mode:
        sqs = set(_load_screen(ctx)["recall_questions"])
        qs = [q for q in qs if q["id"] in sqs]
    snap_dir = _source(ctx, None)[0] / base / "snapshots"
    out = _source(ctx, name or None, screen_mode=screen_mode, allow_baseline_screen=allow_baseline_screen)[0] / base
    bench = replay.Bench()
    bench.verify_recall_isolation()
    cfg_hash = config_hash or bench.recall_env_hash(budget, max_tokens)
    cfg = replay.RecallConfig(budget=budget, max_tokens=max_tokens, config_hash=cfg_hash)
    for b in sorted(live):
        sb = replay.short(b)
        expected_docs = sum(1 for d in docs if d["bank"] == b)
        cons_file = _source(ctx, None)[0] / base / f"consolidate-{sb}.json"
        expected_obs = (load(cons_file).get("stats_after", {}).get("total_observations") or 0) if cons_file.exists() else 0
        target = f"v1-{base}-recall-{cfg_hash}::{sb}"
        run_recall_bank(bench, out, b, target, snap_dir / f"{sb}-consolidated.zip",
                        expected_docs, expected_obs, [dict(q) for q in qs if q["bank"] == b], cfg)
    failed = sum(1 for f in (out / "recall").glob("recall-*.json")
                 for row in load(f).get("results", []) if row.get("error"))
    if failed and not screen_mode and os.environ.get("ALLOW_FAILED") != "1":
        raise SystemExit(
            f"recall-only {name or 'baseline'} had {failed} failed query(ies); rerun to retry or set ALLOW_FAILED=1 to score failures as misses"
        )
    print(f"recall-only {name or 'baseline'} on {base} done -> {out / 'recall'} (failed={failed})")

# --------------------------------------------------------------------------------------- main

PAID = {"pilot": step_pilot, "pilot-v3": step_pilot_v3, "propose": step_propose, "reference": step_reference, "questions": step_questions, "probes": step_probes}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Build corpus v1 (see module docstring).")
    ap.add_argument("step")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--cap", type=float, default=None, help="USD cap for a paid step (required to run one)")
    ap.add_argument("--estimate", action="store_true", help="print the estimate for a paid step and stop")
    ap.add_argument("--pilot", type=int, default=0, help="reference only: run on N documents spread over the lengths")
    ap.add_argument("--run", default="pilot", help="replay only: run name (pilot, run1, run2)")
    ap.add_argument("--base", default="run2", help="reflect-only / recall-only: baseline run whose banks/snapshots are used")
    ap.add_argument("--recall-budget", default="mid", help="recall-only: recall budget (default mid)")
    ap.add_argument("--recall-max-tokens", type=int, default=16000, help="recall-only: recall max_tokens (default 16000)")
    ap.add_argument("--recall-config-hash", default="", help="recall-only: hash of bench/recall settings (default: computed from bench env)")
    ap.add_argument("--apply", action="store_true", help="migrate-nugget-recall: actually rename directories (default dry-run)")
    ap.add_argument("--screen", action="store_true", help="replay / reflect-only / recall-only / score: run on screen-v1 subset")
    ap.add_argument("--allow-baseline-screen", action="store_true",
                    help="explicit opt-in to read/write baseline-v1/screen-v1/ when --screen is used without --challenger")
    ap.add_argument("--challenger", default="", help="replay / reflect-only / recall-only / score / compare / screen-check: challenger name "
                                                     "(outputs under ../challengers/NAME)")
    ap.add_argument("--mode", default="reflect", help="screen-estimate: reflect or all")
    ap.add_argument("--thresholds", type=Path, default=None, help="pilot-v3: optional JSON file of per-label escalation thresholds")
    ap.add_argument("--banks", default="", help="replay only: comma-separated bank short names (default all)")
    a = ap.parse_args(argv)
    a.root.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(a.root, a.cap, a.step, a.pilot)
    s = a.step
    if s in PAID:
        est = estimate(ctx, s)
        print(f"{s}: estimate {est}")
        if a.estimate:
            return
        try:
            gate(est, a.cap)
        except BudgetGateError as e:
            sys.exit(str(e))
        if s == "pilot-v3":
            step_pilot_v3(ctx, thresholds_path=a.thresholds)
        else:
            PAID[s](ctx)
    elif s == "select":
        step_select(ctx)
    elif s == "mine":
        step_mine(ctx)
    elif s == "fetch":
        step_fetch(ctx)
    elif s.startswith("approve-"):
        step_approve(ctx, s.removeprefix("approve-"))
    elif s.startswith("confirm-"):
        step_confirm(ctx, s.removeprefix("confirm-"))
    elif s == "accept-review-changes":
        step_accept_review_changes(ctx)
    elif s == "review-probes":
        step_review_probes(ctx)
    elif s == "accept-review-probes":
        step_accept_review_probes(ctx)
    elif s == "review-changes":
        step_review_changes(ctx)
    elif s == "audit-nuggets":
        step_audit(ctx)
    elif s == "audit-judge":
        step_audit_judge(ctx)
    elif s == "review-questions":
        step_review_questions(ctx)
    elif s == "spot-check":
        step_spot_check(ctx)
    elif s == "freeze-live":
        step_freeze_live(ctx)
    elif s == "replay":
        if a.screen and not a.challenger and a.allow_baseline_screen:
            if baseline_is_subscription(MEMDRIFT_HOME):
                print("baseline providers are subscription-billed (openai-codex): no per-token estimate or cap needed")
            else:
                step_screen_estimate(ctx, "all", cap=a.cap)
        out = _source(ctx, a.challenger or None, screen_mode=a.screen, allow_baseline_screen=a.allow_baseline_screen)[0] if (a.challenger or a.screen) else None
        step_replay(ctx, a.run, [x for x in a.banks.split(",") if x], out, screen_mode=a.screen)
    elif s == "reflect-only":
        if a.screen and not a.challenger:
            raise SystemExit("reflect-only --screen requires --challenger")
        step_reflect_only(ctx, a.challenger, a.base, screen_mode=a.screen)
    elif s == "recall-only":
        step_recall_only(ctx, a.challenger or None, a.base, budget=a.recall_budget, max_tokens=a.recall_max_tokens,
                         config_hash=a.recall_config_hash, screen_mode=a.screen,
                         allow_baseline_screen=a.allow_baseline_screen)
    elif s == "screen-select":
        step_screen_select(ctx, apply=a.apply)
    elif s == "screen-estimate":
        step_screen_estimate(ctx, a.mode, challenger=a.challenger, cap=a.cap)
    elif s == "screen-check":
        step_screen_check(ctx, a.challenger)
    elif s == "migrate-nugget-recall":
        step_migrate_nugget_recall(ctx, apply=a.apply)
    elif s == "score":
        step_score(ctx, a.challenger or None, screen_mode=a.screen, allow_baseline_screen=a.allow_baseline_screen)
    elif s == "compare":
        step_compare(ctx, a.challenger)
    elif s == "noise":
        step_noise(ctx)
    elif s == "spot-labels":
        step_spot_labels(ctx)
    elif s == "spot-report":
        step_spot_report(ctx)
    elif s == "audit-report":
        step_audit_report(ctx)
    else:
        sys.exit(f"unknown step {s}")


if __name__ == "__main__":
    main()
