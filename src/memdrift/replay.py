"""Replaying a corpus into bench banks: the baseline runs of DESIGN.md §9 and isolated Recall (ADR 0002).

One bank at a time, on the throwaway `hindsight-bench` container (never production):
1. create the bank with production's config, auto-consolidation off;
2. retain every document in original date order, with its original timestamp and fields;
3. snapshot the bank (the facts: input for isolated consolidation runs);
4. consolidate and wait until idle, then snapshot again (input for isolated recall/refresh/reflect runs);
5. create production's pages and wait for their refresh;
6. reflect every question and query.
Isolated zero-LLM Recall (`Replay.recall`) imports consolidated snapshots under
`HINDSIGHT_API_LLM_PROVIDER=none` and queries every answerable question.

Every stage writes its output under `out/`, and a rerun skips stages whose output exists; an
interrupted retain continues after the last document the bank already holds. Retain runs with
auto-consolidation off so the facts snapshot exists, as in the 1.3.1 rig (bench/fu.py);
consolidation then processes all facts in one pass rather than after each document.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime
from pathlib import Path

from .budget import is_non_llm_trace

ITEM_FIELDS = ("context", "metadata", "tags", "observation_scopes", "strategy")
# Config keys that change what a replay produces: a bank created without them is not production's.
VITAL_CONFIG = ("retain_", "consolidation_", "observations_", "enable_", "reflect_", "mental_model_", "entit")
RECALL_ROLES = ("RETAIN", "CONSOLIDATION", "REFLECT", "MENTAL_MODEL_REFRESH")
TRACE_SUMMARY_FIELDS = (
    "id", "operation", "scope", "provider", "model", "status", "started_at", "ended_at",
    "duration_ms", "input_tokens", "cached_tokens", "output_tokens", "thoughts_tokens", "total_tokens", "error",
)


def summarize_trace(entry: dict) -> dict:
    """Per-call summary metrics archived for every stage (DESIGN 2026-12-10 §2)."""
    return {k: entry.get(k) for k in TRACE_SUMMARY_FIELDS}


def _is_failed_or_empty(entry: dict) -> bool:
    if entry.get("status") not in (None, "success") or entry.get("error"):
        return True
    return entry.get("output_tokens") == 0 or entry.get("output") in (None, "", {}, [])


def keep_full_payload(stage: str, entry: dict) -> bool:
    """Keep full prompt/output payloads for reflect, refresh, and failed/empty retain or consolidation calls."""
    if is_non_llm_trace(entry):
        return False
    if stage in ("reflect", "refresh"):
        return True
    return _is_failed_or_empty(entry)


def _earliest_iso(timestamps: list[str]) -> str:
    return min(timestamps, key=datetime.fromisoformat)


def _latest_iso(timestamps: list[str]) -> str:
    return max(timestamps, key=datetime.fromisoformat)


@dataclass(frozen=True)
class RecallConfig:
    """Parameters governing an isolated Recall stage run (ADR 0002)."""
    budget: str = "mid"
    max_tokens: int = 16000
    config_hash: str = ""


def collapse_documents(results: list[dict], source_facts: dict[str, dict] | None = None, *,
                       include_observations: bool = False) -> list[str]:
    """Unique document_ids in best-rank order. Facts map 1:1; observations (when enabled) expand to
    all of their source facts' document_ids at the observation's rank (ADR 0002)."""
    seen: set[str] = set()
    ranked: list[str] = []
    sf = source_facts or {}
    for item in results:
        ftype = item.get("type") or item.get("fact_type") or ""
        if ftype == "observation":
            if not include_observations:
                continue
            for fid in item.get("source_fact_ids") or []:
                did = (sf.get(fid) or {}).get("document_id")
                if did and did not in seen:
                    seen.add(did)
                    ranked.append(did)
        else:
            did = item.get("document_id")
            if did and did not in seen:
                seen.add(did)
                ranked.append(did)
    return ranked


def now() -> str:
    return datetime.now().astimezone().isoformat()


def retain_items(docs: list[dict]) -> list[dict]:
    """Retain requests for `docs`, oldest first. Empty fields are left out so the bank's defaults apply."""
    out = []
    for d in sorted(docs, key=lambda d: (d["date"], d["id"])):
        item = {"content": d["text"], "timestamp": d["date"], "document_id": d["id"]}
        item.update({k: d[k] for k in ITEM_FIELDS if d.get(k)})
        out.append(item)
    return out


def wait_idle(bench, bank: str, sleep=time.sleep, poll: float = 15, quiet_polls: int = 2, log=None) -> dict:
    """Wait until nothing is pending or processing and nothing awaits consolidation, `quiet_polls` polls in a row."""
    quiet = 0
    while True:
        s, busy = bench.stats(bank), bench.busy(bank)
        if log:
            log(f"  {datetime.now():%H:%M:%S} busy={busy} pending_consolidation={s.get('pending_consolidation')} "
                f"observations={s.get('total_observations')}")
        quiet = quiet + 1 if not busy and not s.get("pending_consolidation") else 0
        if quiet >= quiet_polls:
            return s
        sleep(poll)


def probe_questions(probes: list[dict]) -> list[dict]:
    return [{"id": p["id"], "kind": "probe", "type": f"{p['explicitness']}/{p['changes']}/{p['distance']}",
             "question": f"What is the current state of the {p['subject']}?"} for p in probes]


def short(bank: str) -> str:
    return bank.split("::")[-1]


class Replay:
    def __init__(self, bench, out: Path, sleep=time.sleep, log=print, reflect_budget: str = "low"):
        self.bench, self.out, self.sleep, self.log, self.budget = bench, Path(out), sleep, log, reflect_budget
        (self.out / "snapshots").mkdir(parents=True, exist_ok=True)

    def _done(self, name: str) -> bool:
        return (self.out / name).exists()

    def _save(self, name: str, record: dict) -> None:
        tmp = self.out / (name + ".tmp")
        tmp.write_text(json.dumps(record, indent=1, ensure_ascii=False))
        tmp.replace(self.out / name)

    def run_bank(self, source: str, bank: str, docs: list[dict], config: dict, pages: list[dict],
                 questions: list[dict]) -> None:
        tag = short(bank)
        if not self._done(f"retain-{tag}.json"):
            self.bench.create_bank(bank, {**config, "enable_auto_consolidation": False})
            self.retain(bank, retain_items(docs), f"retain-{tag}.json", source)
        else:
            self._retry_errored_trace(bank, "retain", tag, f"retain-{tag}.json", operation="retain")
        self.snapshot(bank, f"{tag}-retained.zip")
        self.consolidate(bank, f"consolidate-{tag}.json")
        self.snapshot(bank, f"{tag}-consolidated.zip")
        self.pages(bank, pages, f"pages-{tag}.json")
        self.reflect(bank, questions, f"reflect-{tag}.json")

    def run_probes(self, source: str, bank: str, consolidated: Path, probes: list[dict], context: dict) -> None:
        """Probes land on a copy of the source bank after consolidation, as a new session would in
        production; each probe is then asked for its subject's current state."""
        tag = short(bank)
        if not self._done(f"retain-{tag}.json"):
            self.bench.import_bank(consolidated, bank)
            self.bench.create_bank(bank, {"enable_auto_consolidation": False})
            docs = [{**context, **p} for p in probes]
            self.retain(bank, retain_items(docs), f"retain-{tag}.json", source)
        self.consolidate(bank, f"consolidate-{tag}.json")
        self.snapshot(bank, f"{tag}-consolidated.zip")
        self.reflect(bank, probe_questions(probes), f"reflect-{tag}.json")

    def retain(self, bank: str, items: list[dict], name: str, source: str) -> None:
        have, rows, started = self.bench.documents(bank), [], now()
        for n, item in enumerate(items, 1):
            if item["document_id"] in have:
                continue
            t0, s0 = time.monotonic(), now()
            try:
                resp, err = self.bench.retain(bank, item), None
            except RuntimeError as e:
                resp, err = {}, str(e)[:300]
            rows.append({"document_id": item["document_id"], "chars": len(item["content"]), "strategy": item.get("strategy"),
                         "started": s0, "ended": now(), "seconds": round(time.monotonic() - t0, 2), "error": err,
                         "usage": resp.get("usage")})
            self.log(f"[{n}/{len(items)}] {item['document_id'][:48]:48s} {rows[-1]['chars']:8d} chars "
                     f"{rows[-1]['seconds']:7.1f}s {err or ''}")
        ended = now()
        failed = [r["document_id"] for r in rows if r["error"]]
        if failed:  # no output file: the next run retries exactly these documents
            self.archive_traces(bank, "retain", short(bank), started, ended, operation="retain")
            raise RuntimeError(f"retain failed for {len(failed)} documents in {bank}: {failed[:5]}")
        self._save(name, {"bank": bank, "source": source, "started": started, "ended": ended,
                          "stats": self.bench.stats(bank), "docs": rows})
        self.archive_traces(bank, "retain", short(bank), started, ended, operation="retain")

    def snapshot(self, bank: str, name: str) -> None:
        path = self.out / "snapshots" / name
        if not path.exists():
            self.bench.export_bank(bank, path)

    def consolidate(self, bank: str, name: str) -> None:
        if self._done(name):
            self._retry_errored_trace(bank, "consolidation", short(bank), name, operation_prefix="consolidation")
            return
        before, started, t0 = self.bench.stats(bank), now(), time.monotonic()
        self.bench.consolidate(bank)
        self.sleep(5)
        after = wait_idle(self.bench, bank, sleep=self.sleep, log=self.log)
        ended = now()
        self._save(name, {"bank": bank, "started": started, "ended": ended, "seconds": round(time.monotonic() - t0, 1),
                          "stats_before": before, "stats_after": after})
        # Fetch without operation= filter and keep prefix "consolidation" so `consolidation_dedup` calls are included.
        self.archive_traces(bank, "consolidation", short(bank), started, ended, operation_prefix="consolidation")

    def pages(self, bank: str, pages: list[dict], name: str) -> None:
        if self._done(name):
            self._retry_errored_trace(bank, "refresh", short(bank), name)
            return
        started, results = now(), []
        for p in pages:
            t0, s0 = time.monotonic(), now()
            mid = self.bench.create_page(bank, p)
            self.sleep(3)
            wait_idle(self.bench, bank, sleep=self.sleep, poll=10, quiet_polls=1)
            got = self.bench.page(bank, mid)
            if not got.get("content"):  # the creation-time refresh left it empty: ask once more
                self.bench.refresh_page(bank, mid)
                self.sleep(5)
                wait_idle(self.bench, bank, sleep=self.sleep, poll=10, quiet_polls=1)
                got = self.bench.page(bank, mid)
            results.append({"name": p["name"], "id": mid, "question": p["source_query"], "started": s0, "ended": now(),
                            "seconds": round(time.monotonic() - t0, 1), "content": got.get("content"),
                            "last_refreshed_at": got.get("last_refreshed_at")})
            self.log(f"  page {p['name'][:50]:50s} {results[-1]['seconds']:6.1f}s {len(got.get('content') or '')} chars")
        ended = now()
        self._save(name, {"bank": bank, "started": started, "ended": ended, "pages": results})
        self.archive_traces(bank, "refresh", short(bank), started, ended)

    def reflect(self, bank: str, questions: list[dict], name: str) -> None:
        """Answers every question; a rerun asks again only the questions whose answer failed."""
        kept, partial = {}, name + ".partial"
        for f in (name, partial):
            if self._done(f):
                kept.update({a["id"]: a for a in json.loads((self.out / f).read_text())["answers"] if not a.get("error")})
        if self._done(name) and all(q["id"] in kept for q in questions):
            self._retry_errored_trace(bank, "reflect", short(bank), name, operation="reflect")
            return
        kept_starts = [a["started"] for a in kept.values() if a.get("started")]
        started = _earliest_iso(kept_starts + [now()])
        rows = []
        for n, q in enumerate(questions, 1):
            if q["id"] in kept:
                rows.append(kept[q["id"]])
                continue
            t0, s0 = time.monotonic(), now()
            try:
                r, err = self.bench.reflect(bank, q["question"], self.budget), None
            except RuntimeError as e:
                r, err = {}, str(e)[:300]
            based = r.get("based_on") or {}
            tool_calls = ((r.get("trace") or {}).get("tool_calls") or []) if isinstance(r.get("trace"), dict) else []
            rows.append({"id": q["id"], "kind": q.get("kind"), "type": q.get("type"), "question": q["question"],
                         "started": s0, "ended": now(), "seconds": round(time.monotonic() - t0, 2), "answer": r.get("text"),
                         "error": err, "based_on": based, "tool_calls": tool_calls,
                         "source_types": sorted({s.get("type") or s.get("fact_type") or k for k, v in based.items()
                                                 if isinstance(v, list) for s in v if isinstance(s, dict)})})
            self.log(f"[{n}/{len(questions)}] {q['id']} {rows[-1]['seconds']:6.1f}s {err or ''}")
            self._save(partial, {"bank": bank, "budget": self.budget, "answers": rows})
        ended = now()
        self._save(name, {"bank": bank, "budget": self.budget, "started": started, "ended": ended, "answers": rows})
        (self.out / partial).unlink(missing_ok=True)
        self.archive_traces(bank, "reflect", short(bank), started, ended, operation="reflect")

    def _trace_path(self, stage: str, tag: str) -> Path:
        return self.out / "traces" / f"{stage}-{tag}.json"

    def _retry_errored_trace(self, bank: str, stage: str, tag: str, output_file: str, *,
                             operation: str | None = None, operation_prefix: str | None = None) -> None:
        """Re-archive traces on rerun when a previous trace fetch failed for a finished stage."""
        tpath = self._trace_path(stage, tag)
        if not tpath.exists():
            return
        try:
            errored = bool(json.loads(tpath.read_text()).get("error"))
        except Exception:
            errored = True
        if not errored:
            return
        try:
            rec = json.loads((self.out / output_file).read_text())
        except Exception:
            return
        started, ended = rec.get("started"), rec.get("ended")
        if not (started and ended) and rec.get("answers"):
            starts = [a["started"] for a in rec["answers"] if a.get("started")]
            ends = [a["ended"] for a in rec["answers"] if a.get("ended")]
            if starts and ends:
                started, ended = _earliest_iso(starts), _latest_iso(ends)
        if started and ended:
            self.archive_traces(bank, stage, tag, started, ended, operation=operation,
                                operation_prefix=operation_prefix)

    def archive_traces(self, bank: str, stage: str, tag: str, start_date: str, end_date: str, *,
                       operation: str | None = None, operation_prefix: str | None = None) -> None:
        """Archive `/llm-requests` LLM trace summaries (all stages) and full payloads (reflect,
        refresh, and failed/empty retain or consolidation calls) under `out/traces/`.
        Never raises: trace archiving must not fail or cause a paid stage to rerun."""
        if not hasattr(self.bench, "llm_requests"):
            return
        try:
            tdir = self.out / "traces"
            tdir.mkdir(parents=True, exist_ok=True)
            path = self._trace_path(stage, tag)
            try:
                existing = json.loads(path.read_text()) if path.exists() else {"summaries": [], "payloads": []}
                if not isinstance(existing, dict):
                    existing = {"summaries": [], "payloads": []}
            except Exception:
                existing = {"summaries": [], "payloads": []}
            try:
                entries = self.bench.llm_requests(bank, start_date=start_date, end_date=end_date,
                                                  operation=operation, call_type="llm")
                err = None
            except Exception as e:
                entries, err = [], str(e)[:300]
            seen = {s["id"] for s in existing.get("summaries", []) if isinstance(s, dict) and s.get("id")}
            summaries = list(existing.get("summaries") or [])
            payloads = list(existing.get("payloads") or [])
            for entry in entries:
                if is_non_llm_trace(entry):
                    continue
                if operation_prefix and not str(entry.get("operation") or "").startswith(operation_prefix):
                    continue
                eid = entry.get("id")
                if eid and eid in seen:
                    continue
                if eid:
                    seen.add(eid)
                summaries.append(summarize_trace(entry))
                if keep_full_payload(stage, entry):
                    payloads.append({
                        "id": eid, "operation": entry.get("operation"), "scope": entry.get("scope"),
                        "status": entry.get("status"), "error": entry.get("error"),
                        "input": entry.get("input"), "output": entry.get("output"),
                    })
            totals = None if err and not summaries else {
                "calls": len(summaries),
                "errors": sum(1 for s in summaries if s.get("status") not in (None, "success") or s.get("error")),
                "input_tokens": sum(int(s.get("input_tokens") or 0) for s in summaries),
                "cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in summaries),
                "output_tokens": sum(int(s.get("output_tokens") or 0) for s in summaries),
                "thoughts_tokens": sum(int(s.get("thoughts_tokens") or 0) for s in summaries),
                "duration_ms": sum(int(s.get("duration_ms") or 0) for s in summaries),
            }
            self._save(f"traces/{stage}-{tag}.json", {
                "bank": bank, "stage": stage, "start_date": start_date, "end_date": end_date,
                "error": err, "totals": totals, "summaries": summaries, "payloads": payloads,
            })
        except Exception as e:
            self.log(f"warning: trace archiving failed for {stage}-{tag}: {e}")

    def recall(self, bank: str, questions: list[dict], name: str, cfg: RecallConfig | None = None) -> None:
        """Isolated zero-LLM Recall stage (ADR 0002): queries every answerable question with
        supporting_documents (skipping unanswerables), recording facts-only and observation-expanded
        document rankings. Resumes from `.partial` only when budget, max_tokens and config_hash match."""
        cfg = cfg or RecallConfig()
        scorable = [q for q in questions if q.get("supporting_documents")]
        skipped = len(questions) - len(scorable)
        out_path = self.out / name
        out_path.parent.mkdir(parents=True, exist_ok=True)
        meta = {"bank": bank, "budget": cfg.budget, "max_tokens": cfg.max_tokens, "config_hash": cfg.config_hash}
        kept, partial = {}, name + ".partial"
        for f in (name, partial):
            if self._done(f):
                prev = json.loads((self.out / f).read_text())
                if all(prev.get(k) == v for k, v in meta.items()):
                    kept.update({r["id"]: r for r in prev["results"] if not r.get("error")})
        if self._done(name) and all(q["id"] in kept for q in scorable):
            prev = json.loads((self.out / name).read_text())
            if all(prev.get(k) == v for k, v in meta.items()):
                return
        rows = []
        for n, q in enumerate(scorable, 1):
            if q["id"] in kept:
                rows.append(kept[q["id"]])
                continue
            t0, s0 = time.monotonic(), now()
            try:
                facts_resp = self.bench.recall(bank, q["question"], budget=cfg.budget, max_tokens=cfg.max_tokens,
                                               types=["world", "experience"])
                obs_resp = self.bench.recall(bank, q["question"], budget=cfg.budget, max_tokens=cfg.max_tokens,
                                             types=["world", "experience", "observation"], include_source_facts=True)
                err = None
            except RuntimeError as e:
                facts_resp, obs_resp, err = {}, {}, str(e)[:300]
            docs_facts = collapse_documents(facts_resp.get("results") or [])
            docs_obs = collapse_documents(obs_resp.get("results") or [], obs_resp.get("source_facts"),
                                          include_observations=True)
            rows.append({
                "id": q["id"], "kind": q.get("kind"), "type": q.get("type"), "question": q["question"],
                "supporting_documents": list(q.get("supporting_documents") or []),
                "started": s0, "ended": now(), "seconds": round(time.monotonic() - t0, 3),
                "documents": docs_facts, "documents_with_observations": docs_obs,
                "source_facts_truncated": bool(obs_resp.get("source_facts_truncated", False)),
                "error": err,
            })
            self.log(f"[{n}/{len(scorable)}] {q['id']} {rows[-1]['seconds']:6.3f}s docs={len(docs_facts)} {err or ''}")
            self._save(partial, {**meta, "skipped_unanswerable": skipped, "results": rows})
        self._save(name, {**meta, "skipped_unanswerable": skipped, "results": rows})
        (self.out / partial).unlink(missing_ok=True)


class Bench:
    """The bench container's HTTP API plus `hindsight-admin` export/import through docker."""

    def __init__(self, base: str = "http://localhost:18888", container: str = "hindsight-bench"):
        self.base, self.container = base, container

    def _call(self, method: str, path: str, body: dict | None = None, timeout: float = 1800) -> dict:
        req = urllib.request.Request(self.base + path, method=method, headers={"Content-Type": "application/json"},
                                     data=None if body is None else json.dumps(body).encode())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{method} {path}: HTTP {e.code}: {e.read()[:500]!r}") from None
        except (urllib.error.URLError, TimeoutError) as e:
            raise RuntimeError(f"{method} {path}: {e}") from None

    @staticmethod
    def _bank(bank: str) -> str:
        return "/v1/default/banks/" + urllib.parse.quote(bank, safe="")

    def create_bank(self, bank: str, config: dict) -> None:
        self._call("PUT", self._bank(bank), {})
        self._call("PATCH", self._bank(bank) + "/config", {"updates": config})
        got = self._call("GET", self._bank(bank) + "/config")
        got = got.get("config", got)
        wrong = [k for k, v in config.items() if got.get(k) != v]
        vital = [k for k in wrong if k.startswith(VITAL_CONFIG)]
        if vital:
            raise RuntimeError(f"config copy incomplete for {bank}: {vital[:10]}")
        if wrong:
            print(f"  {bank}: config keys not taken as sent (not retain/consolidation/reflect): {wrong[:10]}")

    def documents(self, bank: str) -> set[str]:
        ids, offset = set(), 0
        while True:
            try:
                d = self._call("GET", self._bank(bank) + f"/documents?limit=500&offset={offset}", timeout=120)
            except RuntimeError as e:
                if "HTTP 404" in str(e):
                    return ids
                raise
            items = d.get("items", [])
            ids |= {i["id"] for i in items}
            offset += len(items)
            if not items or offset >= d.get("total", 0):
                return ids

    def retain(self, bank: str, item: dict) -> dict:
        return self._call("POST", self._bank(bank) + "/memories", {"items": [item], "async": False}, timeout=3600)

    def consolidate(self, bank: str) -> None:
        self._call("POST", self._bank(bank) + "/consolidate", {})

    def stats(self, bank: str) -> dict:
        return self._call("GET", self._bank(bank) + "/stats", timeout=60)

    def busy(self, bank: str) -> list[str]:
        d = self._call("GET", self._bank(bank) + "/operations?limit=100", timeout=60)
        ops = d.get("operations", d if isinstance(d, list) else [])
        return [o.get("task_type") for o in ops if o.get("status") in ("pending", "queued", "processing", "running")]

    def _docker(self, *args: str) -> None:
        r = subprocess.run(["docker", *args], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"docker {' '.join(args[:3])}: {r.stderr.strip()[:300]}")

    def export_bank(self, bank: str, path: Path) -> None:
        tmp = f"/tmp/{path.name}"
        self._docker("exec", self.container, "hindsight-admin", "export-bank", "-b", bank, "-o", tmp)
        self._docker("cp", f"{self.container}:{tmp}", str(path))
        self._docker("exec", self.container, "rm", "-f", tmp)

    def import_bank(self, path: Path, bank: str) -> None:
        tmp = f"/tmp/{path.name}"
        self._docker("cp", str(path), f"{self.container}:{tmp}")
        self._docker("exec", self.container, "hindsight-admin", "import-bank", "-a", tmp, "--target-bank", bank)

    def create_page(self, bank: str, page: dict) -> str:
        # Refreshed once, by the replay: no refresh after consolidation and no cron refreshes mid-run.
        trigger = {**(page.get("trigger") or {}), "refresh_after_consolidation": False, "refresh_cron": None,
                   "full_refresh_cron": None}
        body = {"name": page["name"], "source_query": page["source_query"], "tags": page.get("tags") or [], "trigger": trigger}
        if page.get("max_tokens"):
            body["max_tokens"] = page["max_tokens"]
        mm = self._call("POST", self._bank(bank) + "/mental-models", body)
        mid = mm.get("id") or (mm.get("mental_model") or {}).get("id") or mm.get("mental_model_id")
        if not mid:
            raise RuntimeError(f"no page id in {str(mm)[:200]}")
        return mid

    def page(self, bank: str, mid: str) -> dict:
        return self._call("GET", self._bank(bank) + f"/mental-models/{mid}")

    def refresh_page(self, bank: str, mid: str) -> None:
        self._call("POST", self._bank(bank) + f"/mental-models/{mid}/refresh", {})

    def reflect(self, bank: str, query: str, budget: str = "low") -> dict:
        return self._call("POST", self._bank(bank) + "/reflect",
                          {"query": query, "budget": budget, "include": {"facts": {}, "tool_calls": {}}}, timeout=600)

    def recall(self, bank: str, query: str, *, budget: str = "mid", max_tokens: int = 16000,
               types: list[str] | None = None, include_source_facts: bool = False) -> dict:
        include: dict = {"entities": None}
        if include_source_facts:
            include["source_facts"] = {"max_tokens": -1}
        body: dict = {"query": query, "budget": budget, "max_tokens": max_tokens, "include": include}
        if types is not None:
            body["types"] = types
        return self._call("POST", self._bank(bank) + "/memories/recall", body, timeout=180)

    def llm_requests(self, bank: str, *, start_date: str | None = None, end_date: str | None = None,
                     operation: str | None = None, call_type: str | None = "llm", page: int = 500) -> list[dict]:
        """Fetch all traced LLM requests for `bank` in `[start_date, end_date)` via `/llm-requests`."""
        items: list[dict] = []
        offset = 0
        while True:
            params: dict[str, str | int] = {"limit": page, "offset": offset}
            if start_date:
                params["start_date"] = start_date
            if end_date:
                params["end_date"] = end_date
            if operation:
                params["operation"] = operation
            if call_type:
                params["call_type"] = call_type
            qs = urllib.parse.urlencode(params)
            d = self._call("GET", f"{self._bank(bank)}/llm-requests?{qs}", timeout=120)
            got = d.get("items") or []
            items.extend(got)
            offset += len(got)
            total = d.get("total")
            if not got or (total is not None and offset >= total) or (total is None and len(got) < page):
                return items

    def _docker_out(self, *args: str) -> str:
        r = subprocess.run(["docker", *args], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"docker {' '.join(args[:3])}: {r.stderr.strip()[:300]}")
        return r.stdout

    def container_env(self) -> dict[str, str]:
        """Effective HINDSIGHT_API_* environment inside the running bench container."""
        out = self._docker_out("exec", self.container, "env")
        env = {}
        for line in out.splitlines():
            if line.startswith("HINDSIGHT_API_") and "=" in line:
                k, v = line.split("=", 1)
                env[k] = v
        return env

    def verify_recall_isolation(self, expected_volume: str | None = None) -> dict[str, str]:
        """Confirm the running bench container is zero-LLM (global + all per-role providers = none)
        and mounted on `expected_volume` when given, before importing snapshots."""
        env = self.container_env()
        required = ["HINDSIGHT_API_LLM_PROVIDER", *(f"HINDSIGHT_API_{r}_LLM_PROVIDER" for r in RECALL_ROLES)]
        bad = {k: env.get(k) for k in required if env.get(k) != "none"}
        if bad:
            raise RuntimeError(f"{self.container} is not isolated for zero-LLM recall: {bad}")
        if expected_volume:
            mounts = self._docker_out("inspect", "-f", "{{range .Mounts}}{{.Name}} {{end}}", self.container).split()
            if expected_volume not in mounts:
                raise RuntimeError(f"{self.container} is mounted on {mounts}, expected volume {expected_volume}")
        return env

    def recall_env_hash(self, budget: str = "mid", max_tokens: int = 16000) -> str:
        """Hash of the bench's effective embedder/reranker/recall env + query budget."""
        env = self.container_env()
        relevant = sorted(
            f"{k}={v}" for k, v in env.items()
            if k.startswith(("HINDSIGHT_API_EMBEDDINGS_", "HINDSIGHT_API_RERANKER_", "HINDSIGHT_API_RECALL_"))
        )
        payload = f"{budget}\n{max_tokens}\n" + "\n".join(relevant)
        return hashlib.sha256(payload.encode()).hexdigest()[:8]
