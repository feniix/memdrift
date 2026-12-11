"""Seam: replaying a corpus into a bench bank (DESIGN.md §9), against a fake bench."""

import json

from memdrift.replay import RecallConfig, Replay, retain_items, wait_idle

DOCS = [
    {"bank": "coding-agent::x", "id": "conversation:b", "date": "2026-11-02T10:00:00+00:00", "text": "second",
     "context": "coding agent session", "strategy": "conversation", "metadata": {"ref_id": "conversation:b"},
     "tags": ["source:chat"], "observation_scopes": "shared"},
    {"bank": "coding-agent::x", "id": "gitlog:x", "date": "2026-11-01T10:00:00+00:00", "text": "first",
     "context": "git history", "strategy": "", "metadata": {}, "tags": [], "observation_scopes": ""},
]


def test_retain_items_are_in_date_order_with_original_fields():
    items = retain_items(DOCS)
    assert [i["document_id"] for i in items] == ["gitlog:x", "conversation:b"]
    b = items[1]
    assert b == {"content": "second", "context": "coding agent session", "timestamp": "2026-11-02T10:00:00+00:00",
                 "metadata": {"ref_id": "conversation:b"}, "document_id": "conversation:b", "tags": ["source:chat"],
                 "observation_scopes": "shared", "strategy": "conversation"}
    assert "strategy" not in items[0] and "tags" not in items[0]  # empty fields are left to the bank's defaults


class FakeBench:
    def __init__(self):
        self.calls, self.docs, self.idle_after = [], set(), 0

    def create_bank(self, bank, config):
        self.calls.append(("create", bank, config.get("enable_auto_consolidation")))

    def documents(self, bank):
        return set(self.docs)

    def retain(self, bank, item):
        self.calls.append(("retain", item["document_id"]))
        self.docs.add(item["document_id"])
        return {"usage": {"input_tokens": 1}}

    def consolidate(self, bank):
        self.calls.append(("consolidate", bank))

    def stats(self, bank):
        return {"total_observations": 3, "pending_consolidation": 0}

    def busy(self, bank):
        return []

    def export_bank(self, bank, path):
        self.calls.append(("export", bank, path.name))
        path.write_text("zip")

    def import_bank(self, path, bank):
        self.calls.append(("import", path.name, bank))

    def create_page(self, bank, page):
        self.calls.append(("page", page["name"]))
        return "mm-" + page["name"]

    def page(self, bank, mid):
        return {"content": "page text", "last_refreshed_at": "now"}

    def refresh_page(self, bank, mid):
        self.calls.append(("refresh", mid))

    def reflect(self, bank, query, budget):
        self.calls.append(("reflect", query))
        return {"text": "answer", "based_on": {"memories": [{"type": "observation"}]}}

    def recall(self, bank, query, *, budget="mid", max_tokens=16000, types=None, include_source_facts=False):
        self.calls.append(("recall", query, tuple(types or ()), include_source_facts))
        if include_source_facts:
            return {
                "results": [
                    {"id": "o1", "type": "observation", "source_fact_ids": ["sf1"]},
                    {"id": "f1", "type": "world", "document_id": "d1"},
                ],
                "source_facts": {"sf1": {"document_id": "d2"}},
                "source_facts_truncated": True,
            }
        return {"results": [{"id": "f1", "type": "world", "document_id": "d1"}]}


def run(tmp_path, bench, **kw):
    r = Replay(bench, tmp_path / "out", sleep=lambda s: None, **kw)
    r.run_bank("coding-agent::x", "v1r1::x", DOCS, config={"enable_auto_consolidation": True},
               pages=[{"name": "Core concepts", "source_query": "q?", "tags": [], "trigger": {}}],
               questions=[{"id": "q1", "kind": "gold", "type": "identifier", "question": "Which commit?"}])
    return r


def test_stages_run_in_order_with_snapshots_and_auto_consolidation_off(tmp_path):
    bench = FakeBench()
    run(tmp_path, bench)
    kinds = [c[0] for c in bench.calls]
    assert kinds == ["create", "retain", "retain", "export", "consolidate", "export", "page", "reflect"]
    assert bench.calls[0] == ("create", "v1r1::x", False)
    assert [c[2] for c in bench.calls if c[0] == "export"] == ["x-retained.zip", "x-consolidated.zip"]
    out = tmp_path / "out"
    assert json.loads((out / "retain-x.json").read_text())["docs"][0]["document_id"] == "gitlog:x"
    assert json.loads((out / "pages-x.json").read_text())["pages"][0]["content"] == "page text"
    qa = json.loads((out / "reflect-x.json").read_text())["answers"][0]
    assert qa["id"] == "q1" and qa["answer"] == "answer" and qa["source_types"] == ["observation"]


def test_a_rerun_resumes_and_skips_finished_stages(tmp_path):
    bench = FakeBench()
    run(tmp_path, bench)
    bench.calls.clear()
    run(tmp_path, bench)
    assert bench.calls == []  # every stage's output exists: nothing is redone


def test_an_interrupted_retain_continues_after_the_last_document(tmp_path):
    bench = FakeBench()
    bench.docs.add("gitlog:x")  # retained before the interruption
    run(tmp_path, bench)
    assert [c[1] for c in bench.calls if c[0] == "retain"] == ["conversation:b"]


def test_wait_idle_needs_quiet_polls_in_a_row():
    seq = iter([["consolidation"], [], ["consolidation"], [], []])
    polls = []

    class B:
        def stats(self, bank):
            return {"pending_consolidation": 0}

        def busy(self, bank):
            polls.append(1)
            return next(seq)

    wait_idle(B(), "b", sleep=lambda s: None, quiet_polls=2)
    assert len(polls) == 5


def test_a_rerun_of_reflect_retries_only_the_answers_that_failed(tmp_path):
    class Flaky(FakeBench):
        fail = {"Q2?"}

        def reflect(self, bank, query, budget):
            if query in self.fail:
                raise RuntimeError("429 rate limited")
            return super().reflect(bank, query, budget)

    bench = Flaky()
    r = Replay(bench, tmp_path / "out", sleep=lambda s: None)
    qs = [{"id": f"q{i}", "question": f"Q{i}?"} for i in (1, 2, 3)]
    r.reflect("b", qs, "reflect-b.json")
    assert [a["error"] for a in json.loads((tmp_path / "out" / "reflect-b.json").read_text())["answers"]] == [None, "429 rate limited", None]
    bench.fail, bench.calls = set(), []
    r.reflect("b", qs, "reflect-b.json")
    assert bench.calls == [("reflect", "Q2?")]
    ans = json.loads((tmp_path / "out" / "reflect-b.json").read_text())["answers"]
    assert [a["id"] for a in ans] == ["q1", "q2", "q3"] and all(a["error"] is None for a in ans)


def test_reflect_keeps_the_answers_given_before_an_interruption(tmp_path):
    class Dies(FakeBench):
        def reflect(self, bank, query, budget):
            if query == "Q3?":
                raise KeyboardInterrupt  # the run is stopped mid-bank
            return super().reflect(bank, query, budget)

    r = Replay(Dies(), tmp_path / "out", sleep=lambda s: None)
    qs = [{"id": f"q{i}", "question": f"Q{i}?"} for i in (1, 2, 3)]
    try:
        r.reflect("b", qs, "reflect-b.json")
    except KeyboardInterrupt:
        pass
    bench = FakeBench()
    Replay(bench, tmp_path / "out", sleep=lambda s: None).reflect("b", qs, "reflect-b.json")
    assert bench.calls == [("reflect", "Q3?")]


def test_recall_skips_unanswerables_records_facts_and_observations_and_resumes(tmp_path):
    class FlakyRecall(FakeBench):
        fail = {"Q2?"}

        def recall(self, bank, query, **kw):
            if query in self.fail:
                raise RuntimeError("503 unavailable")
            return super().recall(bank, query, **kw)

    bench = FlakyRecall()
    r = Replay(bench, tmp_path / "out", sleep=lambda s: None)
    qs = [
        {"id": "q1", "kind": "gold", "type": "identifier", "question": "Q1?", "supporting_documents": ["d1"]},
        {"id": "q2", "kind": "gold", "type": "multi-doc", "question": "Q2?", "supporting_documents": ["d1", "d2"]},
        {"id": "q3", "kind": "gold", "type": "unanswerable", "question": "Q3?", "supporting_documents": []},
    ]
    r.recall("b", qs, "recall/recall-b.json", RecallConfig(budget="mid", max_tokens=16000))
    saved = json.loads((tmp_path / "out" / "recall/recall-b.json").read_text())
    assert saved["skipped_unanswerable"] == 1
    assert [row["id"] for row in saved["results"]] == ["q1", "q2"]
    assert saved["results"][0]["documents"] == ["d1"]
    assert saved["results"][0]["documents_with_observations"] == ["d2", "d1"]
    assert saved["results"][0]["source_facts_truncated"] is True
    assert saved["results"][1]["error"] == "503 unavailable"

    bench.fail, bench.calls = set(), []
    r.recall("b", qs, "recall/recall-b.json", RecallConfig(budget="mid", max_tokens=16000))
    assert [c[1] for c in bench.calls] == ["Q2?", "Q2?"]
    resumed = json.loads((tmp_path / "out" / "recall/recall-b.json").read_text())
    assert all(row["error"] is None for row in resumed["results"])

    # Changing config_hash or budget must invalidate the cached results and re-query everything.
    bench.calls = []
    r.recall("b", qs, "recall/recall-b.json", RecallConfig(budget="mid", max_tokens=16000, config_hash="newhash"))
    assert [c[1] for c in bench.calls] == ["Q1?", "Q1?", "Q2?", "Q2?"]


def test_run_recall_bank_imports_and_verifies_doc_and_observation_counts(tmp_path):
    import pytest
    from memdrift.build import run_recall_bank

    class ImportBench(FakeBench):
        def __init__(self, post_docs, post_obs):
            super().__init__()
            self.post_docs, self.post_obs = post_docs, post_obs
            self.obs_count = 0

        def import_bank(self, path, bank):
            super().import_bank(path, bank)
            self.docs = set(self.post_docs)
            self.obs_count = self.post_obs

        def stats(self, bank):
            return {"total_observations": self.obs_count, "pending_consolidation": 0}

    snap = tmp_path / "x-consolidated.zip"
    snap.write_text("zip")
    qs = [{"id": "q1", "question": "Q1?", "supporting_documents": ["d1"]}]
    cfg = RecallConfig(budget="mid", max_tokens=16000, config_hash="abc12345")

    # Incomplete import (missing observations) must fail loudly.
    bad = ImportBench(["d1", "d2"], post_obs=1)
    with pytest.raises(SystemExit, match="incomplete import"):
        run_recall_bank(bad, tmp_path / "out1", "coding-agent::x", "v1-run2-recall-abc12345::x", snap, 2, 3, qs, cfg)

    # Complete import succeeds, and a second call skips re-importing.
    good = ImportBench(["d1", "d2"], post_obs=3)
    run_recall_bank(good, tmp_path / "out2", "coding-agent::x", "v1-run2-recall-abc12345::x", snap, 2, 3, qs, cfg)
    assert any(c[0] == "import" for c in good.calls)
    good.calls.clear()
    run_recall_bank(good, tmp_path / "out2", "coding-agent::x", "v1-run2-recall-abc12345::x", snap, 2, 3, qs, cfg)
    assert not any(c[0] == "import" for c in good.calls)


def test_unmigrated_nugget_recall_guard_and_dry_run_migration(tmp_path):
    import pytest
    from memdrift.build import _check_unmigrated_nugget_recall, step_migrate_nugget_recall

    legacy = tmp_path / "score-v1" / "stage-labels-v2" / "labels" / "claude" / "run1" / "recall"
    legacy.mkdir(parents=True)
    (legacy / "doc1.json").write_text("{}")

    with pytest.raises(SystemExit, match="migrate-nugget-recall"):
        _check_unmigrated_nugget_recall(tmp_path / "score-v1" / "stage-labels-v2" / "labels")

    # Guard must still fail even if a partial nugget_recall/ directory also exists beside recall/.
    (legacy.parent / "nugget_recall").mkdir()
    with pytest.raises(SystemExit, match="migrate-nugget-recall"):
        _check_unmigrated_nugget_recall(tmp_path / "score-v1" / "stage-labels-v2" / "labels")
    (legacy.parent / "nugget_recall").rmdir()

    class FakeCtx:
        root = tmp_path / "corpus-v1"

    step_migrate_nugget_recall(FakeCtx(), apply=False)
    assert legacy.exists()  # dry-run does not mutate
    step_migrate_nugget_recall(FakeCtx(), apply=True)
    assert not legacy.exists() and (legacy.parent / "nugget_recall" / "doc1.json").exists()
    _check_unmigrated_nugget_recall(tmp_path / "score-v1" / "stage-labels-v2" / "labels")


def test_archive_traces_excludes_embed_rerank_and_records_fetch_errors(tmp_path):
    class TraceBench(FakeBench):
        fail_traces = False

        def llm_requests(self, bank, *, start_date=None, end_date=None, operation=None, call_type="llm", page=500):
            if self.fail_traces:
                raise RuntimeError("GET /llm-requests: HTTP 404")
            return [
                {"id": "t1", "operation": "retain", "scope": "retain", "model": "gemini-4-neon", "status": "success",
                 "input_tokens": 1000, "cached_tokens": 200, "output_tokens": 150, "thoughts_tokens": 0,
                 "duration_ms": 500, "input": [{"role": "user", "content": "big prompt"}], "output": {"facts": [1]}, "error": None},
                {"id": "t2", "operation": "retain", "scope": "retain", "model": "gemini-4-neon", "status": "error",
                 "input_tokens": 500, "cached_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0,
                 "duration_ms": 200, "input": [{"role": "user", "content": "failed prompt"}], "output": None, "error": "timeout"},
                # Embedding and rerank scopes must be filtered out of LLM totals and payloads.
                {"id": "t3", "operation": "retain", "scope": "embedding_retain", "model": "local-embed", "status": "success",
                 "input_tokens": 800, "cached_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0,
                 "duration_ms": 50, "input": "embed", "output": None, "error": None},
                {"id": "t4", "operation": "reflect", "scope": "rerank", "model": "ms-marco", "status": "success",
                 "input_tokens": 300, "cached_tokens": 0, "output_tokens": 0, "thoughts_tokens": 0,
                 "duration_ms": 20, "input": "rerank", "output": None, "error": None},
            ]

    bench = TraceBench()
    r = Replay(bench, tmp_path / "out", sleep=lambda s: None)
    r.archive_traces("v1::x", "retain", "x", "2026-12-10T00:00:00Z", "2026-12-10T01:00:00Z", operation="retain")
    ret = json.loads((tmp_path / "out" / "traces/retain-x.json").read_text())
    assert ret["totals"]["calls"] == 2 and ret["totals"]["errors"] == 1
    assert ret["totals"]["input_tokens"] == 1500 and ret["totals"]["cached_tokens"] == 200
    assert [p["id"] for p in ret["payloads"]] == ["t2"]  # only failed retain call keeps payload; embed/rerank excluded

    # For reflect, every LLM call keeps its full payload; a second call deduplicates by id.
    r.archive_traces("v1::x", "reflect", "x", "2026-12-10T00:00:00Z", "2026-12-10T01:00:00Z", operation="reflect")
    r.archive_traces("v1::x", "reflect", "x", "2026-12-10T00:00:00Z", "2026-12-10T01:00:00Z", operation="reflect")
    ref = json.loads((tmp_path / "out" / "traces/reflect-x.json").read_text())
    assert ref["totals"]["calls"] == 2
    assert [p["id"] for p in ref["payloads"]] == ["t1", "t2"]

    # Failed trace fetch (e.g., HTTP 404) records error and totals=None, never fake $0.
    bench.fail_traces = True
    r.archive_traces("v1::x", "refresh", "x", "2026-12-10T00:00:00Z", "2026-12-10T01:00:00Z")
    err_rec = json.loads((tmp_path / "out" / "traces/refresh-x.json").read_text())
    assert err_rec["error"] and err_rec["totals"] is None and err_rec["summaries"] == []


def test_resumed_reflect_uses_earliest_kept_answer_started_for_trace_window(tmp_path):
    windows = []

    class WindowBench(FakeBench):
        def llm_requests(self, bank, *, start_date=None, end_date=None, operation=None, call_type="llm", page=500):
            windows.append((start_date, end_date))
            return []

    out = tmp_path / "out"
    out.mkdir()
    # Pre-seed a partial reflect file with an earlier kept answer.
    (out / "reflect-b.json.partial").write_text(json.dumps({
        "bank": "b", "budget": "low",
        "answers": [{"id": "q1", "question": "Q1?", "started": "2026-12-01T10:00:00+00:00",
                     "ended": "2026-12-01T10:00:05+00:00", "answer": "a1", "error": None}],
    }))
    r = Replay(WindowBench(), out, sleep=lambda s: None)
    r.reflect("b", [{"id": "q1", "question": "Q1?"}, {"id": "q2", "question": "Q2?"}], "reflect-b.json")
    assert windows and windows[0][0] == "2026-12-01T10:00:00+00:00"


def test_consolidation_includes_consolidation_dedup_and_retries_failed_traces_without_failing_stage(tmp_path):
    class ConsBench(FakeBench):
        fail_traces = True

        def llm_requests(self, bank, *, start_date=None, end_date=None, operation=None, call_type="llm", page=500):
            if self.fail_traces:
                raise RuntimeError("HTTP 503")
            return [
                {"id": "c1", "operation": "consolidation", "scope": "consolidation", "model": "gemini-4-neon",
                 "status": "success", "input_tokens": 1000, "cached_tokens": 0, "output_tokens": 100, "duration_ms": 200},
                {"id": "c2", "operation": "consolidation_dedup", "scope": "consolidation_dedup", "model": "gemini-4-neon",
                 "status": "success", "input_tokens": 500, "cached_tokens": 0, "output_tokens": 50, "duration_ms": 100},
                {"id": "other", "operation": "reflect", "scope": "reflect", "model": "gemini-4-neon",
                 "status": "success", "input_tokens": 9999, "cached_tokens": 0, "output_tokens": 999, "duration_ms": 999},
            ]

    bench = ConsBench()
    out = tmp_path / "out"
    r = Replay(bench, out, sleep=lambda s: None)
    # First run: trace fetch fails, yet consolidate still saves cleanly and does not raise.
    r.consolidate("v1::x", "consolidate-x.json")
    assert (out / "consolidate-x.json").exists()
    assert json.loads((out / "traces/consolidation-x.json").read_text())["error"]

    # Corrupt trace file must not fail a rerun either; once trace endpoint recovers, rerun re-archives both consolidation & consolidation_dedup.
    (out / "traces/consolidation-x.json").write_text("{corrupt json")
    bench.fail_traces = False
    bench.calls.clear()
    r.consolidate("v1::x", "consolidate-x.json")
    assert bench.calls == []  # consolidation itself was NOT re-run
    rec = json.loads((out / "traces/consolidation-x.json").read_text())
    assert rec["error"] is None and rec["totals"]["calls"] == 2
    assert {s["operation"] for s in rec["summaries"]} == {"consolidation", "consolidation_dedup"}
