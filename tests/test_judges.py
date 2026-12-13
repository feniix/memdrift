"""Judge clients, cache and ledger, with fake transports (no network, no spend)."""

import io
import json
import subprocess
import time
import urllib.error

import pytest

from memdrift.budget import BudgetStop, Ledger, estimate, gemini_cost
from memdrift.cache import Cache
from memdrift.judges import ClaudeJudge, GeminiJudge, JevJudge, JudgeError, TYPESAFE_URL, to_gemini_schema

SCHEMA = {
    "type": "object",
    "properties": {
        "rationale": {"type": "string"},
        "support": {"type": "string", "enum": ["supported", "contradicted", "unsupported"]},
        "quotes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["rationale", "support", "quotes"],
    "additionalProperties": False,
}
USAGE = {"promptTokenCount": 20_000, "candidatesTokenCount": 500, "thoughtsTokenCount": 1_500}


def gemini_response(answer: dict) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": "thinking", "thought": True}, {"text": json.dumps(answer)}]}}],
            "usageMetadata": USAGE, "modelVersion": "gemini-4-neon-001"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    return Cache(tmp_path / "cache"), Ledger(tmp_path / "ledger.jsonl", cap_usd=1.0, on_cap=lambda s, c: None)


def test_schema_conversion():
    g = to_gemini_schema(SCHEMA)
    assert g["type"] == "OBJECT" and g["properties"]["quotes"]["items"]["type"] == "STRING"
    assert "additionalProperties" not in g
    with pytest.raises(ValueError):
        to_gemini_schema({"type": "integer", "enum": [0, 1, 2]})


def test_gemini_call_caches_and_records_cost(env):
    cache, ledger = env
    calls = []

    def post(url, body, headers, timeout):
        calls.append((url, body, headers))
        return gemini_response({"rationale": "r", "support": "supported", "quotes": ["q"]})

    judge = GeminiJudge(cache, ledger, post=post, sleep=lambda s: None)
    first = judge.call("prompt", SCHEMA, rubric="rubric-v1")
    again = judge.call("prompt", SCHEMA, rubric="rubric-v1")
    assert first["json"]["support"] == "supported" and not first["cached"] and again["cached"]
    assert len(calls) == 1
    url, body, headers = calls[0]
    assert "gemini-4-neon:generateContent" in url
    assert body["generationConfig"]["responseSchema"]["type"] == "OBJECT"
    assert headers["x-goog-api-key"] == "test-key"
    assert ledger.spent == pytest.approx(gemini_cost("gemini-4-neon", USAGE))
    # A new rubric is a cache miss.
    judge.call("prompt", SCHEMA, rubric="rubric-v2")
    assert len(calls) == 2


def test_gemini_retries_transient_errors_but_not_bad_requests(env):
    cache, ledger = env
    attempts = {"n": 0}

    def flaky(url, body, headers, timeout):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise urllib.error.HTTPError(url, 503, "busy", {}, io.BytesIO(b"busy"))
        return gemini_response({"rationale": "r", "support": "unsupported", "quotes": []})

    assert GeminiJudge(cache, ledger, post=flaky, sleep=lambda s: None).call("p", SCHEMA, "r")["json"]["support"] == "unsupported"

    def bad(url, body, headers, timeout):
        raise urllib.error.HTTPError(url, 400, "bad", {}, io.BytesIO(b"enum must be string"))

    with pytest.raises(JudgeError, match="HTTP 400"):
        GeminiJudge(cache, ledger, post=bad, sleep=lambda s: None).call("other", SCHEMA, "r")


def test_ledger_asks_at_the_cap_and_persists(tmp_path):
    asked = []
    ledger = Ledger(tmp_path / "l.jsonl", cap_usd=0.10, on_cap=lambda spent, cap: asked.append((spent, cap)) or 1.0)
    ledger.record_gemini("gemini-4-neon", USAGE)  # $0.09
    ledger.reserve(0.05)  # would cross $0.10 -> asks, maintainer raises the cap to $1
    assert asked and ledger.cap == 1.0
    stop = Ledger(tmp_path / "l.jsonl", cap_usd=0.10, on_cap=lambda s, c: None)
    assert stop.spent == pytest.approx(gemini_cost("gemini-4-neon", USAGE))  # resumed from disk
    with pytest.raises(BudgetStop):
        stop.reserve(0.05)


def test_estimate():
    e = estimate("gemini-4-neon", calls=100, avg_in=20_000, avg_out=2_000, claude_calls=10)
    assert e.usd == pytest.approx(100 * (0.06 + 0.03))
    assert "100 Gemini calls" in str(e) and "10 Claude calls" in str(e)


def test_claude_judge_isolated_invocation(env):
    cache, ledger = env
    seen = {}

    def run(args, stdin, env_, cwd, timeout):
        seen.update(args=args, stdin=stdin, env=env_, cwd=cwd)
        out = {"type": "result", "is_error": False, "result": "",
               "structured_output": {"rationale": "r", "support": "contradicted", "quotes": ["x"]},
               "total_cost_usd": 0.21, "usage": {"input_tokens": 10}}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    judge = ClaudeJudge(cache, ledger, run=run, sleep=lambda s: None)
    rec = judge.call("the prompt", SCHEMA, rubric="r1")
    assert rec["json"]["support"] == "contradicted"
    args = seen["args"]
    assert args[:2] == ["claude", "-p"] and "--no-session-persistence" in args and "--strict-mcp-config" in args
    assert args[args.index("--tools") + 1] == ""
    assert json.loads(args[args.index("--settings") + 1]) == {"disableAllHooks": True}
    assert json.loads(args[args.index("--json-schema") + 1]) == SCHEMA
    assert seen["stdin"] == "the prompt"  # prompt on stdin, never on the command line
    assert seen["env"]["HINDSIGHT_DISABLED"] == "true"
    assert "project-c" not in seen["cwd"]
    assert ledger.claude_calls == 1 and ledger.spent == 0.0  # subscription: counted, not charged
    assert judge.call("the prompt", SCHEMA, rubric="r1")["cached"]


def test_claude_judge_falls_back_to_result_text_and_reports_errors(env):
    cache, ledger = env

    def text_only(args, stdin, env_, cwd, timeout):
        out = {"is_error": False, "result": json.dumps({"rationale": "r", "support": "supported", "quotes": []})}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    assert ClaudeJudge(cache, ledger, run=text_only, sleep=lambda s: None).call("p", SCHEMA, "r")["json"]["support"] == "supported"

    def failing(args, stdin, env_, cwd, timeout):
        return subprocess.CompletedProcess(args, 1, "", "usage limit reached")

    with pytest.raises(JudgeError, match="usage limit"):
        ClaudeJudge(cache, ledger, run=failing, sleep=lambda s: None).call("q", SCHEMA, "r")


def test_ledger_counts_calls_still_in_flight(tmp_path):
    # Parallel workers each reserve before any of them has recorded spend: the cap must hold.
    ledger = Ledger(tmp_path / "l.jsonl", cap_usd=0.10, on_cap=lambda s, c: None)
    ledger.reserve(0.04)
    ledger.reserve(0.04)
    with pytest.raises(BudgetStop):
        ledger.reserve(0.04)  # 0.08 in flight + 0.04 would cross $0.10
    ledger.release(0.04)
    ledger.reserve(0.01)


def test_reservation_is_at_least_the_dearest_call_seen(tmp_path):
    # An expectation set too low must not let a run cross its cap: reserve the worst seen so far.
    ledger = Ledger(tmp_path / "l.jsonl", cap_usd=0.30, on_cap=lambda s, c: None)
    ledger.record_gemini("gemini-4-neon", USAGE)  # $0.09
    ledger.reserve(0.01)  # reserves $0.09, not $0.01
    ledger.reserve(0.01)
    with pytest.raises(BudgetStop):
        ledger.reserve(0.01)


def test_gemini_judge_releases_its_reservation(env):
    cache, ledger = env
    GeminiJudge(cache, ledger, post=lambda *a: gemini_response({"x": 1}), sleep=lambda s: None).call("p", SCHEMA, "r")
    assert ledger.pending == pytest.approx(0.0)


def test_claude_sessions_at_once_are_limited(env, monkeypatch):
    # Many threads may call the judge, but only `limit` claude processes run at the same time.
    import threading
    from concurrent.futures import ThreadPoolExecutor
    cache, ledger = env
    monkeypatch.setenv("HSCORE_CLAUDE_CONCURRENCY", "2")
    now, peak, lock = [0], [0], threading.Lock()

    def run(args, stdin, env_, cwd, timeout):
        with lock:
            now[0] += 1
            peak[0] = max(peak[0], now[0])
        time.sleep(0.05)
        with lock:
            now[0] -= 1
        out = {"is_error": False, "structured_output": {"x": 1}}
        return subprocess.CompletedProcess(args, 0, json.dumps(out), "")

    judge = ClaudeJudge(cache, ledger, run=run, sleep=lambda s: None)
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: judge.call(f"p{i}", SCHEMA, "r"), range(8)))
    assert peak[0] == 2


def test_jev_judge_defaults_to_typesafe_caches_and_records_jev_ledger(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    cache = Cache(tmp_path / "cache")
    ledger = Ledger(tmp_path / "ledger.jsonl", cap_usd=0.05, on_cap=lambda s, c: None)
    calls = []

    def post(url, body, headers, timeout):
        calls.append((url, body, headers))
        return {"model": "jev-latest", "answers": {"ok": {"type": "noul", "noul": 0.97}},
                "usage": {"input_tokens": 1000, "output_tokens": 8}}

    judge = JevJudge(cache, ledger, post=post, sleep=lambda s: None)
    qs = {"ok": {"type": "noul", "instructions": "is it ok?"}}
    r1 = judge.classify({"x": 1}, qs, rubric="stage-labels-v3:test")
    r2 = judge.classify({"x": 1}, qs, rubric="stage-labels-v3:test")
    assert not r1["cached"] and r2["cached"] and len(calls) == 1
    assert calls[0][0] == TYPESAFE_URL and calls[0][1]["model"] == "jev-latest"
    assert calls[0][2]["Authorization"] == "Bearer ts-key"
    assert ledger.jev_calls == 1 and ledger.spent > 0
    # Cached rerun succeeds even with NO API key set!
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    r3 = judge.classify({"x": 1}, qs, rubric="stage-labels-v3:test")
    assert r3["cached"] and r3["answers"]["ok"]["noul"] == 0.97

    # Reopening the ledger reloads jev spend.
    reloaded = Ledger(tmp_path / "ledger.jsonl", cap_usd=0.05, on_cap=lambda s, c: None)
    assert reloaded.jev_calls == 1 and abs(reloaded.spent - ledger.spent) < 1e-12


def test_jev_judge_never_auto_falls_back_to_openrouter_and_enforces_cap(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-key")
    cache = Cache(tmp_path / "cache")
    ledger = Ledger(tmp_path / "ledger.jsonl", cap_usd=0.05, on_cap=lambda s, c: None)
    urls = []

    def post(url, body, headers, timeout):
        urls.append((url, body["model"], headers["Authorization"]))
        return {"model": "typesafe/jev-latest", "answers": {"ok": {"type": "noul", "noul": 0.9}},
                "usage": {"input_tokens": 500, "output_tokens": 4}}

    # Default provider="typesafe" MUST fail when TYPESAFE_API_KEY is missing, even if OPENROUTER_API_KEY is set!
    with pytest.raises(JudgeError, match="TYPESAFE_API_KEY"):
        JevJudge(cache, ledger, post=post, sleep=lambda s: None).classify({"x": 2}, {"ok": {"type": "noul"}}, rubric="v3")
    assert urls == []

    # Explicit opt-in provider="openrouter" with explicit base_url works.
    or_judge = JevJudge(cache, ledger, provider="openrouter", base_url="https://example.test/v1/systemone",
                        post=post, sleep=lambda s: None)
    or_judge.classify({"x": 2}, {"ok": {"type": "noul"}}, rubric="v3")
    assert urls == [("https://example.test/v1/systemone", "typesafe/jev-latest", "Bearer or-key")]

    # Tight cap raises BudgetStop before calling post.
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")
    tight = Ledger(tmp_path / "tight.jsonl", cap_usd=0.0, on_cap=lambda s, c: None)
    with pytest.raises(BudgetStop):
        JevJudge(Cache(tmp_path / "c2"), tight, post=post, sleep=lambda s: None).classify({"x": 3}, {"ok": {"type": "noul"}}, "v3")


def test_jev_judge_validates_nested_answers_and_does_not_cache_malformed_replies(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")
    cache = Cache(tmp_path / "cache")
    ledger = Ledger(tmp_path / "ledger.jsonl", cap_usd=0.50, on_cap=lambda s, c: None)
    bad_replies = iter([
        {"model": "jev-latest", "answers": {"ok": {"type": "noul", "noul": 1.5}}, "usage": {"input_tokens": 10}},
        {"model": "jev-latest", "answers": {"ok": {"type": "choice", "choice": "bogus", "confidence": 0.9}}, "usage": {"input_tokens": 10}},
    ])

    def bad_post(url, body, headers, timeout):
        return next(bad_replies)

    j1 = JevJudge(cache, ledger, tries=1, post=bad_post, sleep=lambda s: None)
    with pytest.raises(JudgeError, match="invalid noul"):
        j1.classify({"x": 1}, {"ok": {"type": "noul"}}, "v3")
    assert cache.get(j1.key({"x": 1}, {"ok": {"type": "noul"}}, "v3")) is None  # malformed reply never cached

    with pytest.raises(JudgeError, match="invalid choice"):
        j1.classify({"x": 2}, {"ok": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}, "v3")
    assert cache.get(j1.key({"x": 2}, {"ok": {"type": "choice", "criteria": {"a": "A", "b": "B"}}}, "v3")) is None


def test_jev_judge_bounds_large_request_before_send_and_bills_conservatively_when_usage_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-key")
    # 60k chars -> ~30k estimated tokens -> ~$0.00126 at $0.042/1M -> exceeds $0.001 cap BEFORE sending!
    called = []

    def post(url, body, headers, timeout):
        called.append(1)
        return {"model": "jev-latest", "answers": {"ok": {"type": "noul", "noul": 0.9}}}  # missing usage!

    tight = Ledger(tmp_path / "tight.jsonl", cap_usd=0.001, on_cap=lambda s, c: None)
    with pytest.raises(BudgetStop):
        JevJudge(Cache(tmp_path / "c1"), tight, post=post, sleep=lambda s: None).classify(
            {"big": "a" * 60_000}, {"ok": {"type": "noul"}}, "v3"
        )
    assert called == []  # blocked BEFORE sending

    # With sufficient cap, missing `usage` in reply still bills conservatively (> 0, never $0).
    ok_ledger = Ledger(tmp_path / "ok.jsonl", cap_usd=0.10, on_cap=lambda s, c: None)
    rec = JevJudge(Cache(tmp_path / "c2"), ok_ledger, post=post, sleep=lambda s: None).classify(
        {"text": "hello world" * 100}, {"ok": {"type": "noul"}}, "v3"
    )
    assert rec["usage"]["estimated"] is True and rec["cost_usd"] > 0 and ok_ledger.spent > 0
