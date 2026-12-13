"""Judge clients: Gemini (main judge, Gemini API) and Claude (audit judge, headless `claude -p`).

Both return the same record: {"json": <schema-valid answer>, "usage": ..., "model_version": ...,
"cached": bool}. Every call goes through the cache (resumable runs) and the ledger (cost cap).
Neither client ever logs or returns the API key.

The Claude judge runs the CLI on the maintainer's subscription, isolated so that judging never
becomes memory: hooks are disabled (the Hindsight plugin would otherwise retain the judge's
session, bank content included, into a coding-agent bank), no tools, no MCP servers, no
session persistence, and a neutral working directory so no CLAUDE.md is picked up.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Callable

from .budget import JEV_INPUT_USD_PER_M, Ledger, gemini_cost, jev_cost
from .cache import Cache, digest

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
TYPESAFE_URL = "https://api.typesafe.ai/v1/systemone"
RETRY_HTTP = (429, 500, 502, 503, 504)


class JudgeError(RuntimeError):
    pass


def to_gemini_schema(schema: dict) -> dict:
    """Standard JSON Schema (as used by `claude --json-schema`) -> Gemini responseSchema.

    Rubric schemas are written once in standard form. Gemini wants upper-case type names and
    accepts only string enums (an integer enum returned HTTP 400 in the 1.3.1 run), so integer
    enums are rejected here rather than at call time.
    """
    out: dict = {}
    for k, v in schema.items():
        if k == "type":
            out["type"] = v.upper()
        elif k == "properties":
            out["properties"] = {name: to_gemini_schema(sub) for name, sub in v.items()}
        elif k == "items":
            out["items"] = to_gemini_schema(v)
        elif k == "enum":
            if not all(isinstance(e, str) for e in v):
                raise ValueError("Gemini accepts only string enums")
            out["enum"] = v
        elif k in ("required", "description", "minItems", "maxItems", "propertyOrdering"):
            out[k] = v
        elif k in ("additionalProperties", "$schema", "title"):
            continue
        else:
            raise ValueError(f"unsupported schema keyword for Gemini: {k}")
    return out


def _http_post(url: str, body: dict, headers: dict, timeout: float) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


class GeminiJudge:
    name = "gemini"

    def __init__(self, cache: Cache, ledger: Ledger, model: str = "gemini-4-neon", level: str = "medium", temperature: float = 0.0,
                 expected_usd: float = 0.10, tries: int = 6, timeout: float = 600,
                 post: Callable[[str, dict, dict, float], dict] = _http_post, sleep: Callable[[float], None] = time.sleep):
        self.cache, self.ledger = cache, ledger
        self.model, self.level, self.temperature = model, level, temperature
        self.expected_usd, self.tries, self.timeout = expected_usd, tries, timeout
        self.post, self.sleep = post, sleep

    def key(self, prompt: str, schema: dict, rubric: str) -> str:
        k = {"judge": self.name, "model": self.model, "level": self.level, "rubric": rubric, "prompt": prompt, "schema": schema}
        if self.temperature != 0.0:  # left out at the default so phase 0 cache entries still match
            k["temperature"] = self.temperature
        return digest(k)

    def call(self, prompt: str, schema: dict, rubric: str, label: str = "") -> dict:
        key = self.key(prompt, schema, rubric)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        body = {
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "responseSchema": to_gemini_schema(schema),
                "temperature": self.temperature,
                "thinkingConfig": {"thinkingLevel": self.level},
            },
        }
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise JudgeError("GEMINI_API_KEY is not set")
        headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
        url = GEMINI_URL.format(model=self.model)
        last = None
        for attempt in range(self.tries):
            held = self.ledger.reserve(self.expected_usd)  # every attempt may be billed
            try:
                try:
                    with _slots("gemini", 12):
                        r = self.post(url, body, headers, self.timeout)
                    usage = r.get("usageMetadata", {})
                    # A response that fails to parse was still billed.
                    self.ledger.record_gemini(self.model, usage, label)
                finally:
                    self.ledger.release(held)
                parts = r["candidates"][0]["content"]["parts"]
                text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
                rec = {"json": json.loads(text), "usage": usage, "model_version": r.get("modelVersion"),
                       "cost_usd": gemini_cost(self.model, usage)}
                self.cache.put(key, rec)
                return {**rec, "cached": False}
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in RETRY_HTTP:
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, IndexError) as e:
                last = f"{type(e).__name__}: {e}"
            if attempt < self.tries - 1:
                self.sleep(2 ** attempt * 3)
        raise JudgeError(f"gemini failed after {self.tries} tries: {last}")


def _run_cli(args: list[str], stdin: str, env: dict, cwd: str, timeout: float) -> subprocess.CompletedProcess:
    return subprocess.run(args, input=stdin, capture_output=True, text=True, env=env, cwd=cwd, timeout=timeout)


_SLOTS: dict[tuple[str, int], threading.BoundedSemaphore] = {}
_SLOTS_LOCK = threading.Lock()


def _slots(kind: str, default: int) -> threading.BoundedSemaphore:
    """Process-wide limit on calls of one kind in flight (HSCORE_<KIND>_CONCURRENCY overrides)."""
    n = int(os.environ.get(f"HSCORE_{kind.upper()}_CONCURRENCY", default))
    with _SLOTS_LOCK:
        return _SLOTS.setdefault((kind, n), threading.BoundedSemaphore(n))


class ClaudeJudge:
    name = "claude"

    def __init__(self, cache: Cache, ledger: Ledger, model: str = "opus", tries: int = 3, timeout: float = 900,
                 run: Callable[..., subprocess.CompletedProcess] = _run_cli, sleep: Callable[[float], None] = time.sleep):
        self.cache, self.ledger = cache, ledger
        self.model, self.tries, self.timeout = model, tries, timeout
        self.run, self.sleep = run, sleep
        self.workdir = tempfile.mkdtemp(prefix="memdrift-claude-")

    def key(self, prompt: str, schema: dict, rubric: str) -> str:
        return digest({"judge": self.name, "model": self.model, "rubric": rubric, "prompt": prompt, "schema": schema})

    def args(self, schema: dict) -> list[str]:
        return [
            "claude", "-p",
            "--model", self.model,
            "--output-format", "json",
            "--json-schema", json.dumps(schema),
            "--tools", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--settings", json.dumps({"disableAllHooks": True}),
        ]

    def env(self) -> dict:
        env = dict(os.environ)
        # Belt and braces next to disableAllHooks: the Hindsight plugin also honours this.
        env["HINDSIGHT_DISABLED"] = "true"
        return env

    def call(self, prompt: str, schema: dict, rubric: str, label: str = "") -> dict:
        key = self.key(prompt, schema, rubric)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        last = None
        for attempt in range(self.tries):
            try:
                with _slots("claude", 3):  # each call is an Opus session on the maintainer's subscription
                    proc = self.run(self.args(schema), prompt, self.env(), self.workdir, self.timeout)
            except subprocess.TimeoutExpired:
                last = "timeout"
            else:
                if proc.returncode != 0:
                    last = f"exit {proc.returncode}: {proc.stderr[-300:]}"
                else:
                    try:
                        out = json.loads(proc.stdout)
                        answer = out.get("structured_output")
                        if answer is None:
                            answer = json.loads(out["result"])
                    except (json.JSONDecodeError, KeyError, TypeError) as e:
                        last = f"unparseable output ({type(e).__name__})"
                    else:
                        if out.get("is_error"):
                            last = f"error result: {str(out.get('result'))[:300]}"
                        else:
                            equiv = float(out.get("total_cost_usd") or 0.0)
                            self.ledger.record_claude(self.model, equiv, label)
                            rec = {"json": answer, "usage": out.get("usage", {}), "model_version": self.model,
                                   "equiv_usd": equiv}
                            self.cache.put(key, rec)
                            return {**rec, "cached": False}
            if attempt < self.tries - 1:
                self.sleep(2 ** attempt * 5)
        raise JudgeError(f"claude failed after {self.tries} tries: {last}")


def _is_num(val) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def _validate_jev_answers(questions: dict, answers) -> dict:
    """Validate nested Jev answers before caching so malformed replies raise JudgeError, never poisoning cache."""
    if not isinstance(answers, dict):
        raise ValueError("answers is not a dict")
    for qid, q in questions.items():
        if qid not in answers or not isinstance(answers[qid], dict):
            raise ValueError(f"missing or invalid answer for {qid!r}")
        ans = answers[qid]
        qtype = q.get("type")
        if qtype == "noul":
            if not _is_num(ans.get("noul")) or not (0.0 <= float(ans["noul"]) <= 1.0):
                raise ValueError(f"invalid noul value for {qid!r}: {ans.get('noul')!r}")
        elif qtype == "choice":
            criteria = q.get("criteria") or {}
            if not isinstance(ans.get("choice"), str) or (criteria and ans["choice"] not in criteria):
                raise ValueError(f"invalid choice for {qid!r}: {ans.get('choice')!r}")
            if not _is_num(ans.get("confidence")):
                raise ValueError(f"invalid confidence for {qid!r}: {ans.get('confidence')!r}")
        elif qtype == "score":
            if not _is_num(ans.get("score")):
                raise ValueError(f"invalid score for {qid!r}: {ans.get('score')!r}")
    return answers


class JevJudge:
    """TypeSafe System One (Jev) classifier client for the stage-labels-v3 cascade (ADR 0003).

    Defaults strictly to the direct TypeSafe API (`TYPESAFE_API_KEY`, `api.typesafe.ai/v1/systemone`).
    OpenRouter is explicit opt-in only (`provider="openrouter"` with `base_url` or
    `OPENROUTER_SYSTEMONE_URL`) so an unconfigured TypeSafe key never silently bills another project's
    OpenRouter budget. Cache lookup runs before credential resolution so cached reruns need no key."""

    name = "jev"

    def __init__(self, cache: Cache, ledger: Ledger, model: str = "jev-latest", *, provider: str = "typesafe",
                 base_url: str | None = None, expected_usd: float = 0.001, price_in: float = JEV_INPUT_USD_PER_M,
                 tries: int = 5, timeout: float = 60,
                 post: Callable[[str, dict, dict, float], dict] = _http_post, sleep: Callable[[float], None] = time.sleep):
        if provider not in ("typesafe", "openrouter"):
            raise ValueError(f"unsupported JevJudge provider {provider!r}; expected 'typesafe' or 'openrouter'")
        self.cache, self.ledger = cache, ledger
        self.model, self.provider, self.base_url = model, provider, base_url
        self.expected_usd, self.price_in = expected_usd, price_in
        self.tries, self.timeout = tries, timeout
        self.post, self.sleep = post, sleep

    def _endpoint(self) -> tuple[str, str, str]:
        """Resolve `(url, api_key, wire_model)`. Never auto-selects OpenRouter."""
        if self.provider == "openrouter":
            or_key = os.environ.get("OPENROUTER_API_KEY")
            if not or_key:
                raise JudgeError("OPENROUTER_API_KEY is not set (explicit provider='openrouter')")
            url = self.base_url or os.environ.get("OPENROUTER_SYSTEMONE_URL")
            if not url:
                raise JudgeError("provider='openrouter' requires an explicit base_url or OPENROUTER_SYSTEMONE_URL")
            wire_model = self.model if "/" in self.model else f"typesafe/{self.model}"
            return (url, or_key, wire_model)
        ts_key = os.environ.get("TYPESAFE_API_KEY")
        if not ts_key:
            raise JudgeError("TYPESAFE_API_KEY is not set")
        return (self.base_url or TYPESAFE_URL, ts_key, self.model)

    def key(self, state, questions: dict, rubric: str) -> str:
        canonical_model = self.model.rsplit("/", 1)[-1]
        return digest({"judge": self.name, "model": canonical_model, "rubric": rubric, "state": state, "questions": questions})

    def classify(self, state, questions: dict, rubric: str, label: str = "") -> dict:
        key = self.key(state, questions, rubric)
        hit = self.cache.get(key)
        if hit is not None:
            return {**hit, "cached": True}
        url, api_key, wire_model = self._endpoint()
        body = {"model": wire_model, "state": state, "questions": questions}
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
        # Conservative pre-send bound (~2 chars/token) so large inputs cannot bypass cap_usd.
        est_input_tokens = max(1, len(json.dumps(body, ensure_ascii=False)) // 2)
        reserve_usd = max(self.expected_usd, jev_cost({"input_tokens": est_input_tokens}, self.price_in))
        last = None
        for attempt in range(self.tries):
            held = self.ledger.reserve(reserve_usd)
            try:
                try:
                    with _slots("jev", 12):
                        r = self.post(url, body, headers, self.timeout)
                    raw_usage = r.get("usage")
                    if isinstance(raw_usage, dict) and isinstance(raw_usage.get("input_tokens"), int) and raw_usage["input_tokens"] > 0:
                        usage = raw_usage
                    else:
                        # Conservative billing when provider omits usage (never silently bill $0).
                        usage = {"input_tokens": est_input_tokens, "output_tokens": 0, "estimated": True}
                    cost_usd = self.ledger.record_jev(r.get("model") or wire_model, usage, label, price_in=self.price_in)
                finally:
                    self.ledger.release(held)
                answers = _validate_jev_answers(questions, r.get("answers"))
                rec = {"answers": answers, "usage": usage, "model": r.get("model") or wire_model, "cost_usd": cost_usd}
                self.cache.put(key, rec)
                return {**rec, "cached": False}
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}: {e.read()[:300]!r}"
                if e.code not in RETRY_HTTP:
                    break
            except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                last = f"{type(e).__name__}: {e}"
            if attempt < self.tries - 1:
                self.sleep(2 ** attempt * 2)
        raise JudgeError(f"jev failed after {self.tries} tries: {last}")
