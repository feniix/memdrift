"""Cost estimate and spending ledger with a maintainer-set cap.

DESIGN.md §11: before a phase starts, show the estimate and ask the maintainer for the cap;
if spending reaches the cap, ask before stopping. The ledger never decides to stop on its own:
when the next call would cross the cap it calls `on_cap(spent, cap)`, which must return a new,
higher cap to continue, or None to stop (raising BudgetStop). The default asks on the terminal.

Gemini spend is in dollars. Claude runs on the subscription, so it is counted in calls (and the
CLI's equivalent API cost is recorded for information only, never charged against the cap).
"""

from __future__ import annotations

import json
import sys
import threading
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# USD per million tokens. Thinking tokens bill as output. Check against the provider's price
# page before each evaluation; the estimate is only as good as these numbers.
# Cached input defaults to `in` unless explicitly set in `$MEMDRIFT_HOME/prices.toml` or challenger `.conf`.
PRICES = {  # USD per 1M tokens, ai.google.dev pricing page (updated 2026-10-27)
    "gemini-4-neon": {"in": 3.00, "out": 15.00},
    "gemini-4-hydrogen": {"in": 1.50, "out": 7.50},
    "gemini-3.8-flash": {"in": 0.75, "out": 3.75},  # until 2026-12-31; $1.50 / $7.50 from 2027-01-01
}
# TypeSafe System One (Jev): input-only billing (output tokens free per api.typesafe.ai OpenAPI spec).
# Rate observed 2026-12-10 from live jev-latest response usage ($0.000051912 / 1,236 input tokens = $0.042/1M);
# TypeSafe publishes no pricing page yet — override via `[models."jev-latest"] in = ...` in $MEMDRIFT_HOME/prices.toml.
JEV_INPUT_USD_PER_M = 0.042


def jev_cost(usage: dict, price_in: float = JEV_INPUT_USD_PER_M) -> float:
    return int(usage.get("input_tokens") or 0) / 1e6 * price_in


def is_non_llm_trace(entry: dict) -> bool:
    """True for embedding or rerank calls traced alongside LLM calls in Hindsight v1.3.1."""
    scope = str(entry.get("scope") or "")
    return scope == "rerank" or scope.startswith("embedding_")


def load_prices(home: Path | None = None) -> dict[str, dict[str, float]]:
    """Verified default prices merged with optional `$MEMDRIFT_HOME/prices.toml` overrides.

    Example `$MEMDRIFT_HOME/prices.toml`:
        [models."gpt-6.1-sol"]
        in = 2.50
        cached = 0.25
        out = 10.00
    """
    table: dict[str, dict[str, float]] = {k: dict(v) for k, v in PRICES.items()}
    if home is None:
        return table
    path = Path(home) / "prices.toml"
    if not path.exists():
        return table
    try:
        raw = tomllib.loads(path.read_text())
    except Exception as e:
        print(f"warning: ignoring invalid {path}: {e}", file=sys.stderr)
        return table
    for model, entry in (raw.get("models") or {}).items():
        if not isinstance(entry, dict) or "in" not in entry:
            continue
        is_jev = "jev" in model.lower()
        if "out" not in entry and not is_jev:
            print(f"warning: ignoring {model!r} in {path}: 'out' price is required for non-Jev models", file=sys.stderr)
            continue
        try:
            p = {"in": float(entry["in"]), "out": float(entry.get("out", 0.0) if is_jev else entry["out"])}
            if "cached" in entry:
                p["cached"] = float(entry["cached"])
        except (TypeError, ValueError) as e:
            print(f"warning: ignoring invalid price for {model!r} in {path}: {e}", file=sys.stderr)
            continue
        table[model] = p
    return table


def _lookup_price(model: str, prices: dict[str, dict[str, float]]) -> dict[str, float] | None:
    if not model:
        return None
    if model in prices:
        return prices[model]
    short = model.rsplit("/", 1)[-1]
    return prices.get(short)


def _model_matches(call_model: str, target_model: str | None) -> bool:
    """Match a traced model against a challenger `.conf` MODEL. Never matches when target_model is empty."""
    if not target_model:
        return False
    return call_model == target_model or call_model.rsplit("/", 1)[-1] == target_model.rsplit("/", 1)[-1]


def trace_cost_usd(summaries: list[dict], prices: dict[str, dict[str, float]] | None = None,
                   override: dict[str, float] | None = None, *, override_model: str | None = None,
                   has_error: bool = False) -> dict:
    """Compute token totals, latency and USD from `/llm-requests` LLM summary entries.

    Embedding/rerank scopes are excluded defensively. Empty summaries or trace fetch errors return
    `usd=None, price_status="no traces"` (never $0). `override` applies ONLY to calls matching
    `override_model` (never when `override_model` is empty); unlisted models return `"price: unset"`."""
    table = prices if prices is not None else PRICES
    llm_rows = [s for s in summaries if not is_non_llm_trace(s)]
    base = {
        "calls": len(llm_rows),
        "input_tokens": sum(int(s.get("input_tokens") or 0) for s in llm_rows),
        "cached_tokens": sum(int(s.get("cached_tokens") or 0) for s in llm_rows),
        "output_tokens": sum(int(s.get("output_tokens") or 0) for s in llm_rows),
        "thoughts_tokens": sum(int(s.get("thoughts_tokens") or 0) for s in llm_rows),
        "duration_ms": sum(int(s.get("duration_ms") or 0) for s in llm_rows),
    }
    if has_error or not llm_rows:
        return {**base, "usd": None, "price_status": "no traces", "unpriced_models": []}
    total_usd = 0.0
    unpriced: set[str] = set()
    for s in llm_rows:
        m = str(s.get("model") or "")
        if override is not None and _model_matches(m, override_model):
            p = override
        else:
            p = _lookup_price(m, table)
        if p is None:
            unpriced.add(m or "unknown")
            continue
        in_tok = int(s.get("input_tokens") or 0)
        cached_tok = min(in_tok, int(s.get("cached_tokens") or 0))
        out_tok = int(s.get("output_tokens") or 0) + int(s.get("thoughts_tokens") or 0)
        p_in = float(p["in"])
        p_cached = float(p.get("cached", p_in))
        p_out = float(p["out"])
        total_usd += ((in_tok - cached_tok) * p_in + cached_tok * p_cached + out_tok * p_out) / 1e6
    if unpriced:
        return {**base, "usd": None, "price_status": "price: unset", "unpriced_models": sorted(unpriced)}
    return {**base, "usd": round(total_usd, 6), "price_status": "priced", "unpriced_models": []}


class BudgetStop(RuntimeError):
    """The maintainer chose to stop at the cap."""


def gemini_cost(model: str, usage: dict) -> float:
    p = PRICES[model]
    tokens_in = usage.get("promptTokenCount", 0)
    tokens_out = usage.get("candidatesTokenCount", 0) + usage.get("thoughtsTokenCount", 0)
    return tokens_in / 1e6 * p["in"] + tokens_out / 1e6 * p["out"]


@dataclass
class Estimate:
    calls: int
    usd: float
    claude_calls: int
    provider: str = "Gemini"

    def __str__(self) -> str:
        return f"{self.calls} {self.provider} calls, about ${self.usd:.2f}; {self.claude_calls} Claude calls (subscription)"


def estimate(model: str, calls: int, avg_in: int, avg_out: int, claude_calls: int = 0) -> Estimate:
    usd = gemini_cost(model, {"promptTokenCount": calls * avg_in, "candidatesTokenCount": calls * avg_out})
    return Estimate(calls=calls, usd=usd, claude_calls=claude_calls)


def ask_on_terminal(spent: float, cap: float) -> float | None:
    """Default cap handler: ask the maintainer whether to raise the cap or stop."""
    prompt = f"\nSpend has reached the cap: ${spent:.2f} of ${cap:.2f}. New cap in USD (empty = stop): "
    try:
        with open("/dev/tty", "r+") as tty:
            tty.write(prompt)
            tty.flush()
            answer = tty.readline().strip()
    except OSError:
        print(prompt + "(no terminal; stopping)", file=sys.stderr)
        return None
    if not answer:
        return None
    new = float(answer)
    return new if new > cap else None


class Ledger:
    """Append-only JSONL ledger. Totals survive restarts, so a resumed run counts earlier spend."""

    def __init__(self, path: Path | str, cap_usd: float, on_cap: Callable[[float, float], float | None] = ask_on_terminal):
        self.path = Path(path)
        self.cap = cap_usd
        self.on_cap = on_cap
        self.lock = threading.Lock()
        self.spent = 0.0
        self.gemini_usd = 0.0
        self.pending = 0.0  # reserved by calls still in flight
        self.dearest = 0.0  # the most any single call has cost so far
        self.claude_calls = 0
        self.claude_equiv_usd = 0.0
        self.jev_calls = 0
        self.jev_usd = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                if rec["kind"] == "gemini":
                    self.spent += rec["usd"]
                    self.gemini_usd += rec["usd"]
                    self.dearest = max(self.dearest, rec["usd"])
                elif rec["kind"] == "jev":
                    self.spent += rec["usd"]
                    self.dearest = max(self.dearest, rec["usd"])
                    self.jev_calls += 1
                    self.jev_usd += rec["usd"]
                elif rec["kind"] == "claude":
                    self.claude_calls += 1
                    self.claude_equiv_usd += rec.get("equiv_usd", 0.0)

    def reserve(self, expected_usd: float) -> float:
        """Call before a paid request; pair with release() once it is recorded or has failed.

        Calls still in flight count, and each reserves at least the dearest call seen so far,
        so parallel workers and a low expectation cannot carry a run past the cap. Asks the
        maintainer before crossing it. Returns the amount reserved.
        """
        amount = max(expected_usd, self.dearest)
        with self.lock:
            while self.spent + self.pending + amount > self.cap:
                new = self.on_cap(self.spent + self.pending, self.cap)
                if new is None or new <= self.cap:
                    raise BudgetStop(f"stopped at ${self.spent:.2f} (${self.pending:.2f} in flight) of a ${self.cap:.2f} cap")
                self.cap = new
                self._append({"kind": "cap", "cap": new})
            self.pending += amount
        return amount

    def release(self, amount: float) -> None:
        with self.lock:
            self.pending = max(0.0, self.pending - amount)

    def record_gemini(self, model: str, usage: dict, label: str = "") -> float:
        usd = gemini_cost(model, usage)
        with self.lock:
            self.spent += usd
            self.gemini_usd += usd
            self.dearest = max(self.dearest, usd)
            self._append({"kind": "gemini", "model": model, "usd": usd, "usage": usage, "label": label})
        return usd

    def record_jev(self, model: str, usage: dict, label: str = "", price_in: float = JEV_INPUT_USD_PER_M) -> float:
        usd = jev_cost(usage, price_in)
        with self.lock:
            self.spent += usd
            self.dearest = max(self.dearest, usd)
            self.jev_calls += 1
            self.jev_usd += usd
            self._append({"kind": "jev", "model": model, "usd": usd, "usage": usage, "label": label})
        return usd

    def record_claude(self, model: str, equiv_usd: float = 0.0, label: str = "") -> None:
        with self.lock:
            self.claude_calls += 1
            self.claude_equiv_usd += equiv_usd
            self._append({"kind": "claude", "model": model, "equiv_usd": equiv_usd, "label": label})

    def _append(self, rec: dict) -> None:
        rec["t"] = time.time()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    def summary(self) -> str:
        parts = [f"Gemini ${self.gemini_usd:.2f}"]
        if self.jev_calls:
            parts.append(f"Jev {self.jev_calls} calls (${self.jev_usd:.4f})")
        parts.append(f"total ${self.spent:.2f} of ${self.cap:.2f} cap")
        parts.append(f"Claude {self.claude_calls} calls")
        return "; ".join(parts)
