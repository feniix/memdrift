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
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

# USD per million tokens. Thinking tokens bill as output. Check against the provider's price
# page before each evaluation; the estimate is only as good as these numbers.
PRICES = {  # USD per 1M tokens, ai.google.dev pricing page (updated 2026-10-27)
    "gemini-4-neon": {"in": 3.00, "out": 15.00},
    "gemini-4-hydrogen": {"in": 1.50, "out": 7.50},
    "gemini-3.8-flash": {"in": 0.75, "out": 3.75},  # until 2026-12-31; $1.50 / $7.50 from 2027-01-01
}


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

    def __str__(self) -> str:
        return f"{self.calls} Gemini calls, about ${self.usd:.2f}; {self.claude_calls} Claude calls (subscription)"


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
        self.pending = 0.0  # reserved by calls still in flight
        self.dearest = 0.0  # the most any single call has cost so far
        self.claude_calls = 0
        self.claude_equiv_usd = 0.0
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                rec = json.loads(line)
                if rec["kind"] == "gemini":
                    self.spent += rec["usd"]
                    self.dearest = max(self.dearest, rec["usd"])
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
            self.dearest = max(self.dearest, usd)
            self._append({"kind": "gemini", "model": model, "usd": usd, "usage": usage, "label": label})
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
        return f"Gemini ${self.spent:.2f} of ${self.cap:.2f} cap; Claude {self.claude_calls} calls"
