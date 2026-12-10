"""Running paid steps: the budget gate (DESIGN.md §11).

A paid step starts only when the maintainer has set a cap and the estimate fits under it. The
ledger then asks before crossing the cap mid-run; this gate is the check before starting.
"""

from __future__ import annotations

from .budget import Estimate


class BudgetGateError(RuntimeError):
    pass


def gate(estimate: Estimate, cap: float | None) -> None:
    if cap is None:
        raise BudgetGateError(f"no cap set; estimate is {estimate}. Ask the maintainer for a cap.")
    if estimate.usd > cap:
        raise BudgetGateError(f"estimate ${estimate.usd:.2f} exceeds the ${cap:.2f} cap ({estimate})")
