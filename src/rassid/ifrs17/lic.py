"""Liability for incurred claims (LIC) under IFRS 17, and how it moves from one year end to the next.

Covered: best estimate of future payments, discounting, risk adjustment, and the yearly reconciliation.
Not covered: the liability for remaining coverage, reinsurance held, and grouping of contracts (see docs/ifrs17_notes.md).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from rassid.config import settings
from rassid.ifrs17.curve import mid_year, one_year_later, year_end_factors
from rassid.intervals import LEVELS


@dataclass(frozen=True)
class Lic:
    undiscounted: float
    discounting: float              # negative: the effect of time value
    present_value: float
    risk_adjustment: float
    total: float
    confidence_level: float         # what the risk adjustment is worth on the distribution, to be disclosed
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


def present_value(payments: np.ndarray, factors: np.ndarray) -> np.ndarray:
    return payments @ mid_year(factors, payments.shape[-1])


def risk_adjustment(payments: np.ndarray, quantiles: np.ndarray, factors: np.ndarray, method: str = "confidence") -> tuple[float, float]:
    """Risk adjustment and the confidence level it corresponds to.

    `payments`: total expected payments by year ahead. `quantiles`: distribution of their undiscounted sum.
    """
    rule = settings()["ifrs17"]
    mean = float(payments.sum())
    value = float(present_value(payments, factors))
    ratio = value / mean if mean > 0 else 1.0
    if method == "confidence":
        amount = max(float(np.interp(rule["confidence_level"], LEVELS, quantiles)) - mean, 0) * ratio
    elif method == "cost_of_capital":
        capital = max(float(np.interp(rule["capital_level"], LEVELS, quantiles)) - mean, 0)
        left = np.concatenate([[1.0], 1 - np.cumsum(payments)[:-1] / mean]) if mean > 0 else np.zeros(len(payments))
        amount = rule["cost_of_capital"] * capital * float((np.clip(left, 0, 1) * factors[1:len(payments) + 1]).sum())
    else:
        raise ValueError(method)
    level = float(np.interp(mean + amount / max(ratio, 1e-9), quantiles, LEVELS))
    return amount, level


def liability(payments: np.ndarray, quantiles: np.ndarray, year: int, method: str = "confidence") -> Lic:
    factors = year_end_factors(year)
    total = payments.sum(0) if payments.ndim == 2 else payments
    value = float(present_value(total, factors))
    amount, level = risk_adjustment(total, quantiles, factors, method)
    nominal = float(total.sum())
    return Lic(nominal, value - nominal, value, amount, value + amount, level, method)


def movement(opening: dict, closing: dict, year: int) -> dict[str, float]:
    """Explain the change of the LIC between the end of `year` and the end of `year + 1`.

    `opening` and `closing` hold `payments` [accident year, years ahead], `quantiles` and `paid` (paid to date by accident year), for
    ten accident years each. The nine common years are followed; the oldest one leaves the data and is shown on its own line.
    """
    old, new = year_end_factors(year), year_end_factors(year + 1)
    expected_curve = one_year_later(old)
    before, after = opening["payments"], closing["payments"]
    leaving = float(present_value(before[0], old))
    kept, followed = before[1:], after[:-1]
    start = float(present_value(kept.sum(0), old))
    due = float(kept[:, 0].sum())
    carried = float(present_value(kept[:, 1:].sum(0), expected_curve))
    actual = float((closing["paid"][:-1] - opening["paid"][1:]).sum())
    same_rates = float(present_value(followed.sum(0), expected_curve))
    end = float(present_value(followed.sum(0), new))
    fresh = float(present_value(after[-1], new))
    first_paid = float(closing["paid"][-1])
    risk_before = risk_adjustment(before.sum(0), opening["quantiles"], old)[0]
    risk_after = risk_adjustment(after.sum(0), closing["quantiles"], new)[0]
    lines = {
        "opening": start + leaving + risk_before,
        "oldest_year_leaves_the_data": -leaving,
        "claims_of_the_year": first_paid + fresh,
        "change_on_past_claims": same_rates - carried + actual - due,
        "unwinding_of_discount": carried + due - start,
        "change_in_interest_rates": end - same_rates,
        "change_in_risk_adjustment": risk_after - risk_before,
        "payments": -(actual + first_paid),
    }
    return lines | {"closing": end + fresh + risk_after}
