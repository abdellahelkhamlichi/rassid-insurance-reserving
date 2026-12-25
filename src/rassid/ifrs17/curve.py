"""Discount factors from US Treasury yields known on the valuation date. No illiquidity premium is added."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from rassid.config import REFERENCE

TERMS = {"1yr": 1, "2yr": 2, "3yr": 3, "5yr": 5, "7yr": 7, "10yr": 10}
YEARS = 40


@lru_cache
def _table() -> pd.DataFrame:
    return pd.read_csv(REFERENCE / "treasury_year_end.csv", index_col="year")


@lru_cache
def year_end_factors(year: int) -> np.ndarray:
    """Value today of 1 paid in 0, 1, ... 40 years, by bootstrapping par yields (yearly coupons).

    Yields between two quoted terms are interpolated; after ten years the last forward rate continues.
    """
    row = _table().loc[year]
    par = np.interp(np.arange(1, 11), list(TERMS.values()), [row[k] / 100 for k in TERMS])
    factor = [1.0]
    for t, coupon in enumerate(par, start=1):
        factor.append((1 - coupon * sum(factor[1:t])) / (1 + coupon))
    forward = factor[10] / factor[9]
    while len(factor) <= YEARS:
        factor.append(factor[-1] * forward)
    return np.array(factor)


def mid_year(factors: np.ndarray, years: int) -> np.ndarray:
    """Payments fall on average in the middle of the year."""
    return np.sqrt(factors[:years] * factors[1:years + 1])


def one_year_later(factors: np.ndarray) -> np.ndarray:
    """The curve expected in one year if today's forward rates come true."""
    return factors[1:] / factors[1]
