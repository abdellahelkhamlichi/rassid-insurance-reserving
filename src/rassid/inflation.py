"""What if prices rise faster than before?

A triangle already contains the inflation of its own years. The reserve therefore moves only with the difference between future
inflation and that past average. A scenario equal to the past must give back the original reserve exactly; a test checks it.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

from rassid.config import REFERENCE, settings


@lru_cache
def price_index() -> pd.DataFrame:
    return pd.read_csv(REFERENCE / "price_index.csv", index_col="year")


def past_inflation(line: str, valuation: int, years: int = 9) -> float:
    """Average yearly inflation inside the triangle: the pace its development factors have absorbed."""
    index = price_index()[settings()["inflation"]["index"][line]]
    return float((index[valuation] / index[valuation - years]) ** (1 / years) - 1)


def path(excess: list[float], years: int) -> np.ndarray:
    """Extend a list of yearly gaps: the last value continues."""
    return np.array([excess[min(t, len(excess) - 1)] for t in range(years)], float)


def multiplier(excess, base: float, years: int) -> np.ndarray:
    """Growth of the payment made `t` years ahead against what the reserve assumed."""
    gaps = path(list(excess), years)
    return np.cumprod((1 + base + gaps) / (1 + base))


def reprice(payments: np.ndarray, excess, base: float) -> np.ndarray:
    """Expected payments under a scenario. The last axis of `payments` is the number of years ahead."""
    return payments * multiplier(excess, base, payments.shape[-1])
