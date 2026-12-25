"""Warnings to read before trusting a triangle.

Chain-ladder assumes that the latest calendar years behave like the earlier ones. These tests ask whether they did.
"""

from __future__ import annotations

import numpy as np


def _recent_against_past(value: np.ndarray, recent: int, least: int) -> np.ndarray:
    """Do the last calendar years rank above or below the others of the same column? In standard errors, 0 if nothing is unusual.

    `value` is [insurer, accident year, column], NaN when unknown; the last known cells of the columns are the recent ones. In each
    column, count how many recent values lie above the median. If the calendar year has no effect they are a random draw from their
    column, which gives the exact mean and variance (hypergeometric law). Same idea as the calendar-year test of Mack (1994).
    """
    m, _, columns = value.shape
    score, variance = np.zeros(m), np.zeros(m)
    for j in range(columns):
        column = value[:, :, j]
        rows = np.flatnonzero(~np.isnan(column).all(0))
        late = np.zeros(column.shape[1], bool)
        late[rows[-recent:]] = True
        use = (~np.isnan(column)).sum(1) >= least
        if not use.any():
            continue
        middle = np.nanmedian(column[use], axis=1, keepdims=True)
        above, below = column[use] > middle, column[use] < middle
        draws = (late & (above | below)).sum(1)
        total, high = (above | below).sum(1), above.sum(1)
        share = np.divide(high, total, out=np.zeros(len(total)), where=total > 0)
        score[use] += (above & late).sum(1) - draws * share
        variance[use] += draws * share * (1 - share) * np.divide(total - draws, total - 1, out=np.zeros(len(total)), where=total > 1)
    return np.divide(score, np.sqrt(variance), out=np.zeros(m), where=variance > 0)


def calendar_drift(tri: np.ndarray, recent: int = 2, least: int = 4) -> np.ndarray:
    """Positive: amounts developed more than usual in the last calendar years, as after a rise in prices."""
    start, end = tri[:, :, :-1], tri[:, :, 1:]
    return _recent_against_past(np.divide(end, start, out=np.full_like(end, np.nan), where=~np.isnan(end) & (start > 0)), recent, least)


def settlement_drift(paid: np.ndarray, case: np.ndarray, recent: int = 2, least: int = 4) -> np.ndarray:
    """Positive: claims look paid faster than usual (or case reserves thinner). Negative: slower, or more prudent."""
    ratio = np.divide(paid, case, out=np.full_like(paid, np.nan), where=~np.isnan(case) & (case > 0))
    return _recent_against_past(ratio, recent, least)


def disagreement(first: np.ndarray, second: np.ndarray, paid: np.ndarray) -> np.ndarray:
    """Gap between two reserves of the same insurer, in share of their average."""
    a, b = (x.sum(1) - paid.sum(1) for x in (first, second))
    return (a - b) / np.maximum((np.abs(a) + np.abs(b)) / 2, 1e-9)
