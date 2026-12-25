"""When will the reserve be paid? Needed for inflation and for discounting."""

from __future__ import annotations

import numpy as np

from rassid.config import settings
from rassid.data.panel import Snapshot
from rassid.methods.classic import pooled_factors, still_to_come


def paid_share(snap: Snapshot) -> np.ndarray:
    """Expected share of the final cost already paid at each lag: [insurer, n], never decreasing, below 1."""
    share = 1 / still_to_come(snap, "paid", pooled_factors(snap, "paid"))[:, ::-1]
    return np.clip(np.maximum.accumulate(share, axis=1), 1e-6, 1)


def expected_payments(snap: Snapshot, final_cost: np.ndarray) -> np.ndarray:
    """Split what remains to be paid over the coming years: [insurer, accident year, years ahead].

    The payments of each accident year always add up to its reserve.
    """
    rule = settings()["cash_flows"]
    n, extra = snap.n, rule["years_after_lag_10"]
    share = paid_share(snap)
    late = rule["yearly_decay"] ** np.arange(extra)
    steps = np.concatenate([np.diff(share, axis=1), (1 - share[:, -1:]) * late / late.sum()], axis=1)
    reserve = final_cost - snap.diagonal("paid")
    out = np.zeros((*final_cost.shape, n - 1 + extra))
    for i in range(n):
        ahead = steps[:, n - 1 - i:]
        total = ahead.sum(1, keepdims=True)
        even = np.full_like(ahead, 1 / ahead.shape[1])
        weights = np.divide(ahead, total, out=even, where=total > 1e-9)
        out[:, i, :ahead.shape[1]] = weights * reserve[:, i:i + 1]
    return out
