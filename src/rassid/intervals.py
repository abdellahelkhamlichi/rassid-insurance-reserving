"""How far off can the reserve be?

Two published ways to answer from one triangle (Mack, bootstrap), and ours: look at how far off the same model really was,
on hundreds of insurers and earlier dates, and rescale those errors to the insurer at hand.

Every distribution is stored as 100 quantiles at 0.5%, 1.5%, ... 99.5%.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

from rassid.data.panel import Snapshot
from rassid.methods.bootstrap import odp_bootstrap
from rassid.methods.chain_ladder import mack
from rassid.methods.classic import tail

LEVELS = (np.arange(100) + 0.5) / 100


@dataclass(frozen=True)
class Calibration:
    """Typical error, in shares of annual premium: exp(line + size x log premium + reserve x log reserve ratio)."""

    line: dict[str, float]
    size: float
    reserve: float
    shape: list[float]              # quantiles of the error divided by its typical size, at LEVELS
    cases: int
    dates: list[int]

    def scale(self, line, size, reserve) -> np.ndarray:
        base = np.array([self.line[x] for x in line])
        ratio = np.log(np.clip(np.asarray(reserve) / np.asarray(size), 0.02, None))
        return np.exp(base + self.size * (np.log(size) - 10) + self.reserve * ratio)

    def quantiles(self, line, size, reserve) -> np.ndarray:
        """Quantiles of the reserve needed: [insurer, 100]. A reserve below zero is cut at zero."""
        size, reserve = np.asarray(size, float), np.asarray(reserve, float)
        spread = (self.scale(line, size, reserve) * size)[:, None] * np.asarray(self.shape)[None]
        return np.maximum(reserve[:, None] + spread, 0)

    def to_dict(self) -> dict:
        return asdict(self)


def calibrate(res: pd.DataFrame, method: str = "rassid") -> Calibration:
    """Learn the size and the shape of the errors from past forecasts whose outcome is known."""
    error = (res.needed - res[method]) / res["size"]
    ratio = np.log((res[method] / res["size"]).clip(0.02))
    design = pd.get_dummies(res.line).astype(float).assign(size=np.log(res["size"]) - 10, reserve=ratio)
    fit = sm.QuantReg(np.log(error.abs().clip(1e-4)), design).fit(0.5).params
    calibration = Calibration({k: float(fit[k]) for k in sorted(res.line.unique())}, float(fit["size"]), float(fit["reserve"]), [],
                              len(res), sorted(int(v) for v in res.valuation.unique()))
    z = error.to_numpy() / calibration.scale(res.line, res["size"], res[method])
    return Calibration(**(calibration.to_dict() | {"shape": [float(q) for q in np.quantile(z, LEVELS)]}))


def mack_quantiles(snap: Snapshot, measure: str = "case") -> np.ndarray:
    """Mack's mean and standard error with a lognormal shape, as in Meyers (2019)."""
    result = mack(getattr(snap, measure))
    total = np.maximum(result.ultimate.sum(1), 1e-6)
    sigma2 = np.log1p((result.total_se / total) ** 2)
    level = np.exp(np.log(total)[:, None] - sigma2[:, None] / 2 + np.sqrt(sigma2)[:, None] * norm.ppf(LEVELS)[None])
    return level * tail(snap, measure)[:, None] - snap.diagonal("paid").sum(1)[:, None]


def bootstrap_quantiles(snap: Snapshot, sims: int = 10_000, seed: int = 1) -> np.ndarray:
    paid = snap.diagonal("paid").sum(1)[:, None]
    draws = np.quantile(odp_bootstrap(snap.paid, sims, seed), LEVELS, axis=1).T
    return (draws + paid) * tail(snap, "paid")[:, None] - paid


def position(quantiles: np.ndarray, needed: np.ndarray) -> np.ndarray:
    """Where the outcome fell in the predicted distribution, from 0 to 1. Uniform if the distribution is right."""
    below = (quantiles < needed[:, None]).sum(1)
    equal = (quantiles == needed[:, None]).sum(1)
    return (below + equal / 2) / quantiles.shape[1]


def covers(quantiles: np.ndarray, needed: np.ndarray, level: float = 0.9) -> np.ndarray:
    low, high = (np.array([np.interp(p, LEVELS, q) for q in quantiles]) for p in ((1 - level) / 2, (1 + level) / 2))
    return (needed >= low) & (needed <= high)


def crps(quantiles: np.ndarray, needed: np.ndarray) -> np.ndarray:
    """Continuous ranked probability score: one number for 'close and honest about the doubt'. Lower is better."""
    gap = needed[:, None] - quantiles
    return 2 * np.mean(np.maximum(LEVELS * gap, (LEVELS - 1) * gap), axis=1)
