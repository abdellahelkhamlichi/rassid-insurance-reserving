"""Change one thing at a time and see which reserve breaks, by how much, and whether a warning fires."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rassid.diagnostics import calendar_drift, settlement_drift
from rassid.methods.chain_ladder import complete, factors
from rassid.sim.claims import YEARS, simulate, worlds

ALARM = 1.96
KNOWN = np.add.outer(np.arange(YEARS), np.arange(YEARS)) < YEARS


def inflation_adjusted(tri: np.ndarray, past: np.ndarray, future: np.ndarray) -> np.ndarray:
    """Chain-ladder in constant prices, then put prices back. `past` and `future` are price levels by calendar year (0 = first year)."""
    n = tri.shape[1]
    calendar = np.add.outer(np.arange(n), np.arange(n))
    level = np.concatenate([past, future])[calendar]
    steps = np.diff(np.nan_to_num(tri), axis=2, prepend=0) / level
    real = np.where(KNOWN, np.cumsum(steps, axis=2), np.nan)
    full = complete(real, factors(real))
    later = np.where(KNOWN, 0, np.diff(full, axis=2, prepend=0) * level)
    return tri[:, np.arange(n), n - 1 - np.arange(n)] + later.sum(2)


def expected_loss_ratio(tri: np.ndarray) -> np.ndarray:
    """Bornhuetter-Ferguson with the average cost of the four oldest accident years, carried forward at 3% a year."""
    f = factors(tri)
    to_go = np.cumprod(np.concatenate([np.ones((len(f), 1)), f[:, ::-1]], axis=1), axis=1)
    n = tri.shape[1]
    latest = tri[:, np.arange(n), n - 1 - np.arange(n)]
    growth = 1.03 ** np.arange(n)
    prior = ((latest * to_go)[:, :4] / growth[:4]).mean(1)[:, None] * growth
    return latest + (1 - 1 / to_go) * prior


def run(portfolios: int = 400, claims: float = 1000.0, seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bias and spread of each method, and how often the drift test fires, in each world."""
    errors, alarms = [], []
    for world in worlds():
        paid, case = simulate(world, portfolios, claims, seed)
        truth = paid[:, :, -1].sum(1)
        tri_paid, tri_case = np.where(KNOWN, paid, np.nan), np.where(KNOWN, case, np.nan)
        to_date = tri_paid[:, np.arange(YEARS), YEARS - 1 - np.arange(YEARS)].sum(1)
        level = np.concatenate([[1.0], np.cumprod(1 + np.array(world.inflation))])
        average = np.sqrt(level[:-1] * level[1:])
        pace = level[YEARS] / level[YEARS - 1]
        guess = average[YEARS - 1] * pace ** np.arange(1, YEARS)
        methods = {
            "chain_ladder_paid": complete(tri_paid, factors(tri_paid))[:, :, -1],
            "chain_ladder_case": complete(tri_case, factors(tri_case))[:, :, -1],
            "bornhuetter_ferguson": expected_loss_ratio(tri_case),
            "inflation_adjusted_known_future": inflation_adjusted(tri_paid, average[:YEARS], average[YEARS:2 * YEARS - 1]),
            "inflation_adjusted_latest_pace": inflation_adjusted(tri_paid, average[:YEARS], guess),
        }
        for name, value in methods.items():
            gap = (value.sum(1) - truth) / (truth - to_date)
            errors.append({"world": world.name, "method": name, "bias": gap.mean(), "standard_error": gap.std() / np.sqrt(len(gap)),
                           "typical_error": np.median(np.abs(gap))})
        tests = {"calendar_drift": calendar_drift(tri_case), "settlement_drift": settlement_drift(tri_paid, tri_case)}
        for name, drift in tests.items():
            alarms.append({"world": world.name, "warning": name, "alarm_rate": (np.abs(drift) > ALARM).mean(), "median": np.median(drift)})
    return pd.DataFrame(errors), pd.DataFrame(alarms)
