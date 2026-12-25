"""A small insurer, claim by claim, whose future is known.

Real triangles show who was right; they cannot show why. Here one thing at a time is changed (prices, speed of settlement, prudence of
case reserves) and everything else stays equal, so the error of each method has a single cause.

The structure follows the usual building blocks of claim simulators such as SynthETIC (Avanzi et al., 2021): occurrence, size, report,
settlement, partial payments, inflation by calendar date. The code and the parameters are our own.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit, prange

YEARS = 10


@dataclass(frozen=True)
class World:
    """Yearly inflation and habits. `now` is the end of year 10; index 0 is the first accident year."""

    name: str
    inflation: tuple[float, ...] = (0.03,) * 20
    faster: float = 1.0             # settlement delays are multiplied by this after `change`
    prudence: float = 1.0           # case reserves are multiplied by this after `change`
    change: float = 8.0             # the last two years before the valuation date


def worlds() -> list[World]:
    calm = 0.03
    return [
        World("steady"),
        World("inflation_shock", inflation=(calm,) * 8 + (0.08,) * 5 + (calm,) * 7),
        World("faster_settlement", faster=0.85),
        World("more_prudent_case_reserves", prudence=1.15),
    ]


@njit(cache=True)
def _portfolio(seed, claims, price, faster, prudence, change, paid, case):
    """Cumulative paid and case amounts at each year end, over the full 10 x 10 square."""
    np.random.seed(seed)
    for year in range(YEARS):
        for _ in range(np.random.poisson(claims)):
            start = year + np.random.random()
            size = np.exp(np.random.normal(0.0, 1.2))                       # average about 2, in today's prices
            report = start + np.random.exponential(0.5)
            wait = np.random.gamma(2.0, 0.35 + 0.30 * size**0.4)            # larger claims take longer
            left = max(change - report, 0.0)
            if faster != 1.0 and wait > left:
                wait = left + (wait - left) * faster
            close = min(report + wait, year + YEARS - 0.001)
            report = min(report, close)
            parts = 1 + np.random.poisson(1.5)
            weights = np.random.random(parts) + 0.05
            weights[parts - 1] += 1.0                                       # the last payment is the largest
            weights *= size / weights.sum()
            opinion = np.random.normal(0.0, 0.4)
            amounts = np.empty(parts)
            when = np.empty(parts)
            for k in range(parts):
                when[k] = report + (close - report) * (k + 1) / parts
                t = min(when[k], 19.999)
                amounts[k] = weights[k] * price[int(t)] * (1 + (price[int(t) + 1] / price[int(t)] - 1) * (t - int(t)))
            for lag in range(YEARS):
                end = year + lag + 1.0
                if end < report:
                    continue
                done = left_real = 0.0
                for k in range(parts):
                    if when[k] <= end:
                        done += amounts[k]
                    else:
                        left_real += weights[k]
                paid[year, lag] += done
                if end >= close:
                    case[year, lag] += done
                else:
                    doubt = (close - end) / (close - report)                # opinions get better as the claim matures
                    view = left_real * price[int(end)] * np.exp(opinion * doubt - 0.08 * doubt**2)      # at today's prices
                    case[year, lag] += done + view * (prudence if end > change else 1.0)


@njit(parallel=True, cache=True)
def _many(seeds, claims, price, faster, prudence, change):
    paid, case = np.zeros((len(seeds), YEARS, YEARS)), np.zeros((len(seeds), YEARS, YEARS))
    for s in prange(len(seeds)):
        _portfolio(seeds[s], claims, price, faster, prudence, change, paid[s], case[s])
    return paid, case


def simulate(world: World, portfolios: int = 400, claims: float = 1000.0, seed: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Full squares [portfolio, accident year, lag], past and future. The same seeds give comparable worlds."""
    price = np.concatenate([[1.0], np.cumprod(1 + np.array(world.inflation)), [np.prod(1 + np.array(world.inflation))]])
    seeds = np.random.SeedSequence(seed).generate_state(portfolios).astype(np.int64)
    return _many(seeds, claims, price, world.faster, world.prudence, world.change)
