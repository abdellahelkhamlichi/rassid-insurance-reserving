"""Bootstrap of the over-dispersed Poisson model (England and Verrall, 2002).

It redraws the past with the residuals of the chain-ladder, refits the factors on each redrawn past, and adds the randomness
of the payments still to come. The result is a full distribution of the reserve, not a single number.
"""

from __future__ import annotations

import numpy as np
from numba import njit, prange

from rassid.methods.chain_ladder import factors


def _backfit(tri: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Expected increments of the past: divide the latest known amount back through the factors."""
    m, n, _ = tri.shape
    fitted = np.full_like(tri, np.nan)
    for i in range(n):
        last = n - 1 - i
        fitted[:, i, last] = tri[:, i, last]
        for j in range(last - 1, -1, -1):
            fitted[:, i, j] = np.divide(fitted[:, i, j + 1], f[:, j], out=np.zeros(m), where=f[:, j] > 0)
    return np.diff(fitted, axis=2, prepend=0)


@njit(cache=True)
def _simulate_one(mean, resid, phi, sims, seed, out):
    np.random.seed(seed)
    n = mean.shape[0]
    pool = np.empty(n * n)
    k = 0
    for i in range(n):
        for j in range(n - i):
            pool[k] = resid[i, j]
            k += 1
    cum = np.zeros((n, n))
    for s in range(sims):
        for i in range(n):
            total = 0.0
            for j in range(n - i):
                total += mean[i, j] + pool[np.random.randint(k)] * np.sqrt(abs(mean[i, j]))
                cum[i, j] = total
        reserve = 0.0
        level = np.empty(n)
        for i in range(n):
            level[i] = cum[i, n - 1 - i]
        for j in range(1, n):
            a = b = 0.0
            for i in range(n - j):
                a += cum[i, j - 1]
                b += cum[i, j]
            f = b / a if a > 0 else 1.0
            for i in range(n - j, n):
                step = level[i] * (f - 1.0)
                level[i] += step
                size = abs(step)
                if size > 1e-9 and phi > 0:
                    draw = np.random.gamma(size / phi, phi)
                    reserve += draw if step > 0 else draw - 2 * size
                else:
                    reserve += step
        out[s] = reserve


@njit(parallel=True, cache=True)
def _simulate(mean, resid, phi, sims, seeds):
    out = np.empty((mean.shape[0], sims))
    for t in prange(mean.shape[0]):
        _simulate_one(mean[t], resid[t], phi[t], sims, seeds[t], out[t])
    return out


def odp_bootstrap(tri: np.ndarray, sims: int = 10_000, seed: int = 1) -> np.ndarray:
    """Simulated reserves: [insurer, sims]. One seed per triangle, so the result does not depend on the order."""
    _, n, _ = tri.shape
    mean = _backfit(tri, factors(tri))
    known = ~np.isnan(tri)
    paid = np.diff(np.where(known, tri, 0), axis=2, prepend=0)
    size = np.sqrt(np.abs(np.where(known, mean, 0)))
    resid = np.divide(np.where(known, paid - np.nan_to_num(mean), 0), size, out=np.zeros_like(size), where=size > 1e-9)
    cells = known[0].sum()
    freedom = cells - (2 * n - 1)
    phi = (resid**2).sum((1, 2)) / freedom
    resid *= np.sqrt(cells / freedom)
    seeds = np.random.SeedSequence(seed).generate_state(tri.shape[0]).astype(np.int64)
    return _simulate(np.nan_to_num(mean), resid, phi, sims, seeds)
