"""Chain-ladder and Mack's formulas, for many triangles at once.

A triangle holds cumulative amounts: rows are accident years, columns are development lags, unknown cells are NaN.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def link_sums(tri: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For each step between two lags: sum of starting amounts, sum of ending amounts, number of links."""
    start, end = tri[:, :, :-1], tri[:, :, 1:]
    known = ~np.isnan(end)
    return (np.where(known, start, 0).sum(1), np.where(known, end, 0).sum(1), known.sum(1))


def factors(tri: np.ndarray) -> np.ndarray:
    """Volume-weighted development factors: [insurer, n - 1]. A step without volume gets 1."""
    start, end, _ = link_sums(tri)
    return np.divide(end, start, out=np.ones_like(end), where=start > 0)


def complete(tri: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Fill the unknown cells by applying the factors one step after the other."""
    full = tri.copy()
    for j in range(1, tri.shape[2]):
        unknown = np.isnan(full[:, :, j])
        full[:, :, j] = np.where(unknown, full[:, :, j - 1] * f[:, None, j - 1], full[:, :, j])
    return full


@dataclass(frozen=True)
class Mack:
    full: np.ndarray                # completed triangles
    factors: np.ndarray
    sigma2: np.ndarray
    ultimate: np.ndarray            # [insurer, n]
    se: np.ndarray                  # standard error of each accident year
    total_se: np.ndarray            # standard error of the sum over accident years


def mack(tri: np.ndarray) -> Mack:
    """Mack (1993): the chain-ladder estimate and its standard error, without assuming a distribution."""
    m, n, _ = tri.shape
    f = factors(tri)
    start, end = tri[:, :, :-1], tri[:, :, 1:]
    known = ~np.isnan(end) & (start > 0)
    ratio = np.divide(end, start, out=np.zeros_like(end), where=known)
    links = known.sum(1)
    spread = np.where(known, start * (ratio - f[:, None, :]) ** 2, 0).sum(1)
    sigma2 = np.divide(spread, links - 1, out=np.zeros_like(spread), where=links > 1)
    # The last step has one link only. Mack's rule extends the decrease of the two steps before it.
    a, b = sigma2[:, -3], sigma2[:, -2]
    sigma2[:, -1] = np.minimum(np.divide(b**2, a, out=np.zeros_like(a), where=a > 0), np.minimum(a, b))

    full = complete(tri, f)
    volume = np.where(known, start, 0).sum(1)
    part = np.divide(sigma2, f**2, out=np.zeros_like(f), where=f != 0)
    se2 = np.zeros((m, n))
    cross = np.zeros(m)
    for i in range(1, n):
        steps = range(n - 1 - i, n - 1)
        estimation = np.zeros(m)
        for j in steps:
            c = np.maximum(full[:, i, j], 1e-9)
            e = np.divide(part[:, j], volume[:, j], out=np.zeros(m), where=volume[:, j] > 0)
            se2[:, i] += part[:, j] / c + e
            estimation += e
        cross += 2 * full[:, i, -1] * full[:, i + 1:, -1].sum(1) * estimation
    se2 *= full[:, :, -1] ** 2
    return Mack(full, f, sigma2, full[:, :, -1], np.sqrt(se2), np.sqrt(np.maximum(se2.sum(1) + cross, 0)))
