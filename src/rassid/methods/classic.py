"""Actuarial estimates of the final cost, for every insurer of a snapshot at once.

Each function returns [insurer, accident year]: the total cost expected once the oldest lag of the triangle is reached,
in thousand dollars. "Case" means paid plus case reserves. The insurer's own estimate is included as a competitor.
"""

from __future__ import annotations

import numpy as np

from rassid.data.panel import Snapshot
from rassid.methods.chain_ladder import complete, factors

DECAY = 0.75          # weight of an accident year one year away when a loss ratio is estimated
OWN_SHARE = 0.5       # share of the insurer's own loss ratio, the rest comes from its line of business
POWER = 0.5           # volume weight in the credibility formula: large insurers are not as stable as their size suggests


def _by_line(snap: Snapshot):
    line = snap.insurers.line.to_numpy()
    for name in np.unique(line):
        yield line == name


def tail(snap: Snapshot, measure: str) -> np.ndarray:
    """What is left after the last lag: booked over paid (or case) for the oldest year, one ratio per line."""
    last = snap.n - 1
    ratio = np.ones(len(snap.insurers))
    for rows in _by_line(snap):
        ratio[rows] = snap.booked[rows, 0, last].sum() / getattr(snap, measure)[rows, 0, last].sum()
    return ratio


def chain_ladder(snap: Snapshot, measure: str) -> np.ndarray:
    tri = getattr(snap, measure)
    return complete(tri, factors(tri))[:, :, -1] * tail(snap, measure)[:, None]


def pooled_factors(snap: Snapshot, measure: str) -> np.ndarray:
    """Development factors shrunk towards the line of business (Buhlmann-Straub; Gisler and Wuthrich, 2008).

    An insurer keeps its own factor when it is precise, and borrows from its peers when it is not.
    """
    tri = getattr(snap, measure)
    start, end = tri[:, :, :-1], tri[:, :, 1:]
    known = ~np.isnan(end) & (start > 0)
    weight = np.where(known, np.abs(np.nan_to_num(start)) ** POWER, 0)
    ratio = np.clip(np.divide(end, start, out=np.zeros_like(end), where=known), 0, 20)
    volume = weight.sum(1)
    own = np.divide((weight * ratio).sum(1), volume, out=np.ones_like(volume), where=volume > 0)
    result = own.copy()
    for rows in _by_line(snap):
        noise = 0.0
        for j in range(own.shape[1]):
            use = volume[rows, j] > 0
            if use.sum() < 4:
                continue
            w, f = volume[rows, j][use], own[rows, j][use]
            freedom = np.maximum(known[rows, :, j].sum(1) - 1, 0).sum()
            if freedom > 0:             # the last step has one link per insurer: keep the noise of the step before
                noise = (weight[rows, :, j] * (ratio[rows, :, j] - own[rows, j][:, None]) ** 2).sum() / freedom
            centre, spread = _credibility(w, f, noise)
            share = np.zeros(rows.sum())
            share[use] = w / (w + noise / spread)
            result[rows, j] = share * np.where(use, own[rows, j], 0) + (1 - share) * centre
    return result


def _credibility(w: np.ndarray, f: np.ndarray, noise: float) -> tuple[float, float]:
    """Common mean and between-insurer variance."""
    count, total = len(f), w.sum()
    centre = (w * f).sum() / total
    scale = (count - 1) / count / (w / total * (1 - w / total)).sum()
    spread = max(scale * ((w * (f - centre) ** 2).sum() * count / (count - 1) / total - count * noise / total), 1e-8)
    for _ in range(20):
        share = w / (w + noise / spread)
        centre = (share * f).sum() / share.sum()
        update = max((share * (f - centre) ** 2).sum() / (count - 1), 1e-10)
        if abs(update - spread) < 1e-10:
            break
        spread = update
    return centre, spread


def still_to_come(snap: Snapshot, measure: str, f: np.ndarray) -> np.ndarray:
    """Final cost divided by the latest known amount, for each accident year."""
    ones = np.ones((len(f), 1))
    return np.cumprod(np.concatenate([ones, f[:, ::-1]], axis=1), axis=1) * tail(snap, measure)[:, None]


def cape_cod(snap: Snapshot, measure: str, f: np.ndarray | None = None) -> np.ndarray:
    """Known amount plus the expected rest, premium x loss ratio x share still to come.

    The loss ratio mixes the insurer's own recent years with its line of business, so one odd year moves little.
    """
    to_go = still_to_come(snap, measure, pooled_factors(snap, measure) if f is None else f)
    latest = snap.diagonal(measure)
    used = snap.premium / to_go
    years = np.arange(snap.n)
    near = DECAY ** np.abs(np.subtract.outer(years, years))
    cost, exposure = latest @ near.T, used @ near.T
    size = snap.premium.mean(1, keepdims=True)
    peers = np.zeros_like(cost)
    for rows in _by_line(snap):
        peers[rows] = (cost[rows] / size[rows]).sum(0) / (exposure[rows] / size[rows]).sum(0)
    ratio = OWN_SHARE * cost / exposure + (1 - OWN_SHARE) * peers
    return latest + (1 - 1 / to_go) * snap.premium * ratio


def bornhuetter_ferguson(snap: Snapshot, measure: str) -> np.ndarray:
    """Bornhuetter-Ferguson with the insurer's own factors and the loss ratio of its line as the prior opinion."""
    to_go = np.maximum(still_to_come(snap, measure, factors(getattr(snap, measure))), 1e-6)
    latest = snap.diagonal(measure)
    prior = np.zeros(len(latest))
    for rows in _by_line(snap):
        prior[rows] = latest[rows].sum() / (snap.premium[rows] / to_go[rows]).sum()
    return latest + (1 - 1 / to_go) * snap.premium * prior[:, None]


def estimates(snap: Snapshot) -> dict[str, np.ndarray]:
    """All estimates that need no training."""
    pooled = pooled_factors(snap, "case")
    return {
        "chain_ladder_paid": chain_ladder(snap, "paid"),
        "chain_ladder_case": chain_ladder(snap, "case"),
        "bornhuetter_ferguson": bornhuetter_ferguson(snap, "case"),
        "pooled_chain_ladder": complete(snap.case, pooled)[:, :, -1] * tail(snap, "case")[:, None],
        "cape_cod_case": cape_cod(snap, "case", pooled),
        "cape_cod_paid": cape_cod(snap, "paid"),
        "insurer": snap.diagonal("booked"),
    }
