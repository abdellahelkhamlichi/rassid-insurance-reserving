"""The panel model: learn from how hundreds of insurers' past estimates were later corrected.

At a valuation date, every earlier valuation of every insurer is a lesson: what the triangle looked like then, and what the
cost turned out to be as far as anyone knows today. The model learns the correction to add to the Cape Cod estimate, as a
share of premium. Two learners are averaged: a robust linear regression per line and age, and gradient boosting.

Nothing after the valuation date is read: lessons use the latest cost known at that date, never the final one.
"""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor

from rassid.data.panel import Snapshot
from rassid.methods.classic import estimates

BASE = "cape_cod_case"
CLIPPED = ["chain_ladder_paid", "chain_ladder_case", "pooled_chain_ladder", "cape_cod_case", "cape_cod_paid", "insurer"]
LINEAR = ["log_size", "growth", "paid", "case", "chain_ladder_paid", "chain_ladder_case", "cape_cod_paid", "average_ratio"]
BOOSTED = ["age", "to_go", "log_size", "growth", "paid", "case", "open", "chain_ladder_paid", "chain_ladder_case",
           "pooled_chain_ladder", "cape_cod_case", "cape_cod_paid", "average_ratio", "line_code"]
OWN_OPINION = ["insurer", "own_ibnr", "own_revision"]       # what the insurer's actuaries think
AGES = ((1, 1), (2, 3), (4, 10))
LINE_CODES = {"comauto": 0, "medmal": 1, "othliab": 2, "ppauto": 3, "prodliab": 4, "wkcomp": 5}
BOOSTING = dict(objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=40, subsample=0.7,
                subsample_freq=1, colsample_bytree=0.6, reg_lambda=5, verbose=-1, n_jobs=2, deterministic=True, force_row_wise=True)
SEEDS = 3


def describe(snap: Snapshot, known: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """One row per insurer and accident year, in shares of premium, using the snapshot only."""
    known = known or estimates(snap)
    m, n = snap.premium.shape
    order = np.arange(n)
    premium, size = snap.premium, snap.premium.mean(1, keepdims=True)
    paid, case, booked = (snap.diagonal(x) for x in ("paid", "case", "booked"))
    revision = np.zeros(m)
    for i in range(n - 1):
        revision += snap.booked[:, i, n - 1 - i] - snap.booked[:, i, n - 2 - i]
    wide = {
        "line": np.repeat(snap.insurers.line.to_numpy()[:, None], n, 1), "code": np.repeat(snap.insurers.code.to_numpy()[:, None], n, 1),
        "year": np.repeat(snap.years[None], m, 0), "age": np.repeat((n - order)[None], m, 0), "to_go": np.repeat(order[None], m, 0),
        "premium": premium, "size": np.repeat(size, n, 1), "log_size": np.log(np.repeat(size, n, 1)), "growth": np.log(premium / size),
        "paid": paid / premium, "case": case / premium, "open": (case - paid) / premium, "own_ibnr": (booked - case) / premium,
        "average_ratio": np.repeat((known[BASE].sum(1) / premium.sum(1))[:, None], n, 1),
        "own_revision": np.repeat((revision / premium[:, :-1].sum(1))[:, None], n, 1),
    }
    wide |= {name: value / premium for name, value in known.items()}
    table = pd.DataFrame({name: value.ravel() for name, value in wide.items()})
    table[CLIPPED] = table[CLIPPED].clip(-0.5, 5)
    return table.assign(valuation=snap.valuation, line_code=table.line.map(LINE_CODES))


def lessons(past: Snapshot, table: pd.DataFrame, now: Snapshot) -> pd.DataFrame:
    """Add to a past description the latest cost known at `now`, for the accident years and insurers still visible there.

    The target stops at the oldest lag of the past triangle, because that is what the estimates aimed at.
    """
    rows = pd.MultiIndex.from_frame(now.insurers[["line", "code"]]).get_indexer(pd.MultiIndex.from_frame(table[["line", "code"]]))
    offset = table.year.to_numpy() - int(now.years[0])
    lag = np.minimum(past.n, now.valuation - table.year.to_numpy() + 1)
    return table.assign(known_lag=lag, target=_read(now, rows, offset, lag) / table.premium.to_numpy()).query("known_lag > age").dropna(
        subset=["target"])


def _read(now: Snapshot, rows, offset, lag) -> np.ndarray:
    value = np.full(len(rows), np.nan)
    use = (rows >= 0) & (offset >= 0)
    value[use] = now.booked[rows[use], offset[use], lag[use] - 1]
    return value


def fit_predict(train: pd.DataFrame, new: pd.DataFrame, own_opinion: bool = False) -> np.ndarray:
    """Expected final cost as a share of premium, for each row of `new`."""
    extra = OWN_OPINION if own_opinion else []
    gap = (train.target - train[BASE]).to_numpy()
    weight = (train.premium / train["size"]).to_numpy()
    linear = _linear(train, gap, weight, new, LINEAR + extra)
    boosted = _boosted(train, gap, weight, new, BOOSTED + extra)
    return new[BASE].to_numpy() + (linear + boosted) / 2


def _linear(train, gap, weight, new, columns) -> np.ndarray:
    out = np.zeros(len(new))
    for line in np.unique(train.line):
        for low, high in AGES:
            a = ((train.line == line) & train.age.between(low, high)).to_numpy()
            b = ((new.line == line) & new.age.between(low, high)).to_numpy()
            if a.sum() < 60 or not b.any():
                continue
            x = train.loc[a, columns].to_numpy()
            mean, scale = x.mean(0), x.std(0) + 1e-6
            model = HuberRegressor(alpha=20, epsilon=1.1, max_iter=500)
            model.fit((x - mean) / scale, gap[a].clip(-1, 1), sample_weight=weight[a])
            out[b] = model.predict((new.loc[b, columns].to_numpy() - mean) / scale)
    return out


def _boosted(train, gap, weight, new, columns) -> np.ndarray:
    def inputs(table):
        x = table[columns].copy()
        relative = [c for c in columns if c in CLIPPED and c != BASE]
        x[relative] = x[relative].sub(table[BASE], axis=0)
        return x

    out = np.zeros(len(new))
    for seed in range(SEEDS):
        model = lgb.LGBMRegressor(**BOOSTING, random_state=seed)
        model.fit(inputs(train), gap.clip(-1, 1), sample_weight=weight, categorical_feature=["line_code"])
        out += model.predict(inputs(new)) / SEEDS
    return out
