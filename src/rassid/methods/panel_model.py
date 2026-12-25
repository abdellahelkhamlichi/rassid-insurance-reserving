"""The panel model: learn from how hundreds of insurers' past estimates were later corrected.

At a valuation date, every earlier valuation of every insurer is a lesson: what the triangle looked like then, and what the
cost turned out to be as far as anyone knows today. The model learns the correction to add to the Cape Cod estimate, as a
share of premium. Two learners are averaged: a robust linear regression per line and age, and gradient boosting.

Nothing after the valuation date is read: lessons use the latest cost known at that date, never the final one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True)
class PanelModel:
    """Everything learned, in a form that can be saved as readable text."""

    linear: list[dict]              # line, ages, columns, mean, scale, coefficients, intercept
    boosters: list[str]             # LightGBM models in text form
    boosted_columns: list[str]
    lessons: int
    learned_at: int                 # last year whose information was used

    def predict(self, table: pd.DataFrame) -> np.ndarray:
        """Expected final cost as a share of premium."""
        return table[BASE].to_numpy() + (self.linear_part(table) + self.boosted_part(table)) / 2

    def linear_part(self, table: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(table))
        for part in self.linear:
            rows = ((table.line == part["line"]) & table.age.between(*part["ages"])).to_numpy()
            if rows.any():
                x = (table.loc[rows, part["columns"]].to_numpy() - np.array(part["mean"])) / np.array(part["scale"])
                out[rows] = x @ np.array(part["coefficients"]) + part["intercept"]
        return out

    def boosted_part(self, table: pd.DataFrame) -> np.ndarray:
        x = _relative(table, self.boosted_columns)
        return sum(lgb.Booster(model_str=text).predict(x) for text in self.boosters) / len(self.boosters)

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for k, text in enumerate(self.boosters):
            (folder / f"boosted_{k}.txt").write_text(text)
        head = {"lessons": self.lessons, "learned_at": self.learned_at, "boosted_columns": self.boosted_columns, "linear": self.linear}
        (folder / "panel_model.json").write_text(json.dumps(head, indent=1))

    @classmethod
    def load(cls, folder: Path) -> PanelModel:
        head = json.loads((folder / "panel_model.json").read_text())
        texts = [path.read_text() for path in sorted(folder.glob("boosted_*.txt"))]
        return cls(head["linear"], texts, head["boosted_columns"], head["lessons"], head["learned_at"])


def fit(train: pd.DataFrame, own_opinion: bool = False, learned_at: int = 0) -> PanelModel:
    """Learn the gap between the Cape Cod estimate and the cost known later."""
    extra = OWN_OPINION if own_opinion else []
    gap = (train.target - train[BASE]).to_numpy()
    weight = (train.premium / train["size"]).to_numpy()
    return PanelModel(_fit_linear(train, gap, weight, LINEAR + extra), _fit_boosted(train, gap, weight, BOOSTED + extra), BOOSTED + extra,
                      len(train), learned_at)


def _fit_linear(train, gap, weight, columns) -> list[dict]:
    parts = []
    for line in np.unique(train.line):
        for low, high in AGES:
            rows = ((train.line == line) & train.age.between(low, high)).to_numpy()
            if rows.sum() < 60:
                continue
            x = train.loc[rows, columns].to_numpy()
            mean, scale = x.mean(0), x.std(0) + 1e-6
            model = HuberRegressor(alpha=20, epsilon=1.1, max_iter=500)
            model.fit((x - mean) / scale, gap[rows].clip(-1, 1), sample_weight=weight[rows])
            parts.append({"line": str(line), "ages": [low, high], "columns": columns, "mean": mean.tolist(), "scale": scale.tolist(),
                          "coefficients": model.coef_.tolist(), "intercept": float(model.intercept_)})
    return parts


def _relative(table: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Other estimates are given to the trees as gaps to the base estimate."""
    x = table[columns].copy()
    others = [c for c in columns if c in CLIPPED and c != BASE]
    x[others] = x[others].sub(table[BASE], axis=0)
    return x


def _fit_boosted(train, gap, weight, columns) -> list[str]:
    texts = []
    for seed in range(SEEDS):
        model = lgb.LGBMRegressor(**BOOSTING, random_state=seed)
        model.fit(_relative(train, columns), gap.clip(-1, 1), sample_weight=weight, categorical_feature=["line_code"])
        texts.append(model.booster_.model_to_string())
    return texts
