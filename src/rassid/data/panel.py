"""The panel of insurers, and what was known at each valuation date.

Everything a method may use goes through `Snapshot`, which holds only cells already observed at the valuation date.
Outcomes are read separately by `outcome`. A test changes every future cell and checks that no estimate moves.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from rassid.config import settings
from rassid.data.source import fetch

FIRST_YEAR = 1988
LAGS = 10
MEASURES = {"IncurLoss": "booked", "CumPaidLoss": "paid", "BulkLoss": "bulk", "EarnedPremNet": "premium"}


@dataclass(frozen=True)
class Panel:
    """Cumulative amounts by insurer, accident year and development lag, in thousand dollars."""

    insurers: pd.DataFrame          # line, code, name; one row per insurer and line
    years: np.ndarray               # accident years
    paid: np.ndarray                # [insurer, accident year, lag] paid so far
    booked: np.ndarray              # paid + case reserves + the insurer's own provision for the rest
    case: np.ndarray                # paid + case reserves only
    premium: np.ndarray             # [insurer, accident year] net earned premium


@dataclass(frozen=True)
class Snapshot:
    """Triangles as they stood at the end of year `valuation`. Unknown cells are NaN."""

    valuation: int
    insurers: pd.DataFrame
    years: np.ndarray
    paid: np.ndarray                # [insurer, n, n]
    case: np.ndarray
    booked: np.ndarray
    premium: np.ndarray             # [insurer, n]

    @property
    def n(self) -> int:
        return self.paid.shape[1]

    def diagonal(self, measure: str) -> np.ndarray:
        """Latest known value of each accident year: [insurer, n]."""
        i = np.arange(self.n)
        return getattr(self, measure)[:, i, self.n - 1 - i]

    def take(self, rows) -> Snapshot:
        return Snapshot(self.valuation, self.insurers.loc[rows].reset_index(drop=True), self.years, self.paid[rows],
                        self.case[rows], self.booked[rows], self.premium[rows])


def _read_design() -> pd.DataFrame:
    frames = []
    for name, path in fetch("design").items():
        frame = pd.read_csv(path)
        frame.columns = [c.rsplit("_", 1)[0] if c.rsplit("_", 1)[0] in MEASURES else c for c in frame.columns]
        frames.append(frame.assign(LOB=name.split("_")[0]))
    return pd.concat(frames, ignore_index=True)


def _read_test() -> pd.DataFrame:
    return pd.read_csv(next(iter(fetch("test").values()))).rename(columns={"IncurredLosses": "IncurLoss"})


def load_panel(which: str = "design") -> Panel:
    """`design` reads accident years 1988-1997 only; `full` adds 1998-2007 for the same insurers."""
    if which not in ("design", "full"):
        raise ValueError(which)
    long = _read_design()
    if which == "full":
        new = _read_test()
        complete = new.groupby(["LOB", "GRCODE"]).size() == 100
        new = new.set_index(["LOB", "GRCODE"]).loc[complete[complete].index].reset_index()
        both = pd.MultiIndex.from_frame(long[["LOB", "GRCODE"]]).unique().intersection(
            pd.MultiIndex.from_frame(new[["LOB", "GRCODE"]]).unique())
        long = pd.concat([long, new], ignore_index=True).set_index(["LOB", "GRCODE"]).loc[both].reset_index()
    return _to_panel(long)


def _to_panel(long: pd.DataFrame) -> Panel:
    long = long.sort_values(["LOB", "GRCODE", "AccidentYear", "DevelopmentLag"], kind="stable")
    if long.duplicated(["LOB", "GRCODE", "AccidentYear", "DevelopmentLag"]).any():
        raise ValueError("the same cell appears twice")
    insurers = long[["LOB", "GRCODE", "GRNAME"]].drop_duplicates(["LOB", "GRCODE"]).reset_index(drop=True)
    insurers.columns = ["line", "code", "name"]
    years = np.sort(long.AccidentYear.unique())
    shape = (len(insurers), len(years), LAGS)
    if len(long) != np.prod(shape):
        raise ValueError(f"{len(long)} cells found, {np.prod(shape)} expected")
    cube = {new: long[old].to_numpy(float).reshape(shape) for old, new in MEASURES.items()}
    if not (np.ptp(cube["premium"], axis=2) == 0).all():
        raise ValueError("the premium of an accident year changes with development")
    return Panel(insurers, years, cube["paid"], cube["booked"], cube["booked"] - cube["bulk"], cube["premium"][:, :, 0])


def snapshot(panel: Panel, valuation: int, eligible_only: bool = True) -> Snapshot:
    """What was known at the end of `valuation`: the last ten accident years, or fewer at the start of the data."""
    n = min(LAGS, valuation - int(panel.years[0]) + 1)
    first = valuation - n + 1 - int(panel.years[0])
    rows = slice(first, first + n)
    if n < 3 or first + n > len(panel.years):
        raise ValueError(f"no triangle can be built at {valuation}")
    known = np.add.outer(np.arange(n), np.arange(n)) < n
    paid, case, booked = (np.where(known, getattr(panel, m)[:, rows, :n], np.nan) for m in ("paid", "case", "booked"))
    snap = Snapshot(valuation, panel.insurers, panel.years[rows], paid, case, booked, panel.premium[:, rows].copy())
    return snap.take(eligible(snap)) if eligible_only else snap


def eligible(snap: Snapshot) -> np.ndarray:
    """Insurers with a usable history, judged only on what the snapshot contains."""
    rule = settings()["eligibility"]
    median = np.median(snap.premium, axis=1, keepdims=True)
    writes = (snap.premium > 0).all(1) & (snap.premium.mean(1) >= rule["min_average_premium"])
    steady = ((snap.premium <= rule["max_premium_jump"] * median) & (snap.premium >= median / rule["max_premium_jump"])).all(1)
    later = snap.paid[:, :, 1:]
    pays = np.where(np.isnan(later), np.inf, later).min(axis=(1, 2)) > 0
    return writes & steady & pays


def outcome(panel: Panel, snap: Snapshot, measure: str = "booked", lag: int | None = None) -> np.ndarray:
    """What the accident years of a snapshot had reached at a later lag: [insurer, n]. Never given to a method."""
    lag = lag or snap.n
    key = pd.MultiIndex.from_frame(panel.insurers[["line", "code"]])
    rows = key.get_indexer(pd.MultiIndex.from_frame(snap.insurers[["line", "code"]]))
    first = int(snap.years[0] - panel.years[0])
    return getattr(panel, measure)[rows, first:first + snap.n, lag - 1]
