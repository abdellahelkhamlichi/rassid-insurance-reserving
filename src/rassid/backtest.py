"""Go back to each valuation date, estimate with what was known, and compare with what happened."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rassid.data.panel import Panel, Snapshot, outcome, snapshot
from rassid.methods import panel_model
from rassid.methods.classic import estimates

FIRST_LESSON = 1990           # smallest triangle used as a lesson: three accident years


def visible(panel: Panel, year: int) -> Snapshot:
    """Everything known at the end of `year` for all insurers, including accident years older than the triangle."""
    years = panel.years[panel.years <= year]
    known = np.add.outer(years, np.arange(panel.paid.shape[2])) <= year
    paid, case, booked = (np.where(known, getattr(panel, m)[:, :len(years)], np.nan) for m in ("paid", "case", "booked"))
    return Snapshot(year, panel.insurers, years, paid, case, booked, panel.premium[:, :len(years)].copy())


class History:
    """Descriptions of past valuation dates. They never change, so each is computed once."""

    def __init__(self, panel: Panel):
        self.panel, self.done = panel, {}

    def at(self, valuation: int) -> tuple[Snapshot, pd.DataFrame]:
        if valuation not in self.done:
            snap = snapshot(self.panel, valuation)
            self.done[valuation] = (snap, panel_model.describe(snap, estimates(snap)))
        return self.done[valuation]

    def lessons(self, known_at: int, last_valuation: int | None = None) -> pd.DataFrame:
        """Past triangles with the cost known at the end of `known_at`."""
        seen = visible(self.panel, known_at)
        dates = range(FIRST_LESSON, (last_valuation or known_at - 1) + 1)
        return pd.concat([panel_model.lessons(*self.at(u), seen) for u in dates], ignore_index=True)


def predict_all(history: History, valuation: int) -> pd.DataFrame:
    """Every method's estimate for each insurer and accident year at one valuation date. No outcome in here."""
    now, new = history.at(valuation)
    train = history.lessons(valuation)
    known = estimates(now)
    for name, own_opinion in (("rassid", False), ("rassid_assisted", True)):
        model = panel_model.fit(train, own_opinion, valuation)
        known[name] = model.predict(new).reshape(now.premium.shape) * now.premium
    table = new[["valuation", "line", "code", "year", "age", "premium", "size"]].copy()
    table["paid_to_date"] = now.diagonal("paid").ravel()
    for name, value in known.items():
        table[name] = value.ravel()
    return table


def run(panel: Panel, valuations) -> pd.DataFrame:
    """Predictions with the real outcome beside them."""
    history, parts = History(panel), []
    for v in valuations:
        table = predict_all(history, v)
        snap = history.at(v)[0]
        parts.append(table.assign(final=outcome(panel, snap).ravel(), final_paid=outcome(panel, snap, "paid").ravel()))
    return pd.concat(parts, ignore_index=True)
