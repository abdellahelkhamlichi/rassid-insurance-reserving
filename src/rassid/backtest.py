"""Go back to each valuation date, estimate with what was known, and compare with what happened."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rassid.data.panel import Panel, Snapshot, outcome, snapshot
from rassid.methods import panel_model
from rassid.methods.classic import estimates

FIRST_LESSON = 1990           # smallest triangle used as a lesson: three accident years


def visible(panel: Panel, now: Snapshot) -> Snapshot:
    """Everything known at the valuation date for all insurers and accident years, including years older than the triangle."""
    years = panel.years[panel.years <= now.valuation]
    known = np.add.outer(years, np.arange(panel.paid.shape[2])) <= now.valuation
    paid, case, booked = (np.where(known, getattr(panel, m)[:, :len(years)], np.nan) for m in ("paid", "case", "booked"))
    return Snapshot(now.valuation, panel.insurers, years, paid, case, booked, panel.premium[:, :len(years)].copy())


def predict_all(panel: Panel, valuation: int, history: dict | None = None) -> pd.DataFrame:
    """Every method's estimate for each insurer and accident year at one valuation date. No outcome in here.

    `history` keeps the descriptions of earlier valuation dates, which never change, to avoid computing them again.
    """
    history = {} if history is None else history
    for u in range(FIRST_LESSON, valuation + 1):
        if u not in history:
            snap = snapshot(panel, u)
            history[u] = (snap, panel_model.describe(snap, estimates(snap)))
    now, new = history[valuation]
    seen = visible(panel, now)
    train = pd.concat([panel_model.lessons(*history[u], seen) for u in range(FIRST_LESSON, valuation)], ignore_index=True)
    known = estimates(now)
    known["rassid"] = panel_model.fit_predict(train, new).reshape(now.premium.shape) * now.premium
    known["rassid_assisted"] = panel_model.fit_predict(train, new, own_opinion=True).reshape(now.premium.shape) * now.premium
    table = new[["valuation", "line", "code", "year", "age", "premium", "size"]].copy()
    table["paid_to_date"] = now.diagonal("paid").ravel()
    for name, value in known.items():
        table[name] = value.ravel()
    return table


def run(panel: Panel, valuations) -> pd.DataFrame:
    """Predictions with the real outcome beside them."""
    history: dict = {}
    parts = []
    for v in valuations:
        table = predict_all(panel, v, history)
        snap = history[v][0]
        parts.append(table.assign(final=outcome(panel, snap).ravel(), final_paid=outcome(panel, snap, "paid").ravel()))
    return pd.concat(parts, ignore_index=True)
