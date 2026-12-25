"""Is the complicated learner worth it? Regression, trees and their average on the design dates (older file only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from rassid.backtest import History
from rassid.data.panel import load_panel, outcome
from rassid.methods import panel_model
from rassid.metrics import relative_error, reserves
from rassid.pipeline import DESIGN_DATES, save

if __name__ == "__main__":
    panel = load_panel("design")
    history, parts = History(panel), []
    for v in DESIGN_DATES:
        snap, table = history.at(v)
        model = panel_model.fit(history.lessons(v))
        base, premium = table[panel_model.BASE].to_numpy(), table.premium.to_numpy()
        ways = {"regression": base + model.linear_part(table), "trees": base + model.boosted_part(table), "average": model.predict(table)}
        parts.append(table[["valuation", "line", "code", "year", "size"]].assign(
            paid_to_date=snap.diagonal("paid").ravel(), final=outcome(panel, snap).ravel(),
            chain_ladder_case=table.chain_ladder_case * premium, **{k: x * premium for k, x in ways.items()}))
    res = reserves(pd.concat(parts), ["chain_ladder_case", "regression", "trees", "average"])
    result = relative_error(res, ["chain_ladder_case", "regression", "trees", "average"]).groupby("line").mean().mean()
    save("design_learners", {k: float(np.round(result[k], 4)) for k in ("regression", "trees", "average")})
    print(result)
