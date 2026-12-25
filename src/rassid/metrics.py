"""How good was a reserve? Always on the total of an insurer, line and valuation date."""

from __future__ import annotations

import numpy as np
import pandas as pd

METHODS = ["chain_ladder_paid", "chain_ladder_case", "bornhuetter_ferguson", "pooled_chain_ladder", "cape_cod_paid",
           "cape_cod_case", "insurer", "rassid", "rassid_assisted"]
REFERENCE = "chain_ladder_case"


def reserves(table: pd.DataFrame, methods=None, first_year: int | None = None) -> pd.DataFrame:
    """Reserve by method (estimate minus what is already paid) and the reserve that was really needed."""
    methods = [m for m in (methods or METHODS) if m in table]
    if first_year:
        table = table[table.year >= first_year]
    amounts = table[methods + ["final"]].sub(table.paid_to_date, axis=0).rename(columns={"final": "needed"})
    keys = ["valuation", "line", "code"]
    return pd.concat([table[keys + ["size"]], amounts], axis=1).groupby(keys, as_index=False).agg(
        {"size": "first", **{m: "sum" for m in methods}, "needed": "sum"})


def relative_error(res: pd.DataFrame, methods=None) -> pd.DataFrame:
    """Mean absolute error in shares of annual premium, divided by that of the case chain-ladder.

    Computed for each line and valuation date, then averaged over dates. Below 1 is better than chain-ladder.
    """
    methods = [m for m in (methods or METHODS) if m in res]
    error = res[methods].sub(res.needed, axis=0).abs().div(res["size"], axis=0)
    cell = error.groupby([res.line, res.valuation]).mean()
    return cell.div(cell[REFERENCE], axis=0)


def summary(res: pd.DataFrame, methods=None) -> pd.DataFrame:
    methods = [m for m in (methods or METHODS) if m in res]
    skill = relative_error(res, methods)
    gap = res[methods].sub(res.needed, axis=0)
    share = gap.abs().div(res.needed.abs().replace(0, np.nan), axis=0)
    return pd.DataFrame({
        "relative_error": skill.groupby("line").mean().mean(),
        "typical_error": share.median(),
        "bias": gap.sum() / res.needed.sum(),
        "dates_better_than_chain_ladder": (skill.groupby("valuation").mean() < 1).mean(),
    })
