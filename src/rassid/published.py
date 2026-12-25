"""Can our code reproduce results printed by others? Checked insurer by insurer before trusting any comparison."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm

from rassid.backtest import History
from rassid.data.panel import Panel, snapshot
from rassid.data.source import fetch
from rassid.methods import panel_model
from rassid.methods.bootstrap import odp_bootstrap
from rassid.methods.chain_ladder import mack
from rassid.methods.classic import estimates, tail

LINES = {"CA": "comauto", "PA": "ppauto", "WC": "wkcomp", "OL": "othliab"}

# DeepTriangle (Kuo, 2019), table 1: mean absolute percentage error of the total paid at lag 10, 50 insurers per line, and the
# insurers it used. Numbers and codes are read from github.com/kasaai/deeptriangle at commit ab2dd55.
DEEP_TRIANGLE = {
    "Mack chain-ladder, as published": {"comauto": 0.060, "othliab": 0.134, "ppauto": 0.038, "wkcomp": 0.053},
    "AutoML, as published": {"comauto": 0.068, "othliab": 0.142, "ppauto": 0.036, "wkcomp": 0.067},
    "DeepTriangle, as published": {"comauto": 0.043, "othliab": 0.109, "ppauto": 0.025, "wkcomp": 0.046},
}
CODES = {
    "comauto": [
        353, 388, 620, 833, 1066, 1090, 1538, 1767, 2135, 2208, 2623, 2712, 3240, 3492, 4839, 5185, 6408, 6459, 6947, 7080,
        8427, 10022, 10308, 11037, 11118, 13420, 13439, 13641, 13889, 14044, 14176, 14257, 14320, 14974, 15199, 18163, 18767,
        19020, 21270, 25275, 27022, 27065, 29440, 31550, 32301, 34606, 35483, 37036, 38733, 44598],
    "othliab": [
        620, 669, 671, 683, 715, 833, 1538, 1767, 2003, 2135, 2143, 2208, 3240, 5185, 5320, 6459, 6947, 7625, 10657, 13501,
        13919, 13994, 14044, 14176, 14257, 14370, 14915, 15113, 15148, 15210, 15571, 17043, 17450, 17493, 18163, 18686,
        24830, 26797, 27065, 28550, 30449, 30651, 32301, 33049, 36315, 38733, 41068, 41580, 42439, 43354],
    "ppauto": [
        353, 388, 620, 692, 715, 1066, 1090, 1538, 1767, 2003, 2143, 3240, 4839, 5185, 6947, 7080, 8427, 8559, 10022, 13420,
        13439, 13501, 13528, 13587, 13595, 13641, 13889, 14044, 14176, 14257, 14311, 14443, 15199, 15393, 15660, 16373,
        16799, 18163, 18791, 23574, 25275, 27022, 27065, 27499, 27766, 29440, 31550, 34509, 34592, 34606],
    "wkcomp": [
        86, 337, 353, 388, 671, 715, 1252, 1538, 1767, 2135, 2712, 3034, 3240, 5185, 6408, 6807, 7080, 8559, 8672, 9466,
        10385, 10699, 11347, 11703, 13439, 13528, 14176, 14320, 14508, 14974, 15148, 15199, 15334, 18309, 18538, 18767,
        18791, 21172, 23108, 26433, 27529, 30589, 32875, 33499, 34576, 35408, 37370, 38687, 38733, 41300],
}


def book(panel: Panel, sheet: str) -> tuple[pd.DataFrame, np.ndarray]:
    """One sheet of published results, and the rows of the panel it speaks of."""
    page = pd.read_excel(fetch("published")["Model_Output.xlsx"], sheet_name=sheet)
    key = pd.MultiIndex.from_frame(panel.insurers[["line", "code"]])
    return page, key.get_indexer(pd.MultiIndex.from_arrays([page.Line.map(LINES), page.Group]))


def meyers(panel: Panel) -> pd.DataFrame:
    """Mack and bootstrap on the 200 triangles of Meyers (2019): estimate, standard error, percentile of the outcome."""
    snap = snapshot(panel, 1997, eligible_only=False)
    rows = []
    for sheet, measure, names in (("Mack Paid", "paid", ("Mack.Estimate", "Mack.SE", "Pct.Mack")),
                                  ("Mack Incurred", "case", ("Mack.Estimate", "Mack.SE", "Pct.Mack")),
                                  ("ODP", "paid", ("ODP.Estimate", "ODP.SE", "ODP.Percentile"))):
        page, pick = book(panel, sheet)
        tri = np.maximum(getattr(snap, measure)[pick], 1)                  # the author replaces amounts below 1 by 1
        actual = getattr(panel, measure)[pick][:, :, -1].sum(1)
        if sheet == "ODP":
            order = np.arange(10)
            total = odp_bootstrap(tri, 10_000, seed=1) + tri[:, order, 9 - order].sum(1)[:, None]
            estimate, error, place = total.mean(1), total.std(1), 100 * (total <= actual[:, None]).mean(1)
        else:
            fit = mack(tri)
            estimate, error = fit.ultimate.sum(1), fit.total_se
            sigma2 = np.log1p((error / estimate) ** 2)
            place = 100 * norm.cdf((np.log(np.maximum(actual, 1)) - np.log(estimate) + sigma2 / 2) / np.sqrt(sigma2))
        rows.append(pd.DataFrame({"method": sheet, "line": page.Line.map(LINES), "code": page.Group, "estimate": estimate,
                                  "published_estimate": page[names[0]], "error": error, "published_error": page[names[1]],
                                  "percentile": place, "published_percentile": page[names[2]]}))
    return pd.concat(rows, ignore_index=True)


def deep_triangle(panel: Panel) -> pd.DataFrame:
    """Same 200 triangles, same measure as the neural-network paper. 1997 is one of our design dates, so this is not a blind test."""
    codes = [(line, code) for line, group in CODES.items() for code in group]
    pick = pd.MultiIndex.from_frame(panel.insurers[["line", "code"]]).get_indexer(pd.MultiIndex.from_tuples(codes))
    snap = snapshot(panel, 1997, eligible_only=False).take(pick)
    known, table = estimates(snap), None
    table = panel_model.describe(snap, known)
    history = History(panel)
    known["rassid"] = panel_model.fit(history.lessons(1997)).predict(table).reshape(snap.premium.shape) * snap.premium
    actual = panel.paid[pick][:, :, -1].sum(1)
    out = {}
    for name, label in (("chain_ladder_paid", "Mack chain-ladder, our code"), ("rassid", "RASSID panel model")):
        paid = known[name] / tail(snap, "paid")[:, None]                  # from final cost to paid at lag 10
        paid[:, 0] = snap.paid[:, 0, -1]
        gap = pd.Series(np.abs(paid.sum(1) / actual - 1)).groupby(snap.insurers.line).mean()
        out[label] = gap.to_dict()
    return pd.DataFrame(DEEP_TRIANGLE | out).T[["ppauto", "comauto", "wkcomp", "othliab"]]
