"""Build the public page: one HTML file with its data inside, no server needed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rassid.config import EVIDENCE, ROOT
from rassid.data.panel import LAGS, Panel, load_panel
from rassid.inflation import past_inflation

OUT = ROOT / "site" / "index.html"
SHOWN = ["chain_ladder_paid", "chain_ladder_case", "bornhuetter_ferguson", "cape_cod_case", "insurer", "rassid", "rassid_assisted"]
RANGE = ("q5", "q25", "q50", "q75", "q95")


def table(name: str) -> pd.DataFrame:
    return pd.read_csv(EVIDENCE / f"{name}.csv")


def read(name: str):
    return json.loads((EVIDENCE / f"{name}.json").read_text())


def rounded(x, digits=3):
    return [round(float(v), digits) for v in x]


def paid_by_year(panel: Panel, line: str, code: int) -> list[int]:
    """Total paid by the end of each year from 1998 to 2016 on accident years 1998 to 2007, each followed for ten years."""
    row = int(np.flatnonzero((panel.insurers.line == line) & (panel.insurers.code == code))[0])
    out = []
    for year in range(1998, 2017):
        out.append(sum(panel.paid[row, w - int(panel.years[0]), min(LAGS, year - w + 1) - 1] for w in range(1998, min(year, 2007) + 1)))
    return [int(x) for x in out]


def write_history() -> None:
    """Keep the few payment histories the page draws, so that the page can be rebuilt without the source data."""
    panel = load_panel("full")
    cases = table("cases").query("valuation == 2007")
    rows = [[c.line, c.code, *paid_by_year(panel, c.line, c.code)] for c in cases.itertuples()]
    pd.DataFrame(rows, columns=["line", "code", *range(1998, 2017)]).to_csv(EVIDENCE / "page_history.csv", index=False)


def collect() -> dict:
    cases = table("cases").query("valuation == 2007").reset_index(drop=True)
    flows = table("cases_payments").query("valuation == 2007").reset_index(drop=True)
    history = table("page_history")
    if not (history.code == cases.code).all() or not (flows.code == cases.code).all():
        raise ValueError("the evidence files do not describe the same insurers")
    years = [c for c in history.columns if c not in ("line", "code")]
    steps = [c for c in flows.columns if c.startswith("y")]
    insurers = [{
        "l": c.line, "c": int(c.code), "s": int(c.size), "p": [int(x) for x in history.loc[i, years]], "n": int(c.needed),
        "b": int(c.insurer), "k": round(c.chain_ladder_case), "r": round(c.rassid), "q": [round(getattr(c, q)) for q in RANGE],
        "a": round(c.risk_adjustment), "f": [round(x) for x in flows.loc[i, steps]],
    } for i, c in enumerate(cases.itertuples())]
    summary, date = table("test_summary").set_index("method"), table("test_by_date").set_index("valuation")
    spans, by_date = table("interval_summary").set_index("method"), table("interval_by_date")
    errors = table("simulation_errors")
    alarms = table("simulation_alarms")
    market = table("lic_market").drop(columns="line").groupby("year").sum()
    deep = table("published_deep_triangle").set_index("model")
    return {
        "insurers": insurers,
        "error": {m: round(summary.relative_error[m], 3) for m in SHOWN},
        "typical": {m: round(summary.typical_error[m], 3) for m in SHOWN},
        "dates": {"v": [int(v) for v in date.index]} | {m: rounded(date[m]) for m in ("insurer", "rassid", "rassid_assisted")},
        "doubt": read("test_doubt"),
        "last": {m: round(v, 3) for m, v in table("test_summary_2007").set_index("method").relative_error.items()},
        "inside": {m: round(spans.inside_90[m], 3) for m in spans.index},
        "score": {m: round(spans.crps[m], 3) for m in spans.index},
        "inside_dates": {m: rounded(g.sort_values("valuation").inside_90) for m, g in by_date.groupby("method")},
        "worlds": {w: {r.method: round(r.bias, 3) for r in g.itertuples()} for w, g in errors.groupby("world")},
        "alarms": {w: {r.warning: round(r.alarm_rate, 3) for r in g.itertuples()} for w, g in alarms.groupby("world")},
        "warnings": read("warnings_real"),
        "late": read("still_unpaid"),
        "foresight": read("inflation_foresight_summary"),
        "lic": {int(y): {k: round(v / 1e6, 3) for k, v in row.items()} for y, row in market.iterrows()},
        "base": {line: round(past_inflation(line, 2007), 5) for line in cases.line.unique()},
        "curve": rounded(read("curve_2007"), 5)[:21],
        "deep": {m: rounded(deep.loc[m]) for m in deep.index},
        "check": read("published_check"),
    }


def build() -> Path:
    template = (Path(__file__).parent / "template.html").read_text()
    data = json.dumps(collect(), separators=(",", ":"))
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(template.replace("/*DATA*/null", data))
    return OUT
