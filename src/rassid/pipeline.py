"""Rebuild every number shown in the documentation and on the page. `rassid run` takes a few minutes on two cores."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from rassid import cashflows, inflation, intervals, metrics, published
from rassid.backtest import History, run
from rassid.config import EVIDENCE, ROOT, settings
from rassid.data.panel import Panel, Snapshot, load_panel, outcome, snapshot
from rassid.diagnostics import calendar_drift, disagreement, settlement_drift
from rassid.ifrs17.curve import year_end_factors
from rassid.ifrs17.lic import liability, movement
from rassid.intervals import LEVELS, Calibration
from rassid.methods import panel_model
from rassid.methods.classic import tail
from rassid.sim import experiment
from rassid.site.build import write_history

DESIGN_DATES = range(1993, 1998)
TEST_DATES = range(1998, 2008)
MODELS = ROOT / "artifacts" / "models"
KEYS = ["valuation", "line", "code"]
SHOWN = (0.05, 0.25, 0.5, 0.75, 0.95)


def save(name: str, value) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    if isinstance(value, pd.DataFrame):
        value.to_csv(EVIDENCE / f"{name}.csv", index=False, float_format="%.6g")
    else:
        (EVIDENCE / f"{name}.json").write_text(json.dumps(_plain(value), indent=1) + "\n")


def _plain(x):
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, list | tuple | np.ndarray):
        return [_plain(v) for v in x]
    if isinstance(x, float | np.floating):
        return float(f"{x:.6g}")
    return x.item() if isinstance(x, np.generic) else x


def _write_calibration(name: str, calibration: Calibration) -> None:
    """Six significant digits: enough, and identical from one machine to another."""
    (MODELS / f"{name}.json").write_text(json.dumps(_plain(calibration.to_dict()), indent=1) + "\n")


def step_published(design: Panel) -> None:
    table = published.meyers(design)
    save("published_meyers", table)
    gap = (table.percentile - table.published_percentile).abs()
    save("published_check", {m: {"triangles": len(g), "within_2_points": int((g < 2).sum()), "median_gap": g.median()}
                             for m, g in gap.groupby(table.method)})
    deep = published.deep_triangle(design)
    save("published_deep_triangle", deep.assign(average=deep.mean(axis=1)).rename_axis("model").reset_index())


def step_design(design: Panel) -> tuple[Calibration, pd.DataFrame]:
    """Repeat the design-phase result and the interval formula, from the older file alone."""
    res = metrics.reserves(run(design, DESIGN_DATES))
    save("design_summary", metrics.summary(res).rename_axis("method").reset_index())
    calibration = intervals.calibrate(res)
    MODELS.mkdir(parents=True, exist_ok=True)
    _write_calibration("interval", calibration)
    return calibration, res


def step_why_too_narrow(design: pd.DataFrame, table: pd.DataFrame) -> None:
    """The frozen range failed. Was it the short triangles of the design dates, or did the errors themselves grow?"""
    new = metrics.reserves(table[table.valuation >= 1998])
    full = intervals.calibrate(design[design.valuation == 1997])                  # the only design date with ten accident years
    inside = intervals.covers(full.quantiles(new.line, new["size"], new.rassid), new.needed.to_numpy())
    miss = lambda res: float(((res.rassid - res.needed).abs() / res["size"]).median())  # noqa: E731
    save("interval_failure", {"inside_90_if_calibrated_on_full_triangles_only": inside.mean(), "typical_error_design": miss(design),
                              "typical_error_test": miss(new), "typical_error_2001": miss(new[new.valuation == 2001])})


def step_accuracy(table: pd.DataFrame) -> None:
    """The two tables announced in the protocol, plus the size of the doubt around them."""
    new = metrics.reserves(table[table.valuation >= 1998], first_year=1998)
    last = metrics.reserves(table[table.valuation == 2007])
    save("test_summary", metrics.summary(new).rename_axis("method").reset_index())
    save("test_summary_2007", metrics.summary(last).rename_axis("method").reset_index())
    skill = metrics.relative_error(new)
    save("test_by_line", skill.groupby("line").mean().reset_index())
    save("test_by_date", skill.groupby("valuation").mean().reset_index())
    save("test_by_line_2007", metrics.relative_error(last).groupby("line").mean().reset_index())
    whole = metrics.reserves(table[table.valuation >= 1997])
    money = whole.groupby("valuation")[metrics.METHODS + ["needed"]].sum()
    save("bias_by_date", (money[metrics.METHODS].div(money.needed, axis=0) - 1).reset_index())
    save("test_doubt", {"all_new_years": _resample(new), "2007": _resample(last), "cases": len(new), "cases_2007": len(last)})


def _resample(res: pd.DataFrame, times: int = 2000, seed: int = 7) -> dict:
    """Redraw whole insurance groups, with all their lines and dates, and measure the comparisons again."""
    methods = ["rassid", "rassid_assisted", "insurer", metrics.REFERENCE]
    error = res[methods].sub(res.needed, axis=0).abs().div(res["size"], axis=0).to_numpy()
    cell, _ = pd.factorize(pd.MultiIndex.from_frame(res[["line", "valuation"]]))
    group, names = pd.factorize(res.code)
    rng, draws = np.random.default_rng(seed), []
    line_of_cell = res.groupby(cell).line.first()
    for _ in range(times):
        weight = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[group]
        count = np.bincount(cell, weight)
        mean = np.stack([np.bincount(cell, weight * error[:, k]) for k in range(len(methods))], 1) / np.maximum(count, 1)[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = pd.DataFrame(np.where(count[:, None] > 0, mean / mean[:, -1:], np.nan)).groupby(line_of_cell.to_numpy()).mean().mean()
        draws.append(ratio.to_numpy())
    draws = np.array(draws)
    low, high = np.nanquantile(draws, [0.025, 0.975], axis=0)
    return {"interval_95": {m: [low[k], high[k]] for k, m in enumerate(methods[:-1])},
            "rassid_better_than_insurer": float((draws[:, 0] < draws[:, 2]).mean()),
            "assisted_better_than_rassid": float((draws[:, 1] < draws[:, 0]).mean())}


def step_unpaid(table: pd.DataFrame) -> None:
    """Share of the final cost that is still an estimate of the insurer after ten years."""
    new = table[(table.valuation == 2007)].groupby("line")[["final", "final_paid"]].sum()
    save("still_unpaid", (1 - new.final_paid / new.final).to_dict())


def needed_as_known(panel: Panel, table: pd.DataFrame, year: int) -> pd.DataFrame:
    """Past forecasts beside the reserve they needed, as far as anyone knew at the end of `year`."""
    past = table[table.valuation < year].copy()
    rows = pd.MultiIndex.from_frame(panel.insurers[["line", "code"]]).get_indexer(pd.MultiIndex.from_frame(past[["line", "code"]]))
    horizon = np.minimum(10, past.valuation - int(panel.years[0]) + 1)
    lag = np.minimum(horizon, year - past.year + 1)
    past["final"] = panel.booked[rows, past.year - int(panel.years[0]), lag - 1]
    return metrics.reserves(past)


def rolling_calibration(frozen: Calibration, past: pd.DataFrame, method: str = "rassid") -> Calibration:
    """Same formula, but the shape of the errors is re-read each year on every forecast already checked.

    Added after the test showed that the frozen interval was too narrow.
    """
    z = (past.needed - past[method]) / past["size"] / frozen.scale(past.line, past["size"], past[method])
    dates = sorted(int(v) for v in past.valuation.unique())
    return Calibration(**(frozen.to_dict() | {"shape": [float(q) for q in np.quantile(z, LEVELS)], "cases": len(past), "dates": dates}))


def step_intervals(panel: Panel, table: pd.DataFrame, frozen: Calibration) -> dict[int, tuple[pd.DataFrame, np.ndarray]]:
    """How often did the truth fall inside? Returns the platform's own quantiles by date."""
    res, rows, kept = metrics.reserves(table), [], {}
    for v in TEST_DATES:
        snap = snapshot(panel, v)
        now = res[res.valuation == v].reset_index(drop=True)
        size, needed = now["size"].to_numpy(), now.needed.to_numpy()
        rolling = rolling_calibration(frozen, needed_as_known(panel, table, v))
        kept[v] = (now, rolling.quantiles(now.line, size, now.rassid))
        methods = {"mack_case": intervals.mack_quantiles(snap), "mack_paid": intervals.mack_quantiles(snap, "paid"),
                   "bootstrap": intervals.bootstrap_quantiles(snap), "rassid_frozen": frozen.quantiles(now.line, size, now.rassid),
                   "rassid_rolling": kept[v][1]}
        bayes = _bayes(snap)
        if bayes is not None:
            methods["bayesian"] = bayes
        for name, q in methods.items():
            wide = [np.array([np.interp(p, LEVELS, line) for line in q]) for p in (0.05, 0.95)]
            place = intervals.position(q, needed)
            rows.append(pd.DataFrame({"valuation": v, "line": now.line, "method": name, "inside_90": intervals.covers(q, needed),
                                      "inside_50": intervals.covers(q, needed, 0.5), "above": place > 0.95, "below": place < 0.05,
                                      "crps": intervals.crps(q, needed) / size, "width": (wide[1] - wide[0]) / size, "place": place}))
    long = pd.concat(rows, ignore_index=True)
    values = ["inside_90", "inside_50", "above", "below", "crps"]
    whole = long.groupby("method")[values].mean().join(long.groupby("method").width.median())
    save("interval_summary", whole.reset_index())
    last = long[long.valuation == 2007]
    save("interval_summary_2007", last.groupby("method")[values].mean().join(last.groupby("method").width.median()).reset_index())
    save("interval_by_date", long.groupby(["valuation", "method"])[values].mean().reset_index())
    save("interval_by_line", long.groupby(["line", "method"])[["inside_90"]].mean().reset_index())
    save("interval_places", {m: np.histogram(g.place, 10, (0, 1))[0] / len(g) for m, g in long.groupby("method")})
    return kept


def _bayes(snap: Snapshot) -> np.ndarray | None:
    """Stored results of `rassid bayes`, put on the same footing as the other methods."""
    path = EVIDENCE / "bayesian_quantiles.csv.gz"
    if not path.exists():
        return None
    stored = pd.read_csv(path)
    stored = stored[stored.valuation == snap.valuation].set_index(["line", "code"]).drop(columns=["valuation", "divergent"])
    order = pd.MultiIndex.from_frame(snap.insurers[["line", "code"]])
    return stored.loc[order].to_numpy() * tail(snap, "paid")[:, None] - snap.diagonal("paid").sum(1)[:, None]


def step_bayes(panel: Panel) -> None:
    """Fit the Bayesian model on every test triangle (about twenty minutes; optional)."""
    from rassid.methods.bayes import settlement_rate

    design = load_panel("design")
    book, pick = published.book(design, "CSR")
    snap = snapshot(design, 1997, eligible_only=False)
    q, _ = settlement_rate(snap.paid[pick], snap.premium[pick], seed=97)
    check_bayes(book, q, design.paid[pick][:, :, -1].sum(1))
    parts = []
    for v in TEST_DATES:
        snap = snapshot(panel, v)
        q, trouble = settlement_rate(snap.paid, snap.premium, seed=v)
        parts.append(bayes_table(snap, q, trouble))
        print(v, len(q), flush=True)
    pd.concat(parts).to_csv(EVIDENCE / "bayesian_quantiles.csv.gz", index=False, float_format="%.5g",
                            compression={"method": "gzip", "mtime": 0})


def check_bayes(book: pd.DataFrame, quantiles: np.ndarray, actual: np.ndarray) -> None:
    """Our Bayesian fit against the numbers printed for the same 200 triangles."""
    gap = (100 * intervals.position(quantiles, actual) - book["CSR.Pct"]).abs()
    save("published_bayesian", {"triangles": len(book), "estimate_within_1_percent": int(
        ((quantiles.mean(1) / book["CSR.Estimate"] - 1).abs() < 0.01).sum()), "median_gap_in_points": gap.median(),
        "inside_90_ours": intervals.covers(quantiles, actual).mean(), "inside_90_published": book["CSR.Pct"].between(5, 95).mean()})


def bayes_table(snap: Snapshot, quantiles: np.ndarray, trouble: np.ndarray) -> pd.DataFrame:
    head = snap.insurers[["line", "code"]].assign(valuation=snap.valuation, divergent=trouble)
    return pd.concat([head, pd.DataFrame(quantiles, columns=[f"q{100 * p:.1f}" for p in LEVELS])], axis=1)


def warnings_for(snap: Snapshot, table: pd.DataFrame) -> pd.DataFrame:
    """The three signals shown beside a reserve. `table` holds the estimates of the same snapshot."""
    shape = snap.premium.shape
    paid, first, second = (table[c].to_numpy().reshape(shape) for c in ("paid_to_date", "chain_ladder_paid", "chain_ladder_case"))
    return snap.insurers[["line", "code"]].assign(calendar_drift=calendar_drift(snap.case), settlement_drift=settlement_drift(
        snap.paid, snap.case), disagreement=disagreement(first, second, paid))


def step_warnings(panel: Panel, table: pd.DataFrame) -> pd.DataFrame:
    """Do the warnings mean anything on real triangles?"""
    res = metrics.reserves(table)
    parts = [warnings_for(snapshot(panel, v), table[table.valuation == v]).assign(valuation=v) for v in TEST_DATES]
    signals = pd.concat(parts, ignore_index=True)
    joined = res.merge(signals, on=KEYS)
    share = lambda m: ((joined[m] - joined.needed).abs() / joined.needed.abs())  # noqa: E731
    quarter = pd.qcut(joined.disagreement.abs(), 4, labels=False)
    limits = joined.disagreement.abs().quantile([0.25, 0.5, 0.75]).tolist()
    signed = lambda m, rows: float(((joined[m] - joined.needed) / joined["size"])[rows].median())  # noqa: E731
    fast, slow = joined.settlement_drift > experiment.ALARM, joined.settlement_drift < -experiment.ALARM
    save("warnings_real", {
        "typical_error_by_quarter_of_disagreement": {m: share(m).groupby(quarter).median().tolist() for m in
                                                     ("chain_ladder_paid", "chain_ladder_case", "rassid")},
        "disagreement_limits": limits,
        "chain_ladder_paid_when_settlement_looks_faster": signed("chain_ladder_paid", fast),
        "chain_ladder_paid_when_settlement_looks_slower": signed("chain_ladder_paid", slow),
        "chain_ladder_paid_otherwise": signed("chain_ladder_paid", ~fast & ~slow),
        "flagged_faster": fast.mean(), "flagged_slower": slow.mean(),
    })
    return signals


def step_inflation(panel: Panel, table: pd.DataFrame) -> None:
    """If future prices had been known exactly, how much better would the reserves have been?"""
    rows = []
    for v in TEST_DATES:
        snap = snapshot(panel, v)
        now = table[table.valuation == v]
        shape = snap.premium.shape
        final = outcome(panel, snap).sum(1) - snap.diagonal("paid").sum(1)
        for method in ("chain_ladder_case", "rassid"):
            flows = cashflows.expected_payments(snap, now[method].to_numpy().reshape(shape)).sum(1)
            for line in snap.insurers.line.unique():
                pick = (snap.insurers.line == line).to_numpy()
                index = inflation.price_index()[settings()["inflation"]["index"][line]]
                base = inflation.past_inflation(line, v)
                years = [y for y in range(v + 1, 2017)]
                gaps = [index[y] / index[y - 1] - 1 - base for y in years] + [0.0]
                for name, amount in (("as_is", flows[pick].sum(1)), ("prices_known", inflation.reprice(flows[pick], gaps, base).sum(1))):
                    error = np.abs(amount - final[pick]) / snap.premium[pick].mean(1)
                    rows.append({"valuation": v, "line": line, "method": method, "version": name, "error": error.mean(),
                                 "gap_to_past": float(np.mean(gaps[:5]))})
    long = pd.DataFrame(rows)
    save("inflation_foresight", long)
    mean = long.groupby(["method", "version"]).error.mean().unstack()
    save("inflation_foresight_summary", (mean.prices_known / mean.as_is - 1).to_dict())


def step_cases(panel: Panel, table: pd.DataFrame, signals: pd.DataFrame, kept: dict) -> None:
    """One row per insurer, line and date: what the page, the reports and the API show about real insurers."""
    rows, flows_out = [], []
    for v in TEST_DATES:
        snap = snapshot(panel, v)
        now, q = kept[v]
        shape = snap.premium.shape
        mine = table[table.valuation == v]
        flows = cashflows.expected_payments(snap, mine.rassid.to_numpy().reshape(shape))
        part = now.copy()
        for p in SHOWN:
            part[f"q{100 * p:.0f}"] = [np.interp(p, LEVELS, line) for line in q]
        lic = [liability(flows[i], q[i], v) for i in range(len(q))]
        part["present_value"], part["risk_adjustment"] = [x.present_value for x in lic], [x.risk_adjustment for x in lic]
        part["paid_to_date"] = snap.diagonal("paid").sum(1)
        rows.append(part.merge(signals, on=KEYS))
        ahead = pd.DataFrame(flows.sum(1), columns=[f"y{t + 1}" for t in range(flows.shape[2])])
        flows_out.append(pd.concat([part[KEYS], ahead], axis=1))
    save("cases", pd.concat(rows, ignore_index=True).round(4))
    save("cases_payments", pd.concat(flows_out, ignore_index=True).round(2))


def step_ifrs17(panel: Panel, table: pd.DataFrame, kept: dict) -> None:
    """Movement of the liability, year after year, for all insurers followed without a gap, and for the market as a whole."""
    rows = []
    side = {}
    for v in TEST_DATES:
        snap = snapshot(panel, v)
        flows = cashflows.expected_payments(snap, table[table.valuation == v].rassid.to_numpy().reshape(snap.premium.shape))
        paid = snap.diagonal("paid")
        side[v] = {(line, code): {"payments": flows[i], "quantiles": kept[v][1][i], "paid": paid[i]}
                   for i, (line, code) in enumerate(zip(snap.insurers.line, snap.insurers.code, strict=True))}
    for v in list(TEST_DATES)[:-1]:
        for key in side[v].keys() & side[v + 1].keys():
            rows.append({"year": v + 1, "line": key[0], "code": key[1]} | movement(side[v][key], side[v + 1][key], v))
    long = pd.DataFrame(rows).sort_values(["year", "line", "code"])
    save("lic_movements", long)
    parts = [c for c in long.columns if c not in ("year", "line", "code", "opening", "closing")]
    save("lic_check", {"movements": len(long), "largest_gap": float((long.opening + long[parts].sum(1) - long.closing).abs().max())})
    save("lic_market", long.drop(columns="code").groupby(["year", "line"]).sum().reset_index())
    save("curve_2007", year_end_factors(2007))


def step_live(panel: Panel, table: pd.DataFrame, frozen: Calibration) -> None:
    """The models used by the API for a new triangle: every lesson, with every outcome known in 2016."""
    history = History(panel)
    train = history.lessons(2016, last_valuation=2007)
    panel_model.fit(train, learned_at=2016).save(MODELS / "independent")
    live = rolling_calibration(frozen, needed_as_known(panel, table, 2016))
    _write_calibration("interval_live", live)


def main() -> None:
    design = load_panel("design")
    step_published(design)
    frozen, design_reserves = step_design(design)
    panel = load_panel("full")
    table = run(panel, range(1993, 2008))
    step_accuracy(table)
    step_unpaid(table)
    step_why_too_narrow(design_reserves, table)
    kept = step_intervals(panel, table, frozen)
    signals = step_warnings(panel, table)
    step_inflation(panel, table)
    step_cases(panel, table, signals, kept)
    step_ifrs17(panel, table, kept)
    errors, alarms = experiment.run()
    save("simulation_errors", errors)
    save("simulation_alarms", alarms)
    write_history()
    step_live(panel, table, frozen)
