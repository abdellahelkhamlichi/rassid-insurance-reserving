"""Assess a new triangle with everything the platform has learned. Used by the API and by the PDF report."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from rassid import cashflows, inflation
from rassid.config import settings
from rassid.data.panel import LAGS, Snapshot, load_panel, snapshot
from rassid.ifrs17.lic import liability
from rassid.intervals import LEVELS, Calibration
from rassid.methods.classic import estimates, tail
from rassid.methods.panel_model import PanelModel, describe
from rassid.pipeline import EVIDENCE, MODELS, warnings_for
from rassid.sim.experiment import ALARM

PEERS_AT = 2007
YOURS = -1                      # code given to the submitted insurer among its peers


@dataclass(frozen=True)
class Assessment:
    line: str
    valuation: int
    by_method: dict[str, float]
    by_year: list[dict]
    quantiles: np.ndarray
    payments: np.ndarray            # [accident year, years ahead]
    warnings: list[dict]

    @property
    def reserve(self) -> float:
        return self.by_method["rassid"]

    def at(self, level: float) -> float:
        return float(np.interp(level, LEVELS, self.quantiles))

    def under(self, excess: list[float]) -> dict:
        """Reserve if prices rise by `excess` more than in the past, year by year; the last value continues."""
        base = inflation.past_inflation(self.line, self.valuation)
        total = self.payments.sum(0)
        repriced = inflation.reprice(total, excess, base)
        return {"past_inflation": base, "reserve": float(total.sum()), "reserve_under_scenario": float(repriced.sum()),
                "change": float(repriced.sum() / total.sum() - 1) if total.sum() else 0.0}

    def lic(self, method: str = "confidence") -> dict:
        return liability(self.payments, self.quantiles, self.valuation, method).to_dict()


class Desk:
    def __init__(self):
        self.peers = snapshot(load_panel("full"), PEERS_AT)
        self.model = PanelModel.load(MODELS / "independent")
        self.calibration = Calibration(**json.loads((MODELS / "interval_live.json").read_text()))
        self.limits = json.loads((EVIDENCE / "warnings_real.json").read_text())["disagreement_limits"]
        kept = [pd.read_csv(EVIDENCE / f"{name}.csv", index_col="method").inside_90["rassid_rolling"] for name in
                ("interval_summary", "interval_summary_2007")]
        self.promise = (f"On real insurers, {kept[0]:.0%} of outcomes fell inside this 90% range over ten yearly tests, "
                        f"{kept[1]:.0%} at the last one.")

    def assess(self, line: str, premium, paid, case, valuation: int = PEERS_AT, scale: float = 1.0) -> Assessment:
        """`paid` and `case`: cumulative 10 x 10 triangles with NaN below. `scale`: thousand dollars per unit of the input."""
        joined = self._join(line, np.asarray(premium, float) * scale, np.asarray(paid, float) * scale, np.asarray(case, float) * scale)
        known = estimates(joined)
        table = describe(joined, known)
        shape = joined.premium.shape
        known["rassid"] = self.model.predict(table).reshape(shape) * joined.premium
        del known["insurer"]
        to_date = joined.diagonal("paid")
        i = shape[0] - 1
        reserve = {name: float((value[i] - to_date[i]).sum() / scale) for name, value in known.items()}
        q = self.calibration.quantiles([line], [joined.premium[i].mean()], [(known["rassid"][i] - to_date[i]).sum()])[0] / scale
        flows = cashflows.expected_payments(joined, known["rassid"])[i] / scale
        table = table.assign(paid_to_date=to_date.ravel(), **{k: known[k].ravel() for k in ("chain_ladder_paid", "chain_ladder_case")})
        signals = warnings_for(joined, table).iloc[i]
        by_year = [{"age": LAGS - k, "paid": float(to_date[i, k] / scale), "final_cost": float(known["rassid"][i, k] / scale),
                    "reserve": float((known["rassid"][i, k] - to_date[i, k]) / scale)} for k in range(LAGS)]
        return Assessment(line, valuation, reserve, by_year, q, flows, explain(signals, self.limits))

    def _join(self, line, premium, paid, case) -> Snapshot:
        """Seat the new insurer among its peers, so that pooled factors and loss ratios can be computed."""
        peers = self.peers
        share = tail(peers, "case")[(peers.insurers.line == line).to_numpy()][0]
        row = pd.DataFrame({"line": [line], "code": [YOURS], "name": ["submitted"]})
        add = lambda a, b: np.concatenate([a, b[None]])  # noqa: E731
        return Snapshot(peers.valuation, pd.concat([peers.insurers, row], ignore_index=True), peers.years, add(peers.paid, paid),
                        add(peers.case, case), add(peers.booked, case * share), add(peers.premium, premium))


def explain(signals, limits) -> list[dict]:
    """Turn three numbers into sentences. Each one was checked on real or simulated triangles (docs/validation_report.md)."""
    out = []
    gap = abs(float(signals.disagreement))
    if gap > limits[2]:
        out.append({"signal": "methods_disagree", "value": gap, "meaning": "Paid and case chain-ladder are far apart. "
                    "In the tests, reserves in this situation were about twice as far off as the others."})
    drift = float(signals.settlement_drift)
    if drift > ALARM:
        out.append({"signal": "settlement_looks_faster", "value": drift, "meaning": "Claims look paid faster than before, or case "
                    "reserves are thinner. Paid chain-ladder tends to be too high."})
    elif drift < -ALARM:
        out.append({"signal": "settlement_looks_slower", "value": drift, "meaning": "Claims look paid more slowly than before, or case "
                    "reserves are more prudent. Paid chain-ladder tends to be too low."})
    drift = float(signals.calendar_drift)
    if abs(drift) > ALARM:
        way = "more" if drift > 0 else "less"
        out.append({"signal": "calendar_drift", "value": drift, "meaning": f"Costs developed {way} than usual in the last two years. "
                    "Rising prices or a change in case reserves can cause this."})
    return out


@lru_cache
def desk() -> Desk:
    return Desk()


@lru_cache
def cases() -> pd.DataFrame:
    return pd.read_csv(EVIDENCE / "cases.csv")


def scenarios() -> dict[str, list[float]]:
    return settings()["inflation"]["scenarios"]
