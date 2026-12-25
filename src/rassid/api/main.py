"""HTTP service: reserve, doubt, inflation and IFRS 17 for a triangle you send, and the results on real insurers."""

from __future__ import annotations

import csv
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, model_validator

from rassid import __version__
from rassid.config import settings
from rassid.pipeline import EVIDENCE
from rassid.service import Assessment, cases, desk, scenarios

Line = Literal["ppauto", "comauto", "wkcomp", "othliab", "medmal", "prodliab"]


@asynccontextmanager
async def ready(_: FastAPI):
    desk()
    yield


app = FastAPI(title="RASSID", version=__version__, lifespan=ready, description=__doc__)


class Triangle(BaseModel):
    """Ten accident years, oldest first. The first row holds 10 cumulative amounts, the last row holds 1."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    line: Line
    premium: list[float] = Field(min_length=10, max_length=10, description="Net earned premium by accident year")
    paid: list[list[float]] = Field(min_length=10, max_length=10, description="Cumulative payments")
    case: list[list[float]] = Field(min_length=10, max_length=10, description="Cumulative payments plus case reserves")
    valuation: int = Field(2007, ge=1997, le=2016, description="Year end whose Treasury curve and past inflation apply")
    thousand_dollars_per_unit: float = Field(1.0, gt=0, description="Converts your unit; the models know thousand dollars")

    @model_validator(mode="after")
    def check(self):
        if min(self.premium) <= 0:
            raise ValueError("every premium must be positive")
        for name in ("paid", "case"):
            rows = getattr(self, name)
            if [len(r) for r in rows] != list(range(10, 0, -1)):
                raise ValueError(f"{name}: rows must hold 10, 9, ... 1 amounts")
        if any(min(row[1:], default=1) <= 0 for row in self.paid):
            raise ValueError("paid: amounts must be positive from the second year of development")
        if np.mean(self.premium) * self.thousand_dollars_per_unit < settings()["eligibility"]["min_average_premium"]:
            raise ValueError("the average premium is below one million dollars: the method was never tested on such small insurers")
        return self

    def assess(self) -> Assessment:
        square = {}
        for name in ("paid", "case"):
            full = np.full((10, 10), np.nan)
            for i, row in enumerate(getattr(self, name)):
                full[i, :len(row)] = row
            square[name] = full
        return desk().assess(self.line, self.premium, square["paid"], square["case"], self.valuation, self.thousand_dollars_per_unit)


class Scenario(Triangle):
    scenario: str | None = Field(None, description="Name of a stored scenario")
    excess: list[float] | None = Field(None, min_length=1, max_length=19, description="Yearly inflation above the past: [0.05, 0]")

    @model_validator(mode="after")
    def one_way(self):
        if (self.scenario is None) == (self.excess is None):
            raise ValueError("give either `scenario` or `excess`")
        if self.scenario is not None and self.scenario not in scenarios():
            raise ValueError(f"unknown scenario; choose among {sorted(scenarios())}")
        if self.excess is not None and not all(-0.2 <= x <= 0.5 for x in self.excess):
            raise ValueError("excess inflation must lie between -20% and +50%")
        return self


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__, "lessons": desk().model.lessons, "knowledge_until": desk().model.learned_at}


@app.post("/v1/reserve")
def reserve(body: Triangle) -> dict:
    """How much to set aside, by several methods, with a range and the reasons to doubt."""
    a = body.assess()
    return {"reserve": a.reserve, "range_90": [a.at(0.05), a.at(0.95)], "range_50": [a.at(0.25), a.at(0.75)], "median": a.at(0.5),
            "by_method": a.by_method, "by_accident_year": a.by_year, "expected_payments": a.payments.sum(0).tolist(),
            "warnings": a.warnings, "note": desk().promise}


@app.post("/v1/inflation")
def inflation(body: Scenario) -> dict:
    """What a rise in prices would add. `neutral` gives back the original reserve."""
    return body.assess().under(body.excess or scenarios()[body.scenario])


@app.post("/v1/ifrs17/lic")
def lic(body: Triangle, method: Literal["confidence", "cost_of_capital"] = "confidence") -> dict:
    """Liability for incurred claims: discounted best estimate plus risk adjustment."""
    return body.assess().lic(method)


@app.get("/v1/backtest")
def backtest() -> dict:
    """The announced test: accident years 1998 and later, ten valuation dates."""
    read = lambda name: list(csv.DictReader((EVIDENCE / f"{name}.csv").open()))  # noqa: E731
    return {"accuracy": read("test_summary"), "intervals": read("interval_summary"), "accuracy_2007": read("test_summary_2007")}


@app.get("/v1/insurers")
def insurers(line: Line, valuation: int = Query(2007, ge=1998, le=2007)) -> list[dict]:
    """Real insurers in the test, with their estimates and what happened."""
    table = cases()
    return table[(table.line == line) & (table.valuation == valuation)].to_dict("records")


@app.get("/v1/insurers/{line}/{code}/{valuation}")
def insurer(line: Line, code: int, valuation: int) -> dict:
    table = cases()
    found = table[(table.line == line) & (table.code == code) & (table.valuation == valuation)]
    if found.empty:
        raise HTTPException(404, "this insurer was not in the test at that date")
    return found.iloc[0].to_dict()
