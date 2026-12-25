"""The service, the report, the page, and the numbers written in the documentation."""

import json
import re

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from rassid import pdf
from rassid.api.main import app
from rassid.config import EVIDENCE, ROOT
from rassid.metrics import METHODS


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="module")
def body(snap):
    i = int(np.flatnonzero(snap.insurers.line == "comauto")[10])
    rows = lambda tri: [[float(x) for x in row if not np.isnan(x)] for row in tri]  # noqa: E731
    return {"line": "comauto", "premium": snap.premium[i].tolist(), "paid": rows(snap.paid[i]), "case": rows(snap.case[i])}


def test_reserve_is_coherent(client, body):
    reply = client.post("/v1/reserve", json=body).json()
    low, high = reply["range_90"]
    assert low < reply["range_50"][0] < reply["range_50"][1] < high and low < reply["reserve"] < high
    assert sum(y["reserve"] for y in reply["by_accident_year"]) == pytest.approx(reply["reserve"])
    assert sum(reply["expected_payments"]) == pytest.approx(reply["reserve"])


def test_unit_of_money_does_not_matter(client, body):
    in_dollars = body | {"premium": [1000 * x for x in body["premium"]], "thousand_dollars_per_unit": 0.001}
    for name in ("paid", "case"):
        in_dollars[name] = [[1000 * x for x in row] for row in body[name]]
    a, b = (client.post("/v1/reserve", json=x).json()["reserve"] for x in (body, in_dollars))
    assert b == pytest.approx(1000 * a)


def test_inflation_and_liability(client, body):
    same = client.post("/v1/inflation", json=body | {"scenario": "neutral"}).json()
    more = client.post("/v1/inflation", json=body | {"excess": [0.05, 0.05, 0.0]}).json()
    assert same["change"] == 0 and more["reserve_under_scenario"] > same["reserve"]
    lic = client.post("/v1/ifrs17/lic", json=body).json()
    assert lic["present_value"] < lic["undiscounted"] and lic["total"] == pytest.approx(lic["present_value"] + lic["risk_adjustment"])
    assert lic["confidence_level"] == pytest.approx(0.75, abs=0.01)


@pytest.mark.parametrize("change", [
    {"line": "home"}, {"premium": [1.0] * 10}, {"premium": [5000.0] * 9}, {"paid": [[1.0] * 10] * 10}, {"valuation": 1950},
    {"premium": [-5000.0] + [5000.0] * 9}, {"unknown": 1}, {"thousand_dollars_per_unit": 0},
])
def test_bad_input_is_refused(client, body, change):
    assert client.post("/v1/reserve", json=body | change).status_code == 422


def test_scenario_must_be_clear(client, body):
    assert client.post("/v1/inflation", json=body).status_code == 422
    assert client.post("/v1/inflation", json=body | {"scenario": "none"}).status_code == 422
    assert client.post("/v1/inflation", json=body | {"scenario": "neutral", "excess": [0.1]}).status_code == 422


def test_real_insurers_are_served(client):
    rows = client.get("/v1/insurers", params={"line": "wkcomp"}).json()
    assert len(rows) > 20
    one = client.get(f"/v1/insurers/wkcomp/{rows[0]['code']}/2007").json()
    assert one["needed"] == rows[0]["needed"] and client.get("/v1/insurers/wkcomp/1/2007").status_code == 404
    assert client.get("/v1/backtest").json()["accuracy"] and client.get("/health").json()["status"] == "ok"


@pytest.mark.parametrize("language", ["en", "fr"])
def test_report_has_two_pages(tmp_path, language):
    out = pdf.write("wkcomp", None, 1999, language, str(tmp_path / "r.pdf"))
    content = open(out, "rb").read()
    assert content.startswith(b"%PDF") and len(re.findall(rb"/Type /Page\b", content)) == 2
    assert pdf.TEXT["en"].keys() == pdf.TEXT["fr"].keys()


def test_cases_agree_with_the_summary():
    cases = pd.read_csv(EVIDENCE / "cases.csv")
    last = cases[cases.valuation == 2007]
    error = last[METHODS].sub(last.needed, axis=0).abs().div(last["size"], axis=0).groupby(last.line).mean()
    ratio = error.div(error.chain_ladder_case, axis=0).mean()
    stored = pd.read_csv(EVIDENCE / "test_summary_2007.csv", index_col="method").relative_error
    assert ratio.rassid == pytest.approx(stored.rassid, abs=1e-3) and ratio.insurer == pytest.approx(stored.insurer, abs=1e-3)


def test_page_holds_valid_data():
    page = (ROOT / "site" / "index.html").read_text()
    data = json.loads(re.search(r"const D=(\{.*?\}),\$=i=>", page, re.S).group(1))
    assert len(data["insurers"]) == 255 and "/*DATA*/" not in page
    assert all(len(x["p"]) == 19 and x["q"][0] <= x["q"][4] for x in data["insurers"])


def test_numbers_typed_in_the_readme_match_the_evidence():
    text = " ".join((ROOT / "README.md").read_text().split())
    learners = json.loads((EVIDENCE / "design_learners.json").read_text())
    said = f"{learners['regression']:.2f} against {learners['trees']:.2f} for trees, and {learners['average']:.2f} for their average"
    assert said in text
    spans = pd.read_csv(EVIDENCE / "interval_summary.csv", index_col="method").inside_90
    assert f"held {spans['mack_case']:.0%} to {spans['bootstrap']:.0%} of outcomes" in text
    sight = json.loads((EVIDENCE / "inflation_foresight_summary.json").read_text())
    assert f"changed the error by {abs(100 * sight['rassid']):.1f}%" in text
