"""Payments, inflation, simulator, IFRS 17."""

import numpy as np
import pytest

from rassid import cashflows, inflation
from rassid.config import settings
from rassid.diagnostics import calendar_drift, settlement_drift
from rassid.ifrs17 import lic
from rassid.ifrs17.curve import YEARS
from rassid.intervals import LEVELS
from rassid.methods.classic import estimates
from rassid.sim.claims import World, simulate, worlds
from rassid.sim.experiment import KNOWN, run


@pytest.fixture(scope="module")
def flows(snap):
    return cashflows.expected_payments(snap, estimates(snap)["cape_cod_case"])


def test_payments_add_up_to_the_reserve(snap, flows):
    reserve = estimates(snap)["cape_cod_case"] - snap.diagonal("paid")
    assert flows.sum(2) == pytest.approx(reserve, rel=1e-9, abs=1e-6)
    share = cashflows.paid_share(snap)
    assert (np.diff(share, axis=1) >= 0).all() and share.max() <= 1


def test_same_inflation_gives_the_same_reserve(flows):
    for name, excess in settings()["inflation"]["scenarios"].items():
        new = inflation.reprice(flows, excess, 0.031)
        if name == "neutral":
            assert np.array_equal(new, flows)
        else:
            assert not np.allclose(new.sum(), flows.sum())
    assert inflation.multiplier([0.02], 0.0, 3) == pytest.approx([1.02, 1.02**2, 1.02**3])


def test_no_rates_no_discount(monkeypatch):
    payments = np.array([50.0, 30.0, 20.0])
    assert lic.present_value(payments, np.ones(YEARS + 1)) == pytest.approx(100)
    q = np.linspace(80, 130, 100)
    amount, level = lic.risk_adjustment(payments, q, np.ones(YEARS + 1))
    assert level == pytest.approx(0.75, abs=1e-6) and amount == pytest.approx(np.interp(0.75, LEVELS, q) - 100)
    other, stated = lic.risk_adjustment(payments, q, np.ones(YEARS + 1), "cost_of_capital")
    assert other > 0 and np.interp(stated, LEVELS, q) == pytest.approx(100 + other)


def test_movement_closes_and_isolates_each_cause():
    rng = np.random.default_rng(4)
    pay = np.triu(rng.uniform(1, 5, (10, 19)))[:, ::-1][::-1]
    q = np.sort(pay.sum() * rng.normal(1.02, 0.1, 100))
    opening = {"payments": pay, "quantiles": q, "paid": np.arange(10.0) * 10}
    # Everything happens as expected: one year of payments passes, nothing else.
    after = np.vstack([np.hstack([pay[1:, 1:], np.zeros((9, 1))]), np.zeros((1, 19))])
    paid = np.append(opening["paid"][1:] + pay[1:, 0], 0.0)
    result = lic.movement(opening, {"payments": after, "quantiles": q, "paid": paid}, 2003)
    parts = [v for k, v in result.items() if k not in ("opening", "closing")]
    assert result["opening"] + sum(parts) == pytest.approx(result["closing"], abs=1e-9)
    assert result["change_on_past_claims"] == pytest.approx(0, abs=1e-9) and result["claims_of_the_year"] == 0
    assert result["unwinding_of_discount"] > 0


def test_simulator_is_repeatable_and_complete():
    first, second = simulate(worlds()[0], 5, 300, seed=9), simulate(worlds()[0], 5, 300, seed=9)
    assert np.array_equal(first[0], second[0])
    paid, case = first
    assert (np.diff(paid, axis=2) >= -1e-9).all() and paid[:, :, -1] == pytest.approx(case[:, :, -1])
    assert not np.array_equal(paid, simulate(worlds()[0], 5, 300, seed=10)[0])


def test_each_shock_breaks_the_expected_method():
    errors, alarms = run(150, 1000, seed=2)
    bias = errors.pivot(index="method", columns="world", values="bias")
    assert bias["steady"].abs().max() < 0.04
    assert bias.loc["chain_ladder_paid", "faster_settlement"] > 0.2 and abs(bias.loc["chain_ladder_case", "faster_settlement"]) < 0.03
    assert bias.loc["chain_ladder_case", "more_prudent_case_reserves"] > 0.08
    assert bias.loc["chain_ladder_case", "inflation_shock"] < -0.02
    assert abs(bias.loc["inflation_adjusted_known_future", "inflation_shock"]) < 0.04
    rate = alarms.pivot(index="world", columns="warning", values="alarm_rate")
    assert rate.loc["steady"].max() < 0.2 and rate.loc["inflation_shock", "calendar_drift"] > 0.7


def test_warnings_stay_quiet_on_a_perfect_triangle():
    paid, case = simulate(World("calm", inflation=(0.0,) * 20), 200, 1500, seed=3)
    paid, case = (np.where(KNOWN, x, np.nan) for x in (paid, case))
    assert (np.abs(calendar_drift(case)) > 1.96).mean() < 0.2 and (np.abs(settlement_drift(paid, case)) > 1.96).mean() < 0.2
