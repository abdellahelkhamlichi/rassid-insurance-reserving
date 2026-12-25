"""Formulas against results printed in books and papers."""

import numpy as np
import pytest

from rassid.data.panel import load_panel
from rassid.ifrs17.curve import year_end_factors
from rassid.methods.bootstrap import odp_bootstrap
from rassid.methods.chain_ladder import complete, factors, mack
from rassid.published import meyers


def latest(tri):
    return tri[:, np.arange(10), 9 - np.arange(10)]


def test_chain_ladder_and_mack_on_taylor_ashe(taylor_ashe):
    fit = mack(taylor_ashe)
    assert fit.factors[0, :3] == pytest.approx([3.4906, 1.7473, 1.4574], abs=1e-4)
    assert (fit.ultimate - latest(taylor_ashe)).sum() == pytest.approx(18_680_856, abs=1)        # Mack (1993)
    assert fit.total_se[0] == pytest.approx(2_447_095, rel=1e-4)


def test_bootstrap_on_taylor_ashe(taylor_ashe):
    draws = odp_bootstrap(taylor_ashe, 40_000, seed=3)[0]
    assert draws.mean() == pytest.approx(18_680_856, rel=0.02)
    assert draws.std() == pytest.approx(2_945_659, rel=0.05)                                       # England and Verrall (2002)


def test_bootstrap_does_not_depend_on_neighbours(taylor_ashe):
    pair = np.concatenate([taylor_ashe, taylor_ashe * 1000])
    alone, both = odp_bootstrap(taylor_ashe, 500, seed=3)[0], odp_bootstrap(pair, 500, seed=3)[0]
    assert np.array_equal(alone, both)


def test_exact_pattern_is_recovered():
    pattern = np.array([0.1, 0.4, 0.7, 0.9, 1.0])
    full = np.outer([100, 120, 90, 150, 130], pattern)[None]
    tri = np.where(np.add.outer(np.arange(5), np.arange(5)) < 5, full, np.nan)
    assert complete(tri, factors(tri)) == pytest.approx(full)
    assert mack(tri).total_se[0] == pytest.approx(0, abs=1e-6)


def test_published_percentiles_are_reproduced():
    table = meyers(load_panel("design"))
    close = (table.percentile - table.published_percentile).abs() < 2
    share = close.groupby(table.method).mean()
    assert share["Mack Paid"] >= 0.99 and share["Mack Incurred"] >= 0.99 and share["ODP"] >= 0.93


def test_curve_reprices_the_bonds_it_came_from():
    factor = year_end_factors(2007)
    assert factor[0] == 1 and (np.diff(factor) < 0).all()
    assert 0.0404 * factor[1:11].sum() + factor[10] == pytest.approx(1, abs=1e-9)                   # ten-year par yield of that day
