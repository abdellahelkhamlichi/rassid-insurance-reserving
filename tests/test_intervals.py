import json

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from rassid import intervals
from rassid.intervals import LEVELS, Calibration
from rassid.pipeline import MODELS, needed_as_known


def test_coverage_position_and_score_on_a_known_law():
    rng = np.random.default_rng(1)
    truth = rng.normal(10, 2, 20_000)
    q = np.tile(norm.ppf(LEVELS, 10, 2), (len(truth), 1))
    assert intervals.covers(q, truth).mean() == pytest.approx(0.9, abs=0.01)
    assert intervals.position(q, truth).mean() == pytest.approx(0.5, abs=0.01)
    assert intervals.crps(q, truth).mean() == pytest.approx(2 / np.sqrt(np.pi), rel=0.02)               # known value for a normal law


def test_calibration_recovers_the_size_of_errors():
    rng = np.random.default_rng(2)
    size = np.exp(rng.uniform(8, 13, 6000))
    line = rng.choice(["ppauto", "wkcomp"], 6000)
    reserve = size * 0.8
    spread = np.where(line == "wkcomp", 0.2, 0.05)
    needed = reserve + size * spread * rng.normal(size=6000)
    res = pd.DataFrame({"line": line, "size": size, "valuation": 1995, "rassid": reserve, "needed": needed})
    fit = intervals.calibrate(res)
    assert np.exp(fit.line["wkcomp"] - fit.line["ppauto"]) == pytest.approx(4, rel=0.1) and abs(fit.size) < 0.03
    assert intervals.covers(fit.quantiles(res.line, res["size"], res.rassid), res.needed.to_numpy()).mean() == pytest.approx(0.9, abs=0.01)


def test_published_formula_files_are_valid():
    for name in ("interval", "interval_live"):
        c = Calibration(**json.loads((MODELS / f"{name}.json").read_text()))
        assert len(c.shape) == 100 and (np.diff(c.shape) >= 0).all() and len(c.line) == 6
        q = c.quantiles(["ppauto"], [50_000.0], [30_000.0])[0]
        assert q[0] >= 0 and q[5] < 30_000 < q[94]
    assert json.loads((MODELS / "interval.json").read_text())["dates"] == [1993, 1994, 1995, 1996, 1997]


def test_rolling_repair_uses_only_what_was_known(panel):
    keys = panel.insurers[["line", "code"]].iloc[:3]
    table = keys.merge(pd.DataFrame({"valuation": [1998, 1998, 2004], "year": [1998, 1990, 2004]}), how="cross").assign(
        size=1.0, paid_to_date=0.0, rassid=1.0, final=np.nan)
    known = needed_as_known(panel, table, 2001)
    assert set(known.valuation) == {1998}
    row = panel.booked[0, 1998 - 1988, 2001 - 1998] + panel.booked[0, 1990 - 1988, 9]
    assert known.needed.iloc[0] == pytest.approx(row)
