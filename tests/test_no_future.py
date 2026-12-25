"""The most important property: nothing after the valuation date can move an estimate."""

from dataclasses import replace

import numpy as np
import pytest

from rassid.backtest import FIRST_LESSON, History, predict_all, visible
from rassid.data.panel import eligible, snapshot
from rassid.metrics import METHODS


def scrambled(panel, valuation, seed=5):
    """The same past with a completely different future."""
    rng = np.random.default_rng(seed)
    future = np.add.outer(panel.years, np.arange(panel.paid.shape[2])) > valuation
    change = lambda x: np.where(future, x * rng.uniform(0.1, 5, x.shape) + rng.uniform(0, 1e5, x.shape), x)  # noqa: E731
    later = panel.years > valuation
    return replace(panel, paid=change(panel.paid), case=change(panel.case), booked=change(panel.booked),
                   premium=np.where(later, 1e9, panel.premium))


@pytest.mark.parametrize("valuation", [1999, 2003])
def test_estimates_ignore_the_future(panel, valuation):
    before = predict_all(History(panel), valuation)
    after = predict_all(History(scrambled(panel, valuation)), valuation)
    assert (before.code == after.code).all()
    for method in METHODS:
        assert np.array_equal(before[method], after[method]), method


def test_snapshot_hides_unknown_cells(panel):
    snap = snapshot(panel, 2003)
    known = np.add.outer(np.arange(10), np.arange(10)) < 10
    for name in ("paid", "case", "booked"):
        assert (~np.isnan(getattr(snap, name)) == known).all()
    assert snap.years[-1] == 2003


def test_eligibility_does_not_look_ahead(panel):
    a, b = snapshot(panel, 2001, eligible_only=False), snapshot(scrambled(panel, 2001), 2001, eligible_only=False)
    assert np.array_equal(eligible(a), eligible(b))


def test_lessons_stop_at_the_knowledge_date(panel):
    history = History(panel)
    lessons = history.lessons(2000)
    assert lessons.valuation.min() == FIRST_LESSON and lessons.valuation.max() == 1999
    assert (lessons.year + lessons.known_lag - 1 <= 2000).all() and (lessons.known_lag > lessons.age).all()
    seen = visible(panel, 2000)
    assert np.isnan(seen.paid[:, -1, 1:]).all() and not np.isnan(seen.paid[:, -1, 0]).any()
