import numpy as np
import pytest

from rassid.backtest import History
from rassid.data import source
from rassid.data.panel import snapshot
from rassid.methods import panel_model
from rassid.methods.chain_ladder import factors
from rassid.methods.classic import cape_cod, estimates, pooled_factors
from rassid.pipeline import MODELS


def test_pooled_factors_lie_between_own_and_peers(snap):
    own, pooled = factors(snap.case)[:, 0], pooled_factors(snap, "case")[:, 0]
    rows = (snap.insurers.line == "ppauto").to_numpy()
    assert pooled[rows].std() < own[rows].std()
    centre = np.median(pooled[rows])
    order = np.argsort(snap.premium[rows].mean(1))
    moved = np.abs(pooled[rows] - own[rows]) / np.maximum(np.abs(own[rows] - centre), 0.01)
    assert np.median(moved[order[:15]]) > 2 * np.median(moved[order[-15:]])           # small insurers borrow more from their peers


def test_estimates_scale_with_money(snap):
    """Counting in another unit must not change classic estimates."""
    from dataclasses import replace

    twice = replace(snap, paid=snap.paid * 2, case=snap.case * 2, booked=snap.booked * 2, premium=snap.premium * 2)
    for name, value in estimates(snap).items():
        assert estimates(twice)[name] == pytest.approx(2 * value, rel=1e-6, abs=1e-3), name


def test_old_years_move_little_and_new_years_a_lot(snap):
    final, latest = cape_cod(snap, "case"), snap.diagonal("case")
    gap = np.median((final - latest) / snap.premium, axis=0)
    assert gap[-1] > 5 * abs(gap[1])


def test_saved_model_gives_the_same_answer(panel, tmp_path):
    history = History(panel)
    model = panel_model.fit(history.lessons(1996), learned_at=1996)
    _, table = history.at(1996)
    model.save(tmp_path)
    assert panel_model.PanelModel.load(tmp_path).predict(table) == pytest.approx(model.predict(table), abs=1e-9)


def test_live_model_knows_the_columns(panel):
    model = panel_model.PanelModel.load(MODELS / "independent")
    table = panel_model.describe(snapshot(panel, 2007))
    assert np.isfinite(model.predict(table)).all() and "insurer" not in model.boosted_columns


def test_changed_download_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(source, "RAW", tmp_path)
    (tmp_path / "clrd2025.csv").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        source.fetch("test")
