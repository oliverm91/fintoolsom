"""Notebook panel regressions with tiny inputs and no running Jupyter server."""

from datetime import date

import numpy as np
import pytest

from fintoolsom.credit import RatingScale, TransitionMatrix
from fintoolsom.risk import ExposureProfile

pytest.importorskip("ipywidgets")
from dev_data import portfolio_widgets as views  # noqa: E402


def test_switch_horizon_grid_and_reset():
    dates = [date(2026, 1, 1), date(2027, 1, 1), date(2028, 1, 1)]
    paths = np.array([[1, 1], [10, 30], [20, 50]]) * 1e6
    series = {
        "Portfolio": (dates, [0, 0, 0], {"Market": paths}, "CLP million", 1e6),
        "Swap": (dates[:2], [0, 0], {"Market": paths[:2]}, "CLP million", 1e6),
    }
    bar, output = views.paths_panel(series, dates[0]).children
    variable, band, horizon, path, reset = bar.children
    original = output.value
    horizon.value = dates[-1]
    path.value = 2
    assert "50.00" in output.value
    band.value = "50%"
    variable.value = "Swap"
    assert horizon.value == dates[1]
    assert "P25" in output.value and "15.00" in output.value
    assert "Path #2" in output.value and "30.00" in output.value
    reset.click()
    assert output.value == original


def test_credit_panel_independent_recoveries():
    dates = (date(2026, 1, 1), date(2027, 1, 1))
    scale = RatingScale(("AA", "A", "D"), investment_grade_floor="A")
    transitions = TransitionMatrix(scale, [[0.99, 0, 0.01], [0, 0.9, 0.1], [0, 0, 1]])
    ones = np.ones((2, 1))
    profile = ExposureProfile(dates, 10000 * ones, -5000 * ones, ones, "Q")
    bar, output = views.credit_panel(
        transitions, profile, 5000, "AA", "A", 0.4
    ).children
    _, _, own_rr, cpty_rr, reset = bar.children
    original = output.value
    assert "-600" in original and "+30" in original
    cpty_rr.value = 70
    assert "-300" in output.value and "+30" in output.value
    own_rr.value = 0
    assert "-300" in output.value and "+50" in output.value
    reset.click()
    assert original == output.value
