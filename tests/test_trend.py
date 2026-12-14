"""The trend option (Settings.trend): its design column, the fit and the forecast."""
import numpy as np
import pandas as pd
import pytest

from simple_lyme.glm import nb_fit
from simple_lyme.model import Spec, design, equation_text, fit, forecast, in_sample


def test_no_trend_is_the_default(data):
    assert not data.S.trend


def test_trend_adds_one_last_column(data_notrend, data_trend):
    assert data_trend.Z.shape[1] == data_notrend.Z.shape[1] + 1
    assert data_trend.Z_season.shape[1] == data_notrend.Z_season.shape[1] + 1
    assert np.array_equal(data_trend.Z[:, :-1], data_notrend.Z)
    i = int(np.flatnonzero(data_trend.months["Date"] == pd.Timestamp("2016-01-01"))[0])
    assert abs(data_trend.Z[i, -1] - 15/365.25) < 1e-12           # years since 1 Jan 2016, at mid-month
    assert np.all(np.diff(data_trend.Z[:, -1]) > 0)


def test_m0_with_trend_matches_statsmodels(data_trend):
    sm = pytest.importorskip("statsmodels.api")
    d, rows = data_trend, data_trend.fit_rows
    b, _ = nb_fit(d.y[rows], d.Z_season[rows], d.offset[rows], d.alpha)
    ref = sm.GLM(d.y[rows], d.Z_season[rows], family=sm.families.NegativeBinomial(alpha=d.alpha),
                 offset=d.offset[rows]).fit(tol=1e-12, maxiter=200)
    assert np.allclose(b, ref.params, rtol=1e-6, atol=1e-8)
    assert round(d.alpha, 3) == 0.076


def test_sparse_fit_without_threshold_equals_a_plain_nb_fit(data_trend):
    """lambda = 0: the sparse fit is a plain NB fit on [baseline, library] (the intercept is un-centred right)."""
    d, rows = data_trend, data_trend.fit_rows
    spec = Spec(("c", "A", "Na"), "degree-day", 2.5, 0.2, 8.0, 0.0)
    des = design(d, spec)
    f = fit(d, spec, rows, des=des)
    b, mu = nb_fit(d.y[rows], np.hstack([d.Z[rows], des.theta[rows]]), d.offset[rows], d.alpha)
    assert np.allclose(in_sample(d, f, rows, des), mu, rtol=1e-6)
    assert np.allclose(f["gamma"], b[:d.Z.shape[1]], rtol=1e-5, atol=1e-7)
    assert np.allclose(f["xi"], b[d.Z.shape[1]:], rtol=1e-5, atol=1e-7)
    assert "growth factor" in equation_text(d, f)


def test_season_and_trend_forecast(data_trend):
    """M0 + trend forecasts exp(offset + baseline of the forecast months), reading no later count."""
    d, fo = data_trend, data_trend.folds[-1]
    f0 = fit(d, Spec(), fo.train)
    p0 = forecast(d, f0, fo.test, fo.origin)
    assert np.allclose(p0, np.exp(d.offset[fo.test] + d.Z_season[fo.test] @ f0["gamma"]))
