"""The input records and the study design built from them."""
import numpy as np
import pandas as pd

from simple_lyme import Settings, load_data

CASES, CLIMATE = "human_cases_lyme_Ontario.xlsx", "climate_daily_Ontario.xlsx"


def test_months_and_provenance(data):
    m = data.months
    assert m["Date"].iloc[0] == pd.Timestamp("2009-01-01")
    assert m["Date"].iloc[-1] == pd.Timestamp("2026-05-01")
    counts = m["provenance"].value_counts().to_dict()
    assert counts == {"observed": 120, "reconstructed": 84, "provisional": 5}
    assert (m["cases"] >= 0).all() and (m["population"] > 0).all()


def test_reconstructed_years_keep_their_annual_totals(root, data):
    """2009-2015 are split across months with the shares of 2016, keeping each annual total."""
    raw = pd.read_excel(root/"data"/CASES)
    raw["Date"] = pd.to_datetime(raw["date"])
    raw["cases"] = pd.to_numeric(raw["cases"], errors="coerce")
    d = data.months
    for y in range(2009, 2016):
        assert d.loc[d["Date"].dt.year == y, "cases"].sum() == raw.loc[raw["Date"].dt.year == y, "cases"].sum()
    c16 = d.loc[d["Date"].dt.year == 2016, "cases"].to_numpy(float)
    shares16 = c16/c16.sum()
    c09 = d.loc[d["Date"].dt.year == 2009, "cases"].to_numpy(float)
    assert np.abs(c09 - c09.sum()*shares16).max() <= 1.0        # largest-remainder rounding


def test_study_design(data, data_trend):
    assert len(data.train_rows) == 167 and len(data.validation_rows) == 42
    assert len(data.fit_rows) == 135
    assert data.months["Date"].iloc[data.fit_rows[0]] == pd.Timestamp("2011-09-01")
    assert len(data.folds) == 11
    assert sum(len(f.test) for f in data.folds) == 66
    for f in data.folds:                                         # no fold reads a month after its origin
        assert f.train.max() <= f.origin < f.test.min()
    assert round(data.alpha, 4) == 0.4388                       # around M0 = season only (the default)
    assert round(data_trend.alpha, 4) == 0.0759                 # around M0 = season + trend


def test_weather_anomalies_are_standardised_on_the_reference_years(data):
    ref = data.ref_days
    for name in ("A", "Dc", "W"):
        x = np.asarray(data.driver(name, omega=0.1, t_base=0.0), float)
        assert np.isfinite(x[ref]).all()
        assert abs(x[ref].mean()) < 1e-6 and abs(x[ref].std() - 1.0) < 1e-3


def test_updated_records(root):
    """data/updated: cases to Aug 2026, Feb-May 2026 revised, weather to 30 Aug 2026."""
    S = Settings(n_jobs=1, cases_file=str(root/"data"/"updated"/CASES),
                 climate_file=str(root/"data"/"updated"/CLIMATE))
    u = load_data(S)
    assert u.months["Date"].iloc[-1] == pd.Timestamp("2026-08-01")
    assert u.months.loc[u.months["Date"].dt.year == 2026, "cases"].sum() == 2088
    assert u.daily["Date"].max() == pd.Timestamp("2026-08-30")
