"""Settings.population_column: another denominator, e.g. the population living in risk areas."""
import numpy as np
import pandas as pd
import pytest

from simple_lyme import Settings, load_data
from simple_lyme.future import future_population


@pytest.fixture(scope="module")
def risk_workbook(root, tmp_path_factory, data):
    """The cases workbook plus a synthetic population_at_risk = population x a share rising 0.15 -> 0.60."""
    w = pd.read_excel(root/"data"/"human_cases_lyme_Ontario.xlsx")
    pop = data.months.set_index("Date")["population"]
    dates = pd.to_datetime(w["date"]).dt.to_period("M").dt.to_timestamp()
    share = np.interp((dates - dates.iloc[0]).dt.days, [0, (dates.iloc[-1] - dates.iloc[0]).days], [0.15, 0.60])
    w["population_at_risk"] = [pop.get(d, np.nan)*s for d, s in zip(dates, share)]
    path = tmp_path_factory.mktemp("risk")/"cases_with_risk_population.xlsx"
    w.to_excel(path, index=False)
    return path, w, dates, share


def test_offset_and_rate_use_the_column(data, risk_workbook):
    path, w, dates, share = risk_workbook
    S = Settings(n_jobs=1, cases_file=str(path), population_column="population_at_risk")
    m0, m1 = data.months, load_data(S).months
    assert np.array_equal(m0["cases"], m1["cases"])
    assert np.allclose(m1["offset"], np.log(m1["population"]/1e5))
    assert np.allclose(m1["offset"] - m0["offset"], np.log(share[:len(m1)]))
    assert np.allclose(m1["rate"], m1["cases"]/m1["population"]*1e5)


def test_missing_values_and_columns_are_refused(root, risk_workbook, tmp_path):
    path, w, _, _ = risk_workbook
    w2 = w.copy()
    w2.loc[5, "population_at_risk"] = np.nan
    gap = tmp_path/"gap.xlsx"
    w2.to_excel(gap, index=False)
    with pytest.raises(ValueError):
        load_data(Settings(n_jobs=1, cases_file=str(gap), population_column="population_at_risk"))
    with pytest.raises(ValueError):
        load_data(Settings(n_jobs=1, population_column="population_at_risk"))


def test_months_to_forecast_continue_the_latest_growth(risk_workbook):
    path, w, dates, _ = risk_workbook
    S = Settings(n_jobs=1, cases_file=str(path), population_column="population_at_risk")
    d = load_data(S)
    fut = pd.date_range(d.months["Date"].iloc[-1] + pd.DateOffset(months=1), periods=20, freq="MS")
    p = future_population(S, d.months, fut)
    given = w.assign(Date=dates).set_index("Date")["population_at_risk"]
    for day, v in zip(fut, p):
        if day in given.index and np.isfinite(given[day]):
            assert abs(v - given[day]) < 1e-6          # the workbook's value where it has one
    assert np.all(np.asarray(p) > 0)
    yearly = pd.Series(p, index=fut).groupby(fut.year).mean()
    assert np.all(np.diff(yearly.to_numpy()) > 0)      # the share at risk rises: so does the extrapolation
