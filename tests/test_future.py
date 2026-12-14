"""The forecast module (simple_lyme/future.py): the months to forecast and their weather scenarios."""
import numpy as np
import pandas as pd

from simple_lyme.future import analog_shifts, extend, parse_month


def test_months_to_forecast_have_a_finite_log_rate(data):
    """Months without a count get a log rate of 0 (never read), not NaN, which would spread through the
    interpolated incidence memory and make every scenario's fitted months NaN."""
    last = data.months["Date"].iloc[-1]
    months, daily = extend(data, last + pd.DateOffset(months=7))
    new = months["cases"].isna().to_numpy()
    assert new.sum() == 7 and new[-7:].all()
    assert np.isfinite(months["log_rate"]).all()
    assert (months.loc[new, "log_rate"] == 0).all()
    assert np.isfinite(months["offset"]).all()                   # a population for every month to forecast
    assert daily["Date"].iloc[-1] >= pd.Timestamp(f"{(last + pd.DateOffset(months=7)).year + 2}-12-31")


def test_analog_years_cover_the_unknown_days(data):
    months, daily = extend(data, pd.Timestamp("2027-12-01"))
    known = int(np.flatnonzero(daily["T"].notna().to_numpy())[-1])
    last = int((pd.Timestamp("2027-12-31") - daily["Date"].iloc[0]).days)
    shifts = analog_shifts(daily["Date"], known, last)
    assert shifts and all(k >= 1 for k in shifts)


def test_months_are_read_in_both_forms():
    assert parse_month("2026-01") == pd.Timestamp("2026-01-01")
    assert parse_month("31-12-2026") == pd.Timestamp("2026-12-01")
