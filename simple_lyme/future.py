"""Forecasting ahead: the months that have no count yet, with the DD-SINDy model selected in a finished run.

    python run_future.py --start 2026-01 --end 2027-12    # 2026 and 2027, forecast from 1 Jan 2026
    python run_future.py --end 2027-12                    # from the last month with a count to December 2027
    python run_future.py                                  # the 12 months after the last month with a count
    python run_future.py --origin 2024-12 --months 24     # a backtest: forecast from an earlier month, compare

In a notebook:  res = future_forecast(S, start="2026-01", end="2027-12");  save_forecast(res, folder).

The validation forecasts of the main analysis read the weather that happened.  A forecast of months that have
not happened cannot, so this module replaces what is unknown by scenarios and carries the uncertainty through.

How the forecast is made
1. The model is the candidate selected in a finished run (its results folder): its mechanism groups, lag
   axis and settings (sigma, omega, T_b, lambda) are kept as selected; nothing is selected again.  Its
   coefficients are estimated again, as in the run (sparse negative-binomial fit; dispersion of M0 on the
   same months), on every month with a count and a complete memory history up to the forecast ORIGIN - the
   last month whose data the forecast may use.
2. The months after the origin are added without counts.  Their weather is unknown, so it is filled in by
   scenarios, and the tick model is run again on each:
     "analogs"      the same calendar days of an earlier year of the record, one scenario per year (for a
                    horizon of more than a year: consecutive earlier years, e.g. 2024-25 for 2026-27);
     "climatology"  the day-of-year mean of the known days (one smooth scenario: no weather uncertainty).
   Up to the last known day every scenario has the observed weather, so the fitted months, and the memory
   the forecast starts from, are the same in all of them (checked: an error is raised otherwise).
3. In each scenario the forecast runs month by month (model.forecast, equation 19 of the manuscript): the
   incidence memory reads the observed counts up to the origin and the forecast's own values after it.
   Besides this mean path, `n_paths` paths draw each month's count from NegBin(mu, alpha_f) and feed the
   DRAWN count back as memory, so the intervals include the noise of the counts the forecast feeds itself
   (the plug-in intervals of the main analysis leave it out); the scenarios add the unknown weather.
   alpha_f is the dispersion of the model's own forecasts from earlier origins - refitted at each origin,
   weather as observed, maximum likelihood - one value for each year of lead (leads 1-12, 13-24, ...), so
   the intervals are as wide as this model's forecasts have actually been wrong at that distance.  (The
   dispersion used in the fit is M0's, as in the run; it also holds the season-only model's misfit and
   would make the intervals too wide.)  Only months up to the origin enter alpha_f.
4. Every month gets the mean of the scenarios' mean paths (the central forecast) and the median and the 50%
   and 90% intervals of all simulated paths, each scenario weighted equally.
5. Every calendar year the forecast reaches gets a total: the months of that year reported up to the origin
   (if any) plus the forecast months, with the interval of the simulated paths.
6. If months after the origin have been reported since (a backtest, or a forecast made from an earlier
   month on purpose), the forecast is scored on them: RMSE, the recursive seasonal naive forecast from the
   same origin, the coverage of the intervals, and the same forecast with the weather that happened.

What the forecast does not know.  The parameter uncertainty of the kernels and the uncertainty of the model
choice are not in the intervals (the dispersion alpha_f holds what they cost on earlier origins, on
average).  Analog years are past weather: they carry no warming trend.  In the main analysis the model has
no term for the spread of the endemic area or for changes in reporting; growth is carried by the incidence
memory and the simulated ticks only (with Settings.trend = True a linear trend is carried forward as well).  Counts of the current year are provisional and may still rise, and a forecast made
from them inherits that.  Read the forecast as a conditional projection, not as a prediction of record.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Data, load_data, m0_alpha, month_columns
from .glm import nb_alpha_ml
from .library import history_complete
from .model import baseline, design, equation_text, fit, forecast, kernels, rmse
from .search import spec_of
from .ticks import simulate_ticks

WEATHER = ["T", "Tmin", "Tmax"]
QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
MIN_PAIRS = 12                    # forecast-observation pairs needed to estimate a dispersion for a year of lead
MONTH = pd.DateOffset(months=1)


# ---- small helpers ----------------------------------------------------------------------------------
def parse_month(x):
    """'2026-01', '2026-01-31', '1-1-2026' or '31-12-2026' (day first), a date -> the first day of that month."""
    if x is None:
        return None
    if not isinstance(x, str):
        return pd.Timestamp(x).to_period("M").to_timestamp()
    s = x.strip()
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})(?:[-/.]\d{1,2})?", s)
    if m:
        year, month = int(m[1]), int(m[2])
    else:
        m = re.fullmatch(r"(?:\d{1,2}[-/.])?(\d{1,2})[-/.](\d{4})", s)
        if not m:
            raise ValueError(f"cannot read {x!r} as a month: write YYYY-MM (2026-01) or day-month-year (1-1-2026)")
        year, month = int(m[2]), int(m[1])
    if not 1 <= month <= 12:
        raise ValueError(f"cannot read {x!r} as a month: the month must be 1-12")
    return pd.Timestamp(year, month, 1)


def _span(dates):
    """'Jan-Aug' for the months of one year, 'Jan' for one month, '' for none."""
    dates = pd.DatetimeIndex(dates)
    if not len(dates):
        return ""
    return f"{dates[0]:%b}" if len(dates) == 1 else f"{dates[0]:%b}-{dates[-1]:%b}"


def _row_of(dates, month):
    hit = np.flatnonzero(pd.DatetimeIndex(dates) == pd.Timestamp(month))
    return int(hit[0]) if len(hit) else None


def selected_model(S, model=None):
    """(ladder row, True if `model` was given) of the model to forecast with: the one selected in the finished
    run of S.results_dir, or the ladder candidate called `model` (e.g. "c+A+Na | calendar")."""
    path = Path(S.results_dir)/"ddsindy_results.xlsx"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist: run the analysis first (run_all.py or notebook 01); "
                                "the forecast uses the model selected there")
    wb = pd.read_excel(path, sheet_name=["ladder", "summary"])
    ladder = wb["ladder"]
    ladder["terms"] = ladder["terms"].fillna("").astype(str)
    name = wb["summary"].set_index("item")["value"]["model"] if model is None else str(model)
    key = lambda v: re.sub(r"\s+", "", str(v)).lower()
    hit = ladder[ladder["model"].map(key) == key(name)]
    if not len(hit):
        raise ValueError(f"no candidate called {name!r} in the ladder of {path}; candidates look like "
                         f"{ladder['model'].iloc[0]!r}")
    row = hit.iloc[0]
    if not row["terms"]:
        raise ValueError("M0 (season only) has no memory terms: it repeats the same season every year; "
                         "choose a candidate with memory terms")
    return row, model is not None


def option_suffix(res):
    """What the file names add when the forecast was not made with the default options."""
    out = "" if res["weather"] == "analogs" else f"_{res['weather']}"
    if res["model_given"]:
        out += "_" + re.sub(r"[^A-Za-z0-9]+", "_", res["summary"]["model"]).strip("_")
    return out


# ---- the months and the weather after the origin --------------------------------------------------------
def future_population(S, months, new):
    """Population of the months to forecast: the value in the cases workbook where it has one (it lists the
    whole current year), otherwise the last known value grown at the mean yearly rate of the last ten years.
    The column is the run's denominator (Settings.population_column, default "population")."""
    new = pd.DatetimeIndex(new)
    raw = pd.read_excel(S.cases_file)
    raw.columns = [str(x).strip().lower() for x in raw.columns]
    raw["date"] = pd.to_datetime(raw["date"]).dt.to_period("M").dt.to_timestamp()
    raw["population"] = pd.to_numeric(raw[str(S.population_column).strip().lower()], errors="coerce")
    known = raw.dropna(subset=["population"]).drop_duplicates("date").set_index("date")["population"]
    pop = known.reindex(new).to_numpy(float)
    if np.isnan(pop).any():
        yearly = months.groupby(months["Date"].dt.year)["population"].mean()
        yearly = pd.concat([yearly, known.groupby(known.index.year).mean()])
        yearly = yearly[~yearly.index.duplicated(keep="last")].sort_index().tail(11)
        growth = float(np.polyfit(yearly.index.to_numpy(float), np.log(yearly.to_numpy(float)), 1)[0])
        last_year, last_pop = int(yearly.index[-1]), float(yearly.iloc[-1])
        trend = last_pop*np.exp(growth*(new.year.to_numpy() - last_year))
        pop = np.where(np.isnan(pop), trend, pop)
    return pop


BUFFER_YEARS = 2                  # years of daily record kept after the last forecast month (see extend)


def extend(data, last_month):
    """The months table through `last_month` (months without a count added) and the daily table through
    31 December BUFFER_YEARS years later (weather missing after the last observed day).

    The buffer is for the tick model (ticks.py, unchanged): in the last months of whatever record it is
    given, its larva-to-nymph rate and the yearly moult day fall back to end-of-record rules, so the
    simulated ticks there depend on where the record stops.  With the buffer the forecast months lie far
    from the end and are not touched by this (checked: 2 or 3 buffer years give the same forecast).  No
    month reads a buffer day: every memory term looks back."""
    S, m = data.S, data.months
    new = pd.date_range(m["Date"].iloc[-1] + MONTH, last_month, freq="MS")
    keep = ["Date", "cases", "population", "provenance", "split"]
    if len(new):
        add = pd.DataFrame(dict(Date=new, cases=np.nan, population=future_population(S, m, new),
                                provenance="no count yet", split="forecast"))
        months = pd.concat([m[keep], add], ignore_index=True)
    else:
        months = m[keep].copy()
    daily = data.daily
    months = month_columns(months, daily["Date"].iloc[0], S)
    # a month without a count gets a log rate of 0, which no fit and no forecast reads (the forecast replaces
    # it by its own values); left as NaN it would spread through the interpolated incidence memory
    months["log_rate"] = months["log_rate"].fillna(0.0)
    days = pd.date_range(daily["Date"].iloc[0], f"{pd.Timestamp(last_month).year + BUFFER_YEARS}-12-31", freq="D")
    if len(days) > len(daily):
        daily = daily.set_index("Date").reindex(days).rename_axis("Date").reset_index()
    return months, daily


def analog_shifts(dates, end_day, last_day):
    """The numbers of years k by which the unknown days (end_day + 1 ... last_day) can be shifted back so
    that every one of them falls on a known day of the record."""
    dates = pd.DatetimeIndex(dates)
    out = []
    for k in range(1, 60):
        first = (dates[end_day + 1] - pd.DateOffset(years=k) - dates[0]).days
        last = (dates[last_day] - pd.DateOffset(years=k) - dates[0]).days
        if first < 0:
            break
        if last <= end_day:
            out.append(k)
    return out


def scenario_weather(daily, end_day, last_day, mode, k=0):
    """The daily table with every day after `end_day` replaced.  Days up to `last_day` (the end of the last
    forecast month): "analog" = the same calendar day k years earlier (29 February reads 28 February);
    "climatology" = the day-of-year mean of the days up to end_day.  The buffer days after last_day, which
    no month reads, always get the climatology.  Returns (table, label of the weather used)."""
    d = daily.copy()
    dates = pd.DatetimeIndex(d["Date"])
    vals = np.array(d[WEATHER].to_numpy(float), copy=True)
    doy = np.minimum(dates.dayofyear.to_numpy(), 365)
    clim = pd.DataFrame(vals[:end_day + 1], columns=WEATHER).groupby(doy[:end_day + 1]).mean()
    vals[end_day + 1:] = clim.reindex(doy[end_day + 1:]).to_numpy()
    idx = np.arange(end_day + 1, last_day + 1)
    if mode == "climatology" or not len(idx):
        label = "climatology"
    else:
        src = ((dates[idx] - pd.DateOffset(years=int(k))) - dates[0]).days.to_numpy()
        if src.min() < 0 or src.max() > end_day:
            raise ValueError("an analog year must lie inside the record, before the forecast origin")
        vals[idx] = vals[src]
        y0, y1 = dates[src[0]].year, dates[src[-1]].year
        label = f"{y0}" if y0 == y1 else f"{y0}-{str(y1)[2:]}"
    if np.isnan(vals).any():
        raise ValueError("the scenario weather has gaps (is the weather record shorter than a year?)")
    d[WEATHER] = vals
    return d, label


def scenario_data(data, months, daily):
    """The Data object of one scenario: the extended months, its weather, the tick model run on it."""
    ticks = simulate_ticks(daily["Date"], daily["T"], params=data.tick_params or None)
    return Data(data.S, months, daily, ticks, dict(data.tick_params))


# ---- how wrong this model's forecasts have been ------------------------------------------------------
def fitted_rows(data, origin):
    """Months with a count and a complete memory history, up to the origin (every month, training or
    validation: the forecast uses all the data it has)."""
    S = data.S
    ok = history_complete(data)
    if not S.fit_reconstructed:
        ok &= (data.months["provenance"] != "reconstructed").to_numpy()
    if S.first_fitted:
        ok &= (data.months["Date"] >= pd.Timestamp(S.first_fitted)).to_numpy()
    rows = np.flatnonzero(ok)
    return rows[rows <= origin]


def earlier_origins(data, spec, origin, n_leads):
    """The model's forecasts from earlier origins (every S.horizon months from S.first_origin), refitted at
    each to the months up to it, with the observed weather, up to n_leads months ahead - but never past
    `origin`: only what was known when the forecast is made.  One row per origin and forecast month."""
    S = data.S
    dates = data.months["Date"]
    rows_all = fitted_rows(data, origin)
    des = design(data, spec)
    o = _row_of(dates, S.first_origin)
    out = []
    while o is not None and o < origin:
        train = rows_all[rows_all <= o]
        test = np.arange(o + 1, min(o + n_leads, origin) + 1)
        if len(train) >= S.min_train_months and len(test):
            f = fit(data, spec, train, m0_alpha(data, train), des)
            mu = forecast(data, f, test, o, des)
            out.append(pd.DataFrame(dict(origin=dates.iloc[o], Date=dates.iloc[test].to_numpy(),
                                         lead=np.arange(1, len(test) + 1), observed=data.y[test], forecast=mu)))
        o += S.horizon
    cols = ["origin", "Date", "lead", "observed", "forecast"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def forecast_dispersion(back, n_leads, alpha_fit):
    """alpha_f for every year of lead: (array of length n_leads, table).  A year of lead with fewer than
    MIN_PAIRS pairs takes the value of the year before it (never a smaller one); with no earlier origin at
    all the dispersion of the fit is used."""
    alphas, table, previous = np.zeros(n_leads), [], None
    for b in range(int(np.ceil(n_leads/12))):
        lo, hi = 12*b + 1, 12*(b + 1)
        p = back[(back["lead"] >= lo) & (back["lead"] <= hi)]
        if len(p) >= MIN_PAIRS:
            a = nb_alpha_ml(p["observed"].to_numpy(float), p["forecast"].to_numpy(float))
            source = "earlier origins"
            if previous is not None and a < previous:
                a, source = previous, f"leads {lo - 12}-{hi - 12} (its own estimate was smaller)"
        elif previous is not None:
            a, source = previous, f"leads {lo - 12}-{hi - 12} (too few earlier forecasts this far ahead)"
        else:
            a, source = alpha_fit, "the fit (M0): too few earlier forecasts"
        alphas[lo - 1:hi] = a
        previous = a
        table.append(dict(leads=f"{lo}-{hi}", pairs=len(p), origins=int(p["origin"].nunique()) if len(p) else 0,
                          alpha_forecast=a, source=source,
                          rmse=rmse(p["observed"], p["forecast"]) if len(p) else np.nan))
    return alphas, pd.DataFrame(table)


def error_by_lead(back):
    if not len(back):
        return pd.DataFrame(columns=["lead", "forecasts", "rmse", "mae", "mean_error"])
    e = back.assign(error=back["forecast"] - back["observed"])
    g = e.groupby("lead")["error"]
    return pd.DataFrame(dict(forecasts=g.size(), rmse=g.apply(lambda v: float(np.sqrt(np.mean(v**2)))),
                             mae=g.apply(lambda v: float(np.mean(np.abs(v)))), mean_error=g.mean())).reset_index()


# ---- simulated paths -----------------------------------------------------------------------------------
def simulate_paths(dv, f, des, origin, path, alphas, n_paths, rng):
    """n_paths count paths over the months `path` (consecutive rows from origin + 1): each month's count is
    drawn from NegBin(mu, alpha of its lead) and fed back as incidence memory.  A drawn count of zero is fed
    back as half a case (the record has no month without a case; the floor of the log rate, 0.001 per
    100,000, would otherwise act as a shock no observed month ever gave)."""
    R = dv.S.n_basis
    xi, gamma = f["xi"], f["gamma"]
    pop = np.exp(dv.offset)
    theta = des.theta[path].copy()
    has_c = "c" in des.drivers
    if has_c:
        j = des.drivers.index("c")
        W, xi_c = des.blocks["c"]["W"], xi[j*R:(j + 1)*R]
        theta[:, j*R:(j + 1)*R] = 0.0
        v = np.tile(dv.log_rate, (n_paths, 1))
        v[:, origin + 1:] = 0.0
    lin0 = dv.offset[path] + baseline(dv, f["spec"])[path] @ gamma + theta @ xi
    Y = np.zeros((n_paths, len(path)))
    for k, i in enumerate(path):
        lin = np.full(n_paths, lin0[k])
        if has_c:
            lin += (v @ W[:, i, :].T) @ xi_c
        mu = np.exp(np.clip(lin, -30, 30))
        r = 1.0/max(float(alphas[k]), 1e-9)
        Y[:, k] = rng.negative_binomial(r, r/(r + mu))
        if has_c:
            v[:, i] = np.log(np.maximum(np.maximum(Y[:, k], 0.5)/pop[i], 1e-3))
    return Y


# ---- the forecast -------------------------------------------------------------------------------------
def future_forecast(S, origin=None, start=None, n_months=12, end=None, weather="analogs", n_paths=400,
                    seed=1, model=None, data=None, verbose=True):
    """Forecast with the model selected in the run of S.results_dir (module docstring).

    origin   the last month whose data are used (default: the last month with a count)
    start    instead of origin: the first month to forecast; the forecast is made from the month before
             (or from the last month with a count, if `start` lies further ahead)
    n_months months to forecast, counted from `start` (or from the month after the origin); `end`, the
             last month to forecast, replaces it
    weather  "analogs" or "climatology";  n_paths  simulated paths per weather scenario
    model    a candidate of the run's ladder by name (default: the selected one)
    data     the loaded data (load_data(S)); loaded here if not given

    Returns a dict: summary, monthly, calendar, totals, dispersion, scenario_means, by_lead, backtests,
    history, kernels, equation (and spec, fit, weather, model_given)."""
    if origin is not None and start is not None:
        raise ValueError("give origin or start, not both")
    if weather not in ("analogs", "climatology"):
        raise ValueError("weather must be 'analogs' or 'climatology'")
    if int(n_paths) < 1 or int(n_months) < 1:
        raise ValueError("n_paths and n_months must be at least 1")
    data = load_data(S) if data is None else data
    S = data.S
    dates = data.months["Date"]
    last_count = dates.iloc[-1]
    origin, start, end = parse_month(origin), parse_month(start), parse_month(end)
    if start is not None:
        first = start
        origin = min(start - MONTH, last_count)
    else:
        origin = last_count if origin is None else origin
        first = origin + MONTH
    o = _row_of(dates, origin)
    if origin > last_count or o is None:
        raise ValueError(f"the origin {origin:%Y-%m} is not a month with a count (the counts run from "
                         f"{dates.iloc[0]:%Y-%m} to {last_count:%Y-%m})")
    if origin < pd.Timestamp(S.first_origin):
        raise ValueError(f"the origin must be {pd.Timestamp(S.first_origin):%Y-%m} or later: the months of "
                         f"{S.reconstructed_years[0]}-{S.reconstructed_years[1]} were split with the monthly shares "
                         f"of {S.reconstructed_years[1] + 1}")
    end = first + pd.DateOffset(months=int(n_months) - 1) if end is None else end
    if end < first:
        raise ValueError(f"the last month to forecast ({end:%Y-%m}) lies before the first ({first:%Y-%m})")
    row, model_given = selected_model(S, model)
    spec = spec_of(row)

    # ---- the months to forecast and the last day of known weather
    months, daily = extend(data, end)
    path = np.arange(o + 1, len(months) if end >= last_count else _row_of(months["Date"], end) + 1)
    L = len(path)
    fdates = pd.DatetimeIndex(months["Date"].iloc[path])
    observed_days = int(np.flatnonzero(daily["T"].notna().to_numpy())[-1])
    end_day = min(int((origin + pd.offsets.MonthEnd(0) - daily["Date"].iloc[0]).days), observed_days)
    last_day = int((fdates[-1] + pd.offsets.MonthEnd(0) - daily["Date"].iloc[0]).days)
    if weather == "analogs":
        shifts = analog_shifts(daily["Date"], end_day, last_day)
        if not shifts:
            raise ValueError(f"no earlier year of the record can stand in for {L} unknown months after "
                             f"{origin:%Y-%m}: shorten the horizon or use weather='climatology'")
        variants = [("analog", k) for k in shifts]
    else:
        variants = [("climatology", 0)]

    # ---- the fit: the same in every scenario (nothing after the origin is read)
    rows = fitted_rows(data, o)
    if len(rows) < S.min_train_months:
        raise ValueError(f"only {len(rows)} months can be fitted up to {origin:%Y-%m} (at least {S.min_train_months})")
    alpha_fit = m0_alpha(data, rows)
    back = earlier_origins(data, spec, o, L)
    alphas, dispersion = forecast_dispersion(back, L, alpha_fit)

    f, theta_fit, means, draws, labels = None, None, [], [], []
    for n, (mode, k) in enumerate(variants):
        dv_daily, label = scenario_weather(daily, end_day, last_day, mode, k)
        dv = scenario_data(data, months, dv_daily)
        des = design(dv, spec)
        if f is None:
            f = fit(dv, spec, rows, alpha_fit, des)
            theta_fit = des.theta[rows]
            first_dv = dv
        elif not np.allclose(des.theta[rows], theta_fit, rtol=1e-8, atol=1e-10):
            raise RuntimeError("the unknown weather changed the fitted months: a driver reads days after the origin")
        means.append(forecast(dv, f, path, o, des))
        draws.append(simulate_paths(dv, f, des, o, path, alphas, int(n_paths), np.random.default_rng([int(seed), n])))
        labels.append(label)
    means, draws = np.array(means), np.vstack(draws)
    central = means.mean(0)
    q = np.quantile(draws, QUANTILES, axis=0)

    # ---- months reported since the origin (a backtest), and the simple comparator
    M = len(data.months)
    rep = path[path < M]
    nrep = len(rep)
    observed = np.full(L, np.nan)
    observed[:nrep] = data.y[rep]
    y_naive = np.r_[data.y[:o + 1], np.full(len(months) - o - 1, np.nan)]
    for i in path:                                           # the recursive seasonal naive forecast from the origin:
        y_naive[i] = y_naive[i - 12]                         # the count 12 months earlier, or its own forecast of it
    naive = y_naive[path]
    known = np.full(L, np.nan)
    if nrep:                                                 # the same fit, with the weather that happened
        known[:nrep] = forecast(data, fit(data, spec, rows, alpha_fit), rep, o)
    prov = np.r_[data.months["provenance"].to_numpy()[rep], np.full(L - nrep, "no count yet", dtype=object)]
    monthly = pd.DataFrame(dict(Date=fdates, lead=np.arange(1, L + 1), forecast=central, median=q[2],
                                q05=q[0], q25=q[1], q75=q[3], q95=q[4],
                                scenario_low=means.min(0), scenario_high=means.max(0),
                                observed=observed, provenance=prov, seasonal_naive=naive,
                                forecast_weather_observed=known, alpha_forecast=alphas))

    # ---- totals: the whole window, and every calendar year
    tq = np.quantile(draws.sum(1), QUANTILES)
    totals = dict(months=f"{fdates[0]:%Y-%m} to {fdates[-1]:%Y-%m}", n_months=L, forecast=float(central.sum()),
                  median=float(tq[2]), q05=float(tq[0]), q25=float(tq[1]), q75=float(tq[3]), q95=float(tq[4]),
                  observed=float(observed.sum()) if nrep == L else np.nan, reported_months=nrep,
                  observed_reported_months=float(observed[:nrep].sum()) if nrep else np.nan,
                  forecast_reported_months=float(central[:nrep].sum()) if nrep else np.nan)
    all_dates, y_all = pd.DatetimeIndex(dates), data.y
    calendar = []
    for year in sorted(set(fdates.year)):
        m = np.flatnonzero(fdates.year == year)
        before = np.flatnonzero((all_dates.year == year) & (np.arange(M) <= o))
        since = m[m < nrep]
        b = float(y_all[before].sum()) if len(before) else 0.0
        yq = b + np.quantile(draws[:, m].sum(1), QUANTILES)
        sq = np.quantile(draws[:, since].sum(1), QUANTILES) if len(since) else np.full(5, np.nan)
        prev = np.flatnonzero(all_dates.year == year - 1)
        calendar.append(dict(
            year=int(year), year_complete=bool(len(before) + len(m) == 12),
            months_in_total=_span(all_dates[before].append(fdates[m])), forecast_months=_span(fdates[m]),
            n_forecast_months=len(m), year_total=b + float(central[m].sum()), median=float(yq[2]),
            q05=float(yq[0]), q25=float(yq[1]), q75=float(yq[3]), q95=float(yq[4]),
            reported_before=_span(all_dates[before]), cases_reported_before=b,
            forecast_part=float(central[m].sum()),
            reported_since=_span(fdates[since]), cases_reported_since=float(observed[since].sum()) if len(since) else np.nan,
            forecast_same_months=float(central[since].sum()) if len(since) else np.nan,
            same_months_q05=float(sq[0]), same_months_q95=float(sq[4]),
            previous_year_reported=float(y_all[prev].sum()) if len(prev) == 12 else np.nan))
    calendar = pd.DataFrame(calendar)

    # ---- the summary
    fm = data.months["Date"].iloc[rows]
    summary = dict(
        origin=f"{origin:%Y-%m}", forecast_window=totals["months"], months=L,
        model=row["model"], settings=spec.settings_text(), kept=", ".join(f["kept"]) or "none",
        run=str(Path(S.results_dir).name), weather=weather, scenarios=len(variants),
        scenario_weather=", ".join(labels), paths_per_scenario=int(n_paths), seed=int(seed),
        counts_used=f"{dates.iloc[0]:%Y-%m} to {origin:%Y-%m}",
        weather_known_to=f"{daily['Date'].iloc[end_day]:%Y-%m-%d}",
        fitted_months=f"{len(rows)} ({fm.iloc[0]:%Y-%m} to {fm.iloc[-1]:%Y-%m})",
        provisional_months_fitted=int((data.months["provenance"].iloc[rows] == "provisional").sum()),
        alpha_fit=float(alpha_fit),
        alpha_forecast="; ".join(f"leads {r.leads}: {r.alpha_forecast:.3f}" for r in dispersion.itertuples()),
        earlier_origins=int(back["origin"].nunique()) if len(back) else 0,
        total_forecast=totals["forecast"], total_q05=totals["q05"], total_q95=totals["q95"])
    if nrep:
        yv = observed[:nrep]
        inside = lambda lo, hi: float(np.mean((yv >= monthly[lo].to_numpy()[:nrep]) & (yv <= monthly[hi].to_numpy()[:nrep])))
        summary.update(backtest_months=nrep, backtest_window=f"{fdates[0]:%Y-%m} to {fdates[nrep - 1]:%Y-%m}",
                       rmse_forecast=rmse(yv, central[:nrep]), rmse_median=rmse(yv, q[2][:nrep]),
                       mae_forecast=float(np.mean(np.abs(yv - central[:nrep]))),
                       rmse_seasonal_naive=rmse(yv, naive[:nrep]),
                       rmse_weather_observed=rmse(yv, known[:nrep]),
                       coverage_50=inside("q25", "q75"), coverage_90=inside("q05", "q95"))
    scen = pd.DataFrame(means.T, columns=[f"weather {x}" for x in labels])
    scen.insert(0, "Date", fdates)
    history = data.months[["Date", "cases", "provenance"]].copy()
    if verbose:
        print(f"{row['model']} ({spec.settings_text()}), fitted to {summary['fitted_months']}; forecast "
              f"{totals['months']} from {origin:%b %Y}; weather: {len(variants)} scenario(s) [{summary['scenario_weather']}]")
    return dict(summary=summary, monthly=monthly, calendar=calendar, totals=totals, dispersion=dispersion,
                scenario_means=scen, by_lead=error_by_lead(back), backtests=back, history=history,
                kernels=kernels(first_dv, f), equation=equation_text(first_dv, f), spec=spec, fit=f,
                weather=weather, model_given=model_given, origin=origin)


# ---- saving and drawing -------------------------------------------------------------------------------
def file_tag(res):
    d = res["monthly"]["Date"]
    return f"forecast_{d.iloc[0]:%Y-%m}_to_{d.iloc[-1]:%Y-%m}{option_suffix(res)}"


def save_forecast(res, out_dir):
    """Write <tag>.xlsx (every table) and <tag>_monthly.csv to out_dir; returns (workbook path, tag)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = file_tag(res)
    summary = pd.DataFrame([(k, v) for k, v in res["summary"].items()], columns=["item", "value"])
    eq = pd.DataFrame(dict(equation=res["equation"].splitlines()))
    sheets = {"summary": summary, "monthly": res["monthly"], "calendar_years": res["calendar"],
              "total": pd.DataFrame([res["totals"]]), "dispersion": res["dispersion"],
              "scenario_means": res["scenario_means"], "error_by_lead": res["by_lead"],
              "earlier_origins": res["backtests"], "kernels": res["kernels"], "equation": eq}
    path = out_dir/f"{tag}.xlsx"
    with pd.ExcelWriter(path) as xw:
        for name, t in sheets.items():
            t.to_excel(xw, sheet_name=name, index=False)
    res["monthly"].to_csv(out_dir/f"{tag}_monthly.csv", index=False, date_format="%Y-%m-%d")
    return path, tag


def plot_forecast(res, out_dir=None, tag=None, years_shown=4, close=True):
    """The forecast figure: (a) monthly counts, the central forecast, the 50% and 90% intervals, every
    weather scenario's mean path, and the months reported since the origin; (b) calendar-year totals.
    Saved as <tag>.png and <tag>.pdf in out_dir (if given).  Returns the figure when close=False."""
    import matplotlib.pyplot as plt
    blue, orange, ink, grey = "#226E8C", "#C1662D", "#111111", "#999999"
    mo, cal, hist, s = res["monthly"], res["calendar"], res["history"], res["summary"]
    origin = res["origin"]
    style = {"axes.grid": True, "grid.alpha": 0.3, "axes.spines.top": False, "axes.spines.right": False,
             "font.size": 10, "legend.fontsize": 8, "pdf.fonttype": 42}
    with plt.rc_context(style):
        fig, (ax, bx) = plt.subplots(1, 2, figsize=(13.5, 4.6), gridspec_kw=dict(width_ratios=[2.6, 1]))
        past = hist[(hist["Date"] <= origin) & (hist["Date"] > origin - pd.DateOffset(years=years_shown))]
        ax.plot(past["Date"], past["cases"], "-o", color=ink, ms=3, lw=1.2, label="reported, used by the forecast")
        prov = past[past["provenance"] == "provisional"]
        if len(prov):
            ax.plot(prov["Date"], prov["cases"], "o", color="white", mec=ink, ms=4.5, zorder=4, label="provisional")
        x = pd.DatetimeIndex([origin]).append(pd.DatetimeIndex(mo["Date"]))
        y0 = float(hist.loc[hist["Date"] == origin, "cases"].iloc[0])
        join = lambda c: np.r_[y0, mo[c].to_numpy(float)]
        ax.fill_between(x, join("q05"), join("q95"), color=blue, alpha=0.15, lw=0, label="90% interval")
        ax.fill_between(x, join("q25"), join("q75"), color=blue, alpha=0.30, lw=0, label="50% interval")
        scen = res["scenario_means"].drop(columns="Date")
        for n, c in enumerate(scen.columns):
            ax.plot(mo["Date"], scen[c], color=grey, lw=0.6, alpha=0.7,
                    label=f"weather scenarios ({scen.shape[1]})" if n == 0 and scen.shape[1] > 1 else None)
        ax.plot(x, join("forecast"), "-", color=blue, lw=2, label="DD-SINDy forecast")
        seen = mo[mo["observed"].notna()]
        if len(seen):
            ax.plot(seen["Date"], seen["observed"], "o", color=orange, ms=4.5, zorder=5,
                    label="reported since (not used)")
            late = seen[seen["provenance"] == "provisional"]
            if len(late):
                ax.plot(late["Date"], late["observed"], "o", color="white", mec=orange, ms=4.5, zorder=6,
                        label="reported since, provisional")
        ax.axvline(origin + pd.Timedelta(days=15), color=grey, lw=0.8, ls="--")
        ax.set_ylabel("reported cases per month")
        ax.set_ylim(bottom=0)
        ax.set_title(f"(a) {s['model']}: forecast {s['forecast_window']} from the end of {origin:%b %Y}",
                     loc="left", fontsize=10)
        ax.legend(loc="upper left", ncol=2, frameon=False)

        yr = hist[hist["Date"] <= origin].groupby(hist["Date"].dt.year)["cases"].agg(["sum", "size"])
        yr = yr[(yr["size"] == 12) & (yr.index >= cal["year"].min() - 6) & (~yr.index.isin(cal["year"]))]
        bx.bar(yr.index, yr["sum"], color=ink, alpha=0.75, width=0.7, label="reported")
        bx.bar(cal["year"], cal["cases_reported_before"], color=ink, alpha=0.75, width=0.7)
        bx.bar(cal["year"], cal["forecast_part"], bottom=cal["cases_reported_before"], color=blue, alpha=0.85,
               width=0.7, label="forecast")
        bx.errorbar(cal["year"], cal["year_total"], yerr=[cal["year_total"] - cal["q05"], cal["q95"] - cal["year_total"]],
                    fmt="none", ecolor=ink, capsize=4, lw=1.2, label="90% interval")
        part = cal[cal["cases_reported_since"].notna()]
        if len(part):
            bx.plot(part["year"], part["cases_reported_since"], "_", color=orange, ms=22, mew=2.5,
                    label="reported since (" + ", ".join(part["reported_since"]) + ")")
        for r in cal.itertuples():
            bx.text(r.year, r.q95, f"{r.year_total:,.0f}" + ("" if r.year_complete else "*"), ha="center",
                    va="bottom", fontsize=8)
        bx.set_xticks(list(yr.index) + list(cal["year"]))
        bx.tick_params(axis="x", labelrotation=45)
        bx.set_ylabel("cases per calendar year")
        bx.set_title("(b) calendar-year totals" + ("" if cal["year_complete"].all() else " (*: part of a year)"),
                     loc="left", fontsize=10)
        bx.legend(loc="upper left", frameon=False)
        bx.grid(axis="x", visible=False)
        fig.tight_layout()
        if out_dir is not None:
            out_dir = Path(out_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            tag = tag or file_tag(res)
            fig.savefig(out_dir/f"{tag}.png", dpi=200, bbox_inches="tight")
            fig.savefig(out_dir/f"{tag}.pdf", bbox_inches="tight")
    if close:
        plt.close(fig)
        return None
    return fig
