"""Forecasts past the last month with a count, when the weather is unknown.

    python run_future.py                                  # the 12 months after the last month with a count
    python run_future.py --start 2026-01 --end 2027-12    # the calendar years 2026 and 2027, forecast from 1 Jan 2026
    python run_future.py --end 2027-12                    # from the last month with a count to December 2027
    python run_future.py --origin 2025-08                 # a backtest: forecast from an earlier month and compare

In a notebook: future_forecast(S, start="2026-01", end="2027-12").

How the forecast is made
1. The model is the candidate selected in a finished run (its results folder): its mechanism groups, lag
   axis and settings (sigma, omega, T_b, lambda) are kept as they were selected; nothing is re-selected.
   Its coefficients are re-estimated, as in the run (sparse negative-binomial fit, dispersion of M0 on the
   same months), on every month with a count and a complete memory history up to the forecast origin.
2. The months after the origin are added without counts.  Their weather is not known, so it is filled in by
   scenarios, and the tick model is re-run on each:
     "analogs"      the same calendar days of each earlier year of the record (one scenario per year; for a
                    horizon of more than a year, consecutive earlier years, e.g. 2024-25 for 2026-27);
     "climatology"  the day-of-year mean of the known days (one smooth scenario).
   Up to the last known day every scenario has the observed weather, so the fitted months, and the memory the
   forecast starts from, are the same in all of them (this is checked).
3. In each scenario the forecast runs month by month (model.forecast): the incidence memory reads the observed
   counts up to the origin and the forecast's own values after it.  Besides this mean path, `n_paths` paths
   draw each month's count from NegBin(mu, alpha_f) and feed the drawn count back as memory, so the intervals
   include the noise of the counts the forecast feeds itself; the scenarios add the unknown weather.
   alpha_f is the dispersion of the model's own forecasts from earlier origins, one for each year of lead
   (leads 1-12, 13-24, ...; refitted at each origin, weather as observed, maximum likelihood), so the
   intervals reflect how far this model's forecasts have actually been from the counts at that distance.
   (The dispersion used in the fit is M0's, as in the run: it also holds the season-only model's misfit, so
   it is larger and would make the intervals too wide.)
4. Every month gets the mean of the scenario mean paths (the central forecast), and the median and the 50%
   and 90% intervals of all simulated paths, each scenario weighted equally.
5. Every calendar year the forecast reaches gets a total: the months of that year reported before the
   forecast starts (if any) plus the forecast months, with the intervals of the simulated paths.

The window.  A forecast is made from a month with a count (the origin) and uses the data up to that month
only.  With a start month the origin is the month before it, so a start of 2026-01 forecasts from December
2025 and the months reported since (here January - August 2026) can be compared with the forecast.  A start
later than the month after the last count is forecast from the last count, and the months in between are
forecast as well.

What it leaves out: the uncertainty of the coefficients and of the model choice.  Backtests (an origin with
counts after it) show how forecasts made this way did against what happened.
"""
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .data import Data, load_data, m0_alpha, month_columns
from .extras import weather_after
from .glm import nb_alpha_ml
from .library import history_complete
from .model import baseline, design, fit, forecast, rmse
from .search import spec_of
from .ticks import simulate_ticks

QUANTILES = (0.05, 0.25, 0.50, 0.75, 0.95)


# ---- the model of a finished run ---------------------------------------------------------------------
def selected_row(results_dir, model=None):
    """The ladder row of the run's selected candidate (or of `model`, a name such as 'c+A+Na | degree-day'):
    its mechanism groups, axis and best settings."""
    x = pd.read_excel(Path(results_dir)/"ddsindy_results.xlsx", sheet_name=["summary", "ladder"])
    summary = x["summary"].set_index("item")["value"]
    name = model or summary["model"]
    lad = x["ladder"]
    r = lad[lad["model"] == name]
    if not len(r):
        raise ValueError(f"no candidate {name!r} in the ladder of {results_dir}; for example: "
                         + ", ".join(lad.sort_values("cv_rmse")["model"].head(5)))
    row = r.sort_values("cv_rmse").iloc[0].to_dict()
    row["terms"] = "" if pd.isna(row["terms"]) else str(row["terms"])
    row["selected_in_run"] = bool(name == summary["model"])
    if model is None and spec_of(row).settings_text() != summary.get("settings", spec_of(row).settings_text()):
        raise ValueError("the ladder row of the selected model does not match the run's summary")
    return row


def fit_rows_until(data, origin):
    """The months the run's rules would fit, up to the origin: a complete memory history (the widest window
    searched), and the run's choices on the reconstructed months and the first fitted month."""
    S = data.S
    ok = history_complete(data) & (np.arange(len(data.months)) <= origin)
    if not S.fit_reconstructed:
        ok &= (data.months["provenance"] != "reconstructed").to_numpy()
    if S.first_fitted:
        ok &= (data.months["Date"] >= pd.Timestamp(S.first_fitted)).to_numpy()
    return np.flatnonzero(ok)


# ---- the window -----------------------------------------------------------------------------------------
def month_of(text):
    """The first day of the month of '2026-01', '2026-01-01', '1-1-2026' or '31-12-2026' (day first)."""
    s = str(text).strip()
    dayfirst = re.fullmatch(r"\d{1,2}[-/.]\d{1,2}[-/.]\d{4}", s) is not None
    return pd.to_datetime(s, dayfirst=dayfirst).to_period("M").to_timestamp()


def resolve_window(data, origin=None, n_months=12, start=None, end=None):
    """(origin row, number of months to forecast, note).  The origin is `origin`, or the month before `start`,
    or the last month with a count; the forecast runs to `end`, or for n_months months (counted from `start`
    when it is given).  A start after the month that follows the last count is forecast from the last count."""
    if start is not None and origin is not None:
        raise ValueError("give an origin or a start, not both")
    dates = data.months["Date"]
    last = dates.iloc[-1]
    note, first = "", None
    if start is not None:
        first = month_of(start)
        o_date = first - pd.DateOffset(months=1)
        if o_date > last:
            note = (f"there are no counts after {last:%b %Y}, so the forecast is made from {last:%b %Y} and starts "
                    f"in {last + pd.DateOffset(months=1):%b %Y}")
            o_date = last
    elif origin is not None:
        o_date = month_of(origin)
    else:
        o_date = last
    hit = np.flatnonzero(dates.to_numpy() == np.datetime64(o_date))
    if not len(hit):
        raise ValueError(f"no month {o_date:%Y-%m} with a count to forecast from (counts: "
                         f"{dates.iloc[0]:%Y-%m} - {last:%Y-%m})")
    if end is not None:
        e = month_of(end)
    elif first is not None:
        e = first + pd.DateOffset(months=int(n_months) - 1)
    else:
        e = o_date + pd.DateOffset(months=int(n_months))
    n = (e.year - o_date.year)*12 + e.month - o_date.month
    if n < 1:
        raise ValueError(f"the last month to forecast ({e:%b %Y}) must come after {o_date:%b %Y}")
    return int(hit[0]), int(n), note


def span(dates):
    """'Jan-Aug' (or 'Sep') for consecutive months of one year."""
    d = pd.Series(pd.to_datetime(pd.Series(dates))).reset_index(drop=True)
    if not len(d):
        return ""
    return f"{d.iloc[0]:%b}" if d.iloc[0] == d.iloc[-1] else f"{d.iloc[0]:%b}-{d.iloc[-1]:%b}"


# ---- the months and the weather after the origin ------------------------------------------------------
def _population(S, data, origin, dates):
    """The population of each month to forecast: the workbook's, when its year is not later than the
    origin's (published by then); otherwise the latest yearly value up to the origin, grown at the latest
    year-on-year rate (Ontario's growth changed fast after 2023, so a longer trend would overshoot)."""
    w = pd.read_excel(S.cases_file)
    w.columns = [str(c).strip().lower() for c in w.columns]
    w["Date"] = pd.to_datetime(w["date"]).dt.to_period("M").dt.to_timestamp()
    pcol = str(S.population_column).strip().lower()           # the denominator of the run (Settings)
    w["population"] = pd.to_numeric(w[pcol], errors="coerce")
    given = w.dropna(subset=["population"]).drop_duplicates("Date").set_index("Date")["population"]
    past = data.months.iloc[:origin + 1]
    yearly = past.groupby(past["Date"].dt.year)["population"].mean()
    last_year, last_pop = int(yearly.index[-1]), float(yearly.iloc[-1])
    growth = float(yearly.iloc[-1]/yearly.iloc[-2]) if len(yearly) > 1 else 1.0
    o_year = int(past["Date"].iloc[-1].year)
    out, source = [], []
    for d in dates:
        if d.year <= o_year and d in given.index:
            out.append(float(given[d])); source.append("workbook")
        else:
            out.append(last_pop*growth**(d.year - last_year)); source.append("latest yearly growth continued")
    return np.array(out), source


def forecast_months(data, origin, n_months):
    """The months up to the origin, then `n_months` months without counts."""
    S = data.S
    keep = ["Date", "cases", "population", "provenance"]
    past = data.months.iloc[:origin + 1][keep].assign(split="training")
    dates = pd.date_range(past["Date"].iloc[-1] + pd.DateOffset(months=1), periods=n_months, freq="MS")
    pop, source = _population(S, data, origin, dates)
    fut = pd.DataFrame(dict(Date=dates, cases=np.nan, population=pop, provenance="forecast", split="forecast"))
    months = month_columns(pd.concat([past, fut], ignore_index=True), data.daily["Date"].iloc[0], S)
    # The months to forecast have no log rate.  A placeholder keeps the incidence library finite: a month
    # never reads a later one (its weights there are zero, but 0 x NaN would still be NaN), and the forecast
    # replaces these values by its own.
    months.loc[months["split"] == "forecast", "log_rate"] = 0.0
    return months, source


def known_weather_end(data, origin):
    """The last day whose weather counts as known at the origin: the last observed day when the origin is the
    last month with a count (the real forecast); the origin month's last day in a backtest."""
    last_obs = data.daily["Date"].max()
    if origin == len(data.months) - 1:
        return last_obs
    return min(last_obs, data.months["Date"].iloc[origin] + pd.offsets.MonthEnd(0))


def weather_scenarios(data, months, known_end, mode="analogs"):
    """[(label, daily weather)]: the observed weather up to known_end, then each scenario up to the midpoint
    of the last month to forecast (the last day a forecast reads)."""
    first = data.daily["Date"].iloc[0]
    last_day = first + pd.Timedelta(days=int(months["day"].iloc[-1]))
    dates = pd.date_range(first, last_day, freq="D")
    known = data.daily[data.daily["Date"] <= known_end]
    base = pd.DataFrame(dict(Date=dates)).merge(known, on="Date", how="left")
    end_day = len(known) - 1
    if base.loc[:end_day, ["T", "Tmin", "Tmax"]].isna().any().any():
        raise ValueError("the known weather has gaps")
    if mode == "climatology":
        return [("climatology", weather_after(base, end_day, "climatology", 0))]
    if mode != "analogs":
        raise ValueError("weather must be 'analogs' or 'climatology'")
    out = []
    for k in range(1, 60):
        src_first = dates[end_day + 1] - pd.DateOffset(years=k)
        src_last = dates[-1] - pd.DateOffset(years=k)
        if src_first < first:
            break
        if src_last > dates[end_day]:
            continue
        out.append((f"{src_first.year}-{str(src_last.year)[2:]}", weather_after(base, end_day, "analog", k)))
    if not out:
        raise ValueError("no earlier year has weather for the whole horizon")
    return out


def scenario_data(data, months, daily):
    """A Data object for these months and this daily weather; the tick model is re-run on it."""
    ticks = simulate_ticks(daily["Date"], daily["T"], params=data.tick_params or None)
    return Data(data.S, months, daily, ticks, dict(data.tick_params))


# ---- forecasts -------------------------------------------------------------------------------------
def simulate_paths(d, f, des, origin, n_rows, alpha, n_paths, rng):
    """Counts of `n_paths` paths for the n_rows months after the origin: each month's count is drawn from
    NegBin(mu, alpha) (alpha: one value, or one per month) and fed back to the incidence memory as observed
    history (columns = months)."""
    R = d.S.n_basis
    rows = np.arange(origin + 1, origin + 1 + n_rows)
    lin0 = d.offset + baseline(d, f["spec"]) @ f["gamma"] + des.theta @ f["xi"]       # every month
    pop = np.exp(d.offset)
    has_c = "c" in des.drivers
    if has_c:
        j = des.drivers.index("c")
        W, xi_c = des.blocks["c"]["W"], f["xi"][j*R:(j + 1)*R]
        lin0 = lin0 - des.theta[:, j*R:(j + 1)*R] @ xi_c                            # the memory is redone below
        V = np.tile(d.log_rate, (n_paths, 1))
        V[:, origin + 1:] = 0.0
    Y = np.zeros((n_paths, n_rows))
    r = 1.0/np.maximum(np.broadcast_to(np.asarray(alpha, float), (n_rows,)), 1e-9)
    for k, i in enumerate(rows):
        lin = np.full(n_paths, lin0[i])
        if has_c:
            assert not np.any(W[:, i, i:]), "the incidence memory may only read earlier months"
            lin = lin + (V @ W[:, i, :].T) @ xi_c
        mu = np.exp(np.clip(lin, -30, 30))
        Y[:, k] = rng.negative_binomial(r[k], r[k]/(r[k] + mu))
        if has_c:
            V[:, i] = np.log(np.maximum(Y[:, k]/pop[i], 1e-3))
    return Y


def lead_years(n_months):
    """The leads in years: [(1, 12), (13, 24), ...], the last one cut at n_months."""
    return [(lo, min(lo + 11, n_months)) for lo in range(1, n_months + 1, 12)]


def forecast_dispersion(data, spec, origin, n_months):
    """The dispersion of the model's own forecasts from earlier origins, one for each year of lead (leads 1-12,
    13-24, ...), and the RMSE by lead.  The earlier origins are every S.horizon months from S.first_origin;
    each forecasts as far as the last year of leads that ends by the origin (the model refitted at each, the
    weather as observed).  Returns (alpha for each month to forecast, table by year of lead, the forecasts,
    the RMSE by lead)."""
    S = data.S
    dates = data.months["Date"]
    end = dates.iloc[origin]
    des = design(data, spec)
    years = lead_years(n_months)
    out, o = [], pd.Timestamp(S.first_origin)
    while o + pd.DateOffset(months=years[0][1]) <= end:
        reach = max(hi for _, hi in years if o + pd.DateOffset(months=hi) <= end)
        at = np.flatnonzero(dates.to_numpy() == np.datetime64(o))
        if len(at):
            at = int(at[0])
            train = fit_rows_until(data, at)
            if len(train) >= S.min_train_months:
                f = fit(data, spec, train, m0_alpha(data, train), des)
                rows = np.arange(at + 1, at + 1 + reach)
                out.append(pd.DataFrame(dict(origin=dates.iloc[at], Date=dates.iloc[rows].to_numpy(),
                                             lead=np.arange(1, reach + 1), y=data.y[rows],
                                             mu=forecast(data, f, rows, at, des))))
        o = o + pd.DateOffset(months=S.horizon)
    if not out:
        raise ValueError("no earlier origin leaves room for a forecast of this length: shorten the horizon")
    bt = pd.concat(out, ignore_index=True)
    alpha, table = np.empty(n_months), []
    for lo, hi in years:
        t = bt[bt["lead"].between(lo, hi)]
        if not len(t):
            raise ValueError(f"no earlier origin leaves room for a forecast {hi} months ahead: shorten the horizon")
        a = nb_alpha_ml(t["y"].to_numpy(float), t["mu"].to_numpy(float))
        alpha[lo - 1:hi] = a
        table.append(dict(leads=f"{lo}-{hi}", earlier_origins=t["origin"].nunique(), months=len(t),
                          alpha_forecast=a, rmse=rmse(t["y"], t["mu"])))
    by_lead = (bt.groupby("lead").apply(lambda t: pd.Series(dict(n=len(t), rmse=rmse(t["y"], t["mu"]))),
                                        include_groups=False).reset_index())
    return alpha, pd.DataFrame(table), bt, by_lead


def calendar_years(data, o, dates, means, paths, obs):
    """One row per calendar year the forecast reaches: the year's total (the months reported before the
    forecast starts, plus the forecast months: mean of the scenarios, median and intervals of the simulated
    paths) and, where forecast months have been reported since, those months' reported and forecast totals."""
    dates = pd.Series(pd.to_datetime(pd.Series(dates))).reset_index(drop=True)
    past = data.months.iloc[:o + 1]
    out = []
    for year in sorted(dates.dt.year.unique()):
        cols = np.flatnonzero((dates.dt.year == year).to_numpy())
        before = past[past["Date"].dt.year == year]
        c_before = float(before["cases"].sum())
        tq = np.quantile(c_before + paths[:, cols].sum(1), QUANTILES)
        r = dict(year=int(year), forecast_months=span(dates.iloc[cols]),
                 reported_before=span(before["Date"]), cases_reported_before=c_before,
                 year_complete=bool(len(before) + len(cols) == 12),
                 year_total=c_before + float(means[:, cols].sum(1).mean()),
                 median=tq[2], q05=tq[0], q25=tq[1], q75=tq[3], q95=tq[4],
                 reported_since="", cases_reported_since=np.nan, forecast_same_months=np.nan,
                 same_months_q05=np.nan, same_months_q95=np.nan, reported_year_total=np.nan)
        rep = cols[np.isfinite(obs[cols])]
        if len(rep):
            sq = np.quantile(paths[:, rep].sum(1), QUANTILES)
            r.update(reported_since=span(dates.iloc[rep]), cases_reported_since=float(obs[rep].sum()),
                     forecast_same_months=float(means[:, rep].sum(1).mean()), same_months_q05=sq[0],
                     same_months_q95=sq[4])
            if len(rep) == len(cols) and r["year_complete"]:
                r["reported_year_total"] = c_before + float(obs[rep].sum())
        out.append(r)
    return pd.DataFrame(out)


def future_forecast(S, origin=None, n_months=12, weather="analogs", n_paths=400, seed=1, model=None, data=None,
                    verbose=True, start=None, end=None):
    """Forecast from `origin` ('YYYY-MM'; default: the last month with a count) for n_months months, or from
    `start` to `end` (see resolve_window)."""
    note = print if verbose else (lambda *a, **k: None)
    data = data or load_data(S)
    row = selected_row(S.results_dir, model)
    spec = spec_of(row)
    dates = data.months["Date"]
    o, n_months, why = resolve_window(data, origin, n_months, start, end)
    if why:
        note(why)
    o_date = dates.iloc[o]
    months, pop_source = forecast_months(data, o, n_months)
    window = f"{months['Date'].iloc[o + 1]:%b %Y} - {months['Date'].iloc[-1]:%b %Y}"
    known_end = known_weather_end(data, o)
    scen = weather_scenarios(data, months, known_end, weather)
    note(f"origin {o_date:%b %Y}: forecast {window}; weather known to {known_end:%d %b %Y}; "
         f"{len(scen)} weather scenario(s) ({weather})")

    # the coefficients: one fit, the same in every scenario
    d0 = scenario_data(data, months, scen[0][1])
    rows_fit = fit_rows_until(d0, o)
    alpha_fit = m0_alpha(d0, rows_fit)
    des0 = design(d0, spec)
    f = fit(d0, spec, rows_fit, alpha_fit, des0)
    note(f"model {spec.name} ({spec.settings_text()}); refitted to {len(rows_fit)} months "
         f"({dates.iloc[rows_fit[0]]:%b %Y} - {dates.iloc[rows_fit[-1]]:%b %Y}); kept: {', '.join(f['kept']) or 'none'}")

    # the dispersion of the model's own forecasts at these leads
    alpha_f, alpha_table, bt, by_lead = forecast_dispersion(data, spec, o, n_months)
    note("forecast dispersion " + ", ".join(f"alpha_f = {a.alpha_forecast:.3f} for leads {a.leads} "
                                            f"({a.earlier_origins} earlier origins)" for a in alpha_table.itertuples())
         + f"; in-sample alpha {alpha_fit:.3f}")

    rng = np.random.default_rng(seed)
    fut = np.arange(o + 1, o + 1 + n_months)
    means, paths = [], []
    for label, daily in scen:
        d = scenario_data(data, months, daily)
        des = design(d, spec)
        cut = int(np.flatnonzero(d.daily["Date"] <= known_end)[-1])
        same_ticks = np.allclose(d.ticks.iloc[:cut + 1].select_dtypes("number").to_numpy(),
                                 d0.ticks.iloc[:cut + 1].select_dtypes("number").to_numpy(), equal_nan=True)
        if not (same_ticks and np.allclose(des.theta[rows_fit], des0.theta[rows_fit])):
            raise RuntimeError(f"scenario {label}: the weather after {known_end:%d %b %Y} changed the past")
        means.append(forecast(d, f, fut, o, des))
        paths.append(simulate_paths(d, f, des, o, n_months, alpha_f, n_paths, rng))
    means, paths = np.array(means), np.concatenate(paths)

    q = np.quantile(paths, QUANTILES, axis=0)
    obs = np.full(n_months, np.nan)
    later = fut[fut < len(data.months)]
    obs[:len(later)] = data.y[later]
    # the seasonal naive forecast: the same month in the last year before the forecast starts (a year earlier
    # for leads 1-12, two years earlier for leads 13-24, ...)
    naive = np.array([data.y[i - 12*int(np.ceil((i - o)/12))] for i in fut])
    monthly = pd.DataFrame(dict(Date=months["Date"].iloc[fut].to_numpy(), lead=np.arange(1, n_months + 1),
                                observed=obs, forecast=means.mean(0), median=q[2], q05=q[0], q25=q[1], q75=q[3],
                                q95=q[4], scenario_min=means.min(0), scenario_max=means.max(0),
                                seasonal_naive=naive, alpha_forecast=alpha_f,
                                population=months["population"].iloc[fut].to_numpy(),
                                population_source=pop_source))
    scen_long = pd.DataFrame([dict(Date=months["Date"].iloc[i], scenario=lab, mean=m[k])
                              for (lab, _), m in zip(scen, means) for k, i in enumerate(fut)])
    tot = paths.sum(1)
    tq = np.quantile(tot, QUANTILES)
    totals = dict(months=window, forecast=float(means.sum(1).mean()), median=float(tq[2]), q05=float(tq[0]),
                  q25=float(tq[1]), q75=float(tq[3]), q95=float(tq[4]),
                  observed=float(obs.sum()) if np.isfinite(obs).all() else np.nan)
    cal = calendar_years(data, o, monthly["Date"], means, paths, obs)

    a_text = (float(alpha_table["alpha_forecast"].iloc[0]) if len(alpha_table) == 1 else
              "; ".join(f"{a.alpha_forecast:.3f} (leads {a.leads})" for a in alpha_table.itertuples()))
    summary = dict(origin=f"{o_date:%b %Y}", forecast_window=window, model=spec.name,
                   model_choice="selected in the run" if row["selected_in_run"] else "given (--model)",
                   settings=spec.settings_text(),
                   fitted_months=f"{len(rows_fit)} ({dates.iloc[rows_fit[0]]:%b %Y} - {dates.iloc[rows_fit[-1]]:%b %Y})",
                   kept=", ".join(f["kept"]), alpha_fit=alpha_fit, alpha_forecast=a_text,
                   weather=weather, scenarios=", ".join(lab for lab, _ in scen), n_paths_per_scenario=n_paths,
                   weather_known_to=f"{known_end:%d %b %Y}", seed=seed)
    ok = np.isfinite(obs)
    if ok.any():
        summary.update(backtest_months=int(ok.sum()), rmse_forecast=rmse(obs[ok], monthly["forecast"][ok]),
                       rmse_median=rmse(obs[ok], monthly["median"][ok]),
                       rmse_seasonal_naive=rmse(obs[ok], naive[ok]),
                       coverage_50=float(np.mean((obs[ok] >= q[1][ok]) & (obs[ok] <= q[3][ok]))),
                       coverage_90=float(np.mean((obs[ok] >= q[0][ok]) & (obs[ok] <= q[4][ok]))))
    return dict(summary=summary, monthly=monthly, scenarios=scen_long, totals=totals, calendar=cal,
                dispersion=alpha_table, by_lead=by_lead, backtests=bt,
                history=data.months[["Date", "cases"]].copy(), origin_row=o)


# ---- saving and drawing ------------------------------------------------------------------------------
def option_suffix(res):
    """'' for analog-year weather and the run's selected model; otherwise the weather and the model, so that a
    run with other options does not overwrite the default files."""
    s = res["summary"]
    suffix = "" if s["weather"] == "analogs" else f"_{s['weather']}"
    if not s["model_choice"].startswith("selected"):
        suffix += "_" + re.sub(r"[^A-Za-z0-9+]+", "_", s["model"]).strip("_")
    return suffix


def file_tag(res):
    """forecast_<first month>_to_<last month>, plus the options (option_suffix)."""
    m = res["monthly"]["Date"]
    return f"{m.iloc[0]:%Y-%m}_to_{m.iloc[-1]:%Y-%m}" + option_suffix(res)


def save_forecast(res, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = file_tag(res)
    path = out_dir/f"forecast_{tag}.xlsx"
    with pd.ExcelWriter(path) as xw:
        pd.DataFrame(list(res["summary"].items()), columns=["item", "value"]).to_excel(xw, sheet_name="summary", index=False)
        res["monthly"].to_excel(xw, sheet_name="monthly", index=False)
        res["calendar"].to_excel(xw, sheet_name="calendar_years", index=False)
        pd.DataFrame([res["totals"]]).to_excel(xw, sheet_name="total", index=False)
        res["dispersion"].to_excel(xw, sheet_name="dispersion", index=False)
        res["scenarios"].pivot(index="Date", columns="scenario", values="mean").reset_index().to_excel(
            xw, sheet_name="scenario_means", index=False)
        res["by_lead"].to_excel(xw, sheet_name="error_by_lead", index=False)
        res["backtests"].to_excel(xw, sheet_name="earlier_origins", index=False)
    res["monthly"].to_csv(out_dir/f"forecast_{tag}_monthly.csv", index=False)
    return path, tag


def plot_forecast(res, out_dir, tag, years_before=4):
    from .figures.common import ACC, ACC2, GREY, INK, plt
    m, s, cal = res["monthly"], res["summary"], res["calendar"]
    hist = res["history"]
    o_date = m["Date"].iloc[0] - pd.DateOffset(months=1)
    h = hist[(hist["Date"] > o_date - pd.DateOffset(years=years_before)) & (hist["Date"] <= o_date)]
    fig, ax = plt.subplots(figsize=(9, 4.0), constrained_layout=True)
    ax.plot(h["Date"], h["cases"], color=INK, lw=1.2, marker="o", ms=2.5, label="reported cases")
    for _, g in res["scenarios"].groupby("scenario"):
        ax.plot(g["Date"], g["mean"], color=GREY, lw=0.6, alpha=0.6)
    ax.plot([], [], color=GREY, lw=0.6, label="mean path of each weather scenario")
    ax.fill_between(m["Date"], m["q05"], m["q95"], color=ACC, alpha=0.15, lw=0, label="90% interval")
    ax.fill_between(m["Date"], m["q25"], m["q75"], color=ACC, alpha=0.30, lw=0, label="50% interval")
    ax.plot(m["Date"], m["forecast"], color=ACC, lw=2, label="forecast (mean of the scenarios)")
    if m["observed"].notna().any():
        ax.plot(m["Date"], m["observed"], color=ACC2, lw=1.2, marker="o", ms=3.5, label="reported since the forecast")
    ax.axvline(o_date + pd.Timedelta(days=15), color=GREY, lw=0.8, ls="--")
    # each calendar year's total, above that year's months (reported before the forecast, and forecast)
    for r in cal.itertuples():
        sel = (m["Date"].dt.year == r.year).to_numpy()
        before = h[h["Date"].dt.year == r.year]
        xs = list(m.loc[sel, "Date"]) + list(before["Date"])
        ys = [m.loc[sel, "q95"].max(), m.loc[sel, "observed"].max(), before["cases"].max()]
        head = f"{r.year}" if r.year_complete else f"{r.forecast_months} {r.year}"
        text = f"{head}: {r.year_total:,.0f}\n90%: {r.q05:,.0f}-{r.q95:,.0f}"
        if r.cases_reported_before > 0:
            text += f"\n(incl. {r.cases_reported_before:,.0f} reported {r.reported_before})"
        ax.annotate(text, (min(xs) + (max(xs) - min(xs))/2, np.nanmax(ys)), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK, linespacing=1.15,
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    top = np.nanmax([m["q95"].max(), h["cases"].max(), m["observed"].max()])
    ax.set_ylim(0, 1.3*top)
    ax.set_ylabel("reported cases per month")
    title = f"DD-SINDy {s['model']}: forecast for {s['forecast_window']}, made with the data to {s['origin']}"
    if "rmse_forecast" in s:
        n = int(s["backtest_months"])
        title += (f"\n{n} month{'s' if n > 1 else ''} reported since: RMSE {s['rmse_forecast']:.0f} (same month in the "
                  f"year before the forecast: {s['rmse_seasonal_naive']:.0f}); 90% interval covered "
                  f"{round(s['coverage_90']*n)} of {n}")
    ax.set_title(title, fontsize=9)
    ax.legend(loc="upper left", fontsize=7, ncol=2)
    for ext in ("png", "pdf"):
        fig.savefig(Path(out_dir)/f"forecast_{tag}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
