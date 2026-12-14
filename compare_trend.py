"""The trend sensitivity analysis: the main analysis (no trend, Settings.trend = False, the default) against the
same analysis with a linear trend in the baseline of every regression model (trend=True).

    python run_all.py                                                       # the main analysis, without the trend
    python run_all.py --set trend=True --set results_dir=results_trend      # the run with the trend
    python compare_trend.py                                                 # results vs results_trend
    python compare_trend.py --base results_x --trend results_y              # two other runs

Why.  Province-wide counts mix two processes: year-to-year changes within areas where ticks are already
established (warmer and cooler years), and the slow growth of the risk area (spread of the tick, awareness,
testing).  The weather and tick drivers are meant for the first; without a trend, the long incidence memory can
carry the second.  A linear trend (log scale) gives the second process its own term, so the question is whether
the memory and weather kernels are still chosen, and still forecast better, once the trend is there.

Each run is read from its own files (ddsindy_results.xlsx, forecasts_*.csv); nothing is refitted.  The nested,
CV and validation months are the same in both runs, so every score compares like with like.  Writes
<out>/trend_comparison.xlsx (default <out>: the run without the trend):
    runs               the two runs side by side: selected model, settings, kernels kept, NB dispersion, trend,
                       CV / nested / validation RMSE, interval coverage, models chosen in the nested outer folds,
                       kernel bands
    nested_months      THE PRINCIPAL COMPARISON: every forecast of both runs on the 54 nested months, with the skill
                       of DD-SINDy + trend and of DD-SINDy (no trend) against each one (95% block-bootstrap
                       interval, Diebold-Mariano p, demonstrated = interval above 0 and p < 0.05)
    validation_months  the same on the 42 validation months, one forecast from Nov 2022 (DM p descriptive)
    cv_months          the same on the 66 CV months (optimistic for both DD-SINDy runs: chosen on these months)
    nested_folds       the model each nested outer fold chose, in both runs, with its RMSE
    forecast_years     (when both runs have them) the calendar-year totals of every forecast made with
                       run_future.py in both runs (<run>/future/forecast_*.xlsx), side by side
and the figure trend_comparison (PNG, PDF, SVG and the plotted numbers) in <out>/figures/comparison/.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from simple_lyme import Settings
from simple_lyme.compare import comparison_table, rmse
from simple_lyme.figures.common import ACC, ACC2, GREY, INK, plt, save, year_ticks

HERE = Path(__file__).resolve().parent
DLM = "DLM (fixed design)"
M0 = "M0 (season only)"


def _folder(name):
    p = Path(name)
    return p if p.is_absolute() else HERE/p


def read_run(folder):
    """Workbook sheets, long forecast table and settings of one finished run."""
    dd = pd.read_excel(folder/"ddsindy_results.xlsx", sheet_name=None)
    fc = pd.concat([pd.read_csv(f, parse_dates=["Date"]) for f in sorted(folder.glob("forecasts_*.csv"))],
                   ignore_index=True)
    S = Settings.of_run(folder)
    return dict(dd=dd, fc=fc, S=S, folder=folder)


def _series(run, months, name, dates=None):
    """Observed values and one forecast of a run on a set of months (indexed by date)."""
    t = run["fc"][(run["fc"]["months"] == months) & (run["fc"]["forecast"] == name)].set_index("Date").sort_index()
    if not len(t):
        raise KeyError(f"{run['folder']}: no forecast {name!r} on the {months} months")
    if dates is not None:
        t = t.reindex(dates)
        if t["mu"].isna().any():
            raise ValueError(f"{run['folder']}: {name!r} does not cover every {months} month")
    return t["observed"], t["mu"]


def forecasts_on(base, trend, kind):
    """{label: forecast} of both runs on one set of months, and the observed counts."""
    if kind == "nested":
        y, dd_t = _series(trend, "nested", "DD-SINDy nested")
        d = y.index
        y0, dd_b = _series(base, "nested", "DD-SINDy nested", d)
        pairs = [("DD-SINDy + trend", dd_t), ("DD-SINDy (no trend)", dd_b),
                 ("M0 + trend", _series(trend, "nested", M0, d)[1]), ("M0 (season only)", _series(base, "nested", M0, d)[1]),
                 ("DLM + trend", _series(trend, "cv", DLM, d)[1]), ("DLM", _series(base, "cv", DLM, d)[1]),
                 ("SARIMAX", _series(base, "cv", "SARIMAX", d)[1]),
                 ("seasonal naive", _series(base, "cv", "seasonal naive", d)[1])]
        same = [("SARIMAX", "SARIMAX"), ("seasonal naive", "seasonal naive")]
        src = "cv"
    elif kind == "validation":
        y, dd_t = _series(trend, "validation", "DD-SINDy selected")
        d = y.index
        y0, dd_b = _series(base, "validation", "DD-SINDy selected", d)
        pairs = [("DD-SINDy + trend", dd_t), ("DD-SINDy (no trend)", dd_b),
                 ("M0 + trend", _series(trend, "validation", M0, d)[1]),
                 ("M0 (season only)", _series(base, "validation", M0, d)[1]),
                 ("DLM + trend", _series(trend, "validation", DLM, d)[1]),
                 ("DLM", _series(base, "validation", DLM, d)[1]),
                 ("SARIMAX", _series(base, "validation", "SARIMAX", d)[1]),
                 ("seasonal naive", _series(base, "validation", "seasonal naive (recursive)", d)[1])]
        same = [("SARIMAX", "SARIMAX"), ("seasonal naive (recursive)", "seasonal naive (recursive)")]
        src = "validation"
    else:
        y, dd_t = _series(trend, "cv", "DD-SINDy selected")
        d = y.index
        y0, dd_b = _series(base, "cv", "DD-SINDy selected", d)
        pairs = [("DD-SINDy + trend", dd_t), ("DD-SINDy (no trend)", dd_b),
                 ("M0 + trend", _series(trend, "cv", M0, d)[1]), ("M0 (season only)", _series(base, "cv", M0, d)[1]),
                 ("DLM + trend", _series(trend, "cv", DLM, d)[1]), ("DLM", _series(base, "cv", DLM, d)[1]),
                 ("SARIMAX", _series(base, "cv", "SARIMAX", d)[1]),
                 ("seasonal naive", _series(base, "cv", "seasonal naive", d)[1])]
        same = [("SARIMAX", "SARIMAX"), ("seasonal naive", "seasonal naive")]
        src = "cv"
    if not np.allclose(y.to_numpy(float), y0.to_numpy(float)):
        raise ValueError(f"the two runs do not have the same observed counts on the {kind} months")
    for name, _ in same:                       # the trend does not touch these: they must agree (SARIMAX up to the
        a = _series(base, src, name, d)[1].to_numpy(float)          # tolerance of its optimiser, ~1e-5)
        b = _series(trend, src, name, d)[1].to_numpy(float)
        if not np.allclose(a, b, rtol=1e-4):
            raise ValueError(f"{name} differs between the runs on the {kind} months: the runs are not comparable")
    return y, dict(pairs)


def skill_table(y, fc, S, dm_valid=True):
    """RMSE, MAE and the skill of each DD-SINDy run against every forecast (one row per forecast)."""
    kw = dict(block=S.ci_block, n_boot=S.n_boot_ci, h=S.horizon, seed=S.seed, dm_valid=dm_valid)
    ys, mus = y.to_numpy(float), {k: np.asarray(v, float) for k, v in fc.items()}
    a = comparison_table(ys, mus, "DD-SINDy + trend", **kw)
    b = comparison_table(ys, mus, "DD-SINDy (no trend)", **kw)
    pcol = "DM p" if dm_valid else "DM p (descriptive)"
    out = a[["forecast", "rmse", "mae"]].copy()
    for t, lab in ((a, "DD-SINDy + trend"), (b, "DD-SINDy (no trend)")):
        cols = [c for c in t.columns if c.startswith("skill of")] + ["95% low", "95% high", pcol] + \
               (["advantage demonstrated"] if dm_valid else [])
        ren = {cols[0]: f"skill of {lab} (%)", "95% low": f"{lab}: 95% low", "95% high": f"{lab}: 95% high",
               pcol: f"{lab}: {pcol}", "advantage demonstrated": f"{lab}: advantage demonstrated"}
        out = out.merge(t[["forecast"] + cols].rename(columns=ren), on="forecast", how="left")
    return out


def _get(sheet, item, default=np.nan):
    s = sheet.set_index("item")["value"]
    return s[item] if item in s.index else default


def run_row(run, label, nested_rmse_dd, validation):
    dd = run["dd"]
    sm, ns = dd["summary"], dd["nested_summary"]
    ch = dd["nested_choices"]
    ks = dd.get("kernel_stability")
    w = dd.get("window_check")
    reach = "-"
    if w is not None and len(w) and w["selected"].astype(bool).any():
        s = w[w["selected"].astype(bool)].iloc[0]
        reach = f"{s['reach_months_median']:.1f} ({s['reach_months_min']:.1f}-{s['reach_months_max']:.1f})"
    bands = "-" if ks is None else "; ".join(f"{r.driver}: band includes 0 over {100*r.share_of_lags_band_includes_0:.0f}% "
                                              f"of lags, split-half r {r.split_half_correlation:+.2f}"
                                              for r in ks.itertuples())
    tr = _get(sm, "trend_per_year")
    tr0 = _get(sm, "trend_per_year_m0")
    return {"run": label,
            "baseline": _get(sm, "baseline"),
            "NB dispersion alpha (around M0 of the run)": float(_get(sm, "alpha")),
            "selected model": _get(sm, "model"), "settings": _get(sm, "settings"),
            "kernels kept": _get(sm, "kept"),
            "window reaches back (calendar months: median, range)": reach,
            "trend of the selected model (log scale, per year)": tr,
            "growth factor a year (selected model)": np.exp(tr) if np.isfinite(tr) else np.nan,
            "trend of M0 + trend (log scale, per year)": tr0,
            "growth factor a year (M0 + trend)": np.exp(tr0) if np.isfinite(tr0) else np.nan,
            "CV RMSE (66 months; optimistic)": float(_get(sm, "cv_rmse")),
            "CV RMSE of the run's M0": float(_get(sm, "cv_rmse_m0")),
            "nested RMSE (54 months; principal)": float(_get(ns, "nested_rmse")),
            "nested RMSE of the run's M0": float(_get(ns, "nested_rmse_m0")),
            "nested 95% interval coverage": f"{int(_get(ns, 'coverage_covered'))}/{int(_get(ns, 'coverage_months'))} "
                                             f"({100*float(_get(ns, 'coverage_coverage')):.1f}%)",
            "different models chosen in the 9 outer folds": int(ch["model"].nunique()),
            "outer folds whose model has incidence memory c": int(sum(str(m).split(" |")[0].split("+")[0] == "c"
                                                                      for m in ch["model"])),
            "validation RMSE, one forecast from Nov 2022 (42 months)": float(_get(sm, "validation_rmse_one_origin")),
            "validation RMSE, rolling 6-month origins": float(_get(sm, "validation_rmse_rolling")),
            "validation RMSE of the run's M0": float(_get(sm, "validation_rmse_m0")),
            "kernel bands (bootstrap) and split-half agreement": bands,
            "check: nested RMSE recomputed from the forecasts": nested_rmse_dd,
            "check: validation RMSE recomputed from the forecasts": validation}


def nested_folds(base, trend):
    cols = ["fold", "block", "model", "sigma", "omega", "t_base", "lam", "rmse_block"]
    a = base["dd"]["nested_choices"][cols].add_prefix("no trend: ").rename(columns={"no trend: fold": "fold",
                                                                                    "no trend: block": "block"})
    b = trend["dd"]["nested_choices"][cols].add_prefix("trend: ").rename(columns={"trend: fold": "fold",
                                                                                 "trend: block": "block"})
    return a.merge(b, on=["fold", "block"])


def forecast_years(base, trend):
    """Calendar-year totals of every forecast that both runs have made (run_future.py writes
    <run>/future/forecast_<first>_to_<last>.xlsx); None if there is none."""
    rows = []
    for fb in sorted((base["folder"]/"future").glob("forecast_*_to_*.xlsx")):
        ft = trend["folder"]/"future"/fb.name
        if not ft.exists() or "_monthly" in fb.name:
            continue
        for label, f in (("without trend", fb), ("with trend", ft)):
            x = pd.read_excel(f, sheet_name=["summary", "calendar_years"])
            sm = x["summary"].set_index("item")["value"]
            cols = ("forecast_months", "cases_reported_before", "year_total", "q05", "q95", "reported_since",
                    "cases_reported_since", "forecast_same_months", "same_months_q05", "same_months_q95",
                    "reported_year_total")
            for r in x["calendar_years"].to_dict("records"):
                rows.append(dict(forecast_file=fb.name, origin=sm.get("origin"), run=label, model=sm.get("model"),
                                 settings=sm.get("settings"), year=int(r["year"]),
                                 **{c: r.get(c, np.nan) for c in cols}))
    return pd.DataFrame(rows) if rows else None


def figure(yn, fn, yv, fv, out_S):
    """(a) the nested forecasts and (b) the validation forecasts of both runs and both M0s."""
    lines = [("DD-SINDy (no trend)", ACC, "-", 2.0), ("DD-SINDy + trend", ACC2, "-", 2.0),
             ("M0 (season only)", GREY, "--", 1.2), ("M0 + trend", "#7B4B94", "--", 1.4)]
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.6), constrained_layout=True)
    data = {}
    for ax, (y, fc, title) in zip(axes, ((yn, fn, "(a) nested CV: the whole selection repeated inside each outer "
                                                     "fold, 54 months (the principal comparison)"),
                                         (yv, fv, "(b) validation: one forecast from November 2022, 42 months, "
                                                  "weather as observed"))):
        d = pd.to_datetime(y.index)
        ax.plot(d, y.to_numpy(float), "o-", color=INK, ms=3.5, lw=1.0, label="observed", zorder=5)
        tab = pd.DataFrame({"Date": d, "observed": y.to_numpy(float)})
        top = float(np.nanmax(y))
        for name, colour, ls, lw in lines:
            v = np.asarray(fc[name], float)
            ax.plot(d, v, ls, color=colour, lw=lw, label=f"{name} (RMSE {rmse(y, v):.1f})")
            tab[name] = v
        cap = 1.6*top
        for name, colour, _, _ in lines:
            v = np.asarray(fc[name], float)
            for k, (x_, y_) in enumerate(zip(d[v > cap], v[v > cap])):
                ax.plot([x_], [0.97*cap], marker="^", color=colour, ms=7, clip_on=False)
                ax.annotate(f"{y_:,.0f}", (x_, 0.97*cap), xytext=(-8, -2), textcoords="offset points", ha="right",
                            va="top", fontsize=8, color=colour)
        ax.set_ylim(-0.02*cap, cap)
        ax.set_title(title, loc="left", fontsize=10)
        ax.set_ylabel("monthly cases")
        ax.legend(loc="upper left", fontsize=8, ncol=2)
        year_ticks(ax, d.min().year, d.max().year + 1, 1)
        ax.set_xlim(d.min() - pd.Timedelta(days=20), d.max() + pd.Timedelta(days=20))
        data[title[:3]] = tab
    fig.suptitle("Without and with a linear trend in the baseline of every regression model", fontsize=11,
                 fontweight="bold")
    return save(fig, "trend_comparison", "comparison", out_S, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results",
                    help="the run without the trend (Settings.trend = False; default: the main analysis)")
    ap.add_argument("--trend", default="results_trend", help="the run with the trend (Settings.trend = True)")
    ap.add_argument("--out", default=None, help="where to write (default: the run without the trend)")
    a = ap.parse_args()
    base, trend = read_run(_folder(a.base)), read_run(_folder(a.trend))
    if base["S"].trend or not trend["S"].trend:
        raise ValueError("--base must be a run without the trend and --trend a run with it (settings.json)")
    keys = ("cases_file", "climate_file", "validation_fraction", "horizon", "first_origin", "sigma_months",
            "sigma_warmth_years", "omega", "t_base", "lam", "groups", "harmonics", "weather_anomaly")
    diff = [k for k in keys if getattr(base["S"], k) != getattr(trend["S"], k) and k not in ("cases_file", "climate_file")]
    if diff:
        raise ValueError(f"the runs differ in more than the trend: {', '.join(diff)}")
    S = trend["S"]
    out = _folder(a.out) if a.out else base["folder"]
    out.mkdir(parents=True, exist_ok=True)

    yn, fn = forecasts_on(base, trend, "nested")
    yv, fv = forecasts_on(base, trend, "validation")
    yc, fcv = forecasts_on(base, trend, "cv")
    tables = {"runs": pd.DataFrame([run_row(base, "without trend", rmse(yn, fn["DD-SINDy (no trend)"]),
                                            rmse(yv, fv["DD-SINDy (no trend)"])),
                                    run_row(trend, "with linear trend", rmse(yn, fn["DD-SINDy + trend"]),
                                            rmse(yv, fv["DD-SINDy + trend"]))]).set_index("run").T.reset_index()
              .rename(columns={"index": "quantity"}),
              "nested_months": skill_table(yn, fn, S),
              "validation_months": skill_table(yv, fv, S, dm_valid=False),
              "cv_months": skill_table(yc, fcv, S),
              "nested_folds": nested_folds(base, trend)}
    fy = forecast_years(base, trend)
    if fy is not None:
        tables["forecast_years"] = fy
    path = out/"trend_comparison.xlsx"
    with pd.ExcelWriter(path) as xw:
        for k, t in tables.items():
            t.to_excel(xw, sheet_name=k, index=False)
    fig = figure(yn, fn, yv, fv, Settings(results_dir=str(out), trend=False))
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    print(tables["runs"].to_string(index=False))
    for k in ("nested_months", "validation_months", "cv_months"):
        print(f"\n== {k}")
        print(tables[k].round(3).to_string(index=False))
    print(f"\nwritten {path} and {fig}")


if __name__ == "__main__":
    main()
