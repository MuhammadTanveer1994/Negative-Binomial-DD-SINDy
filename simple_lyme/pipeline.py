"""The analysis, step by step.  The notebooks call these steps one by one; run_all.py calls them
all.  Every step returns plain tables (pandas DataFrames) and numbers.

DD-SINDy   ladder -> selection -> final fit and validation -> nested CV -> degree-day vs
           calendar lags -> negative control -> kernel bands -> quadrature, observed-targets and
           grid-edge checks -> tick parameters -> biological kernel
DLM        (the "DLNM" benchmark) cross-validation -> final fit and validation -> lag response
Comparators M0, seasonal naive, SARIMAX
Comparison  the nested months (the principal comparison), the CV months and the validation months
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import bio_kernel as bio
from . import checks, dlnm, nested
from .compare import comparison_table, error_shares, mae, rmse

DLM = "DLM (fixed design)"          # the benchmark's name in every forecast table
from .model import Spec, cv, design, equation_text, fit, forecast, in_sample, kernels, stability
from .search import grid_edge, run_ladder, select, spec_of
from .tick_calibration import tick_procedure


def _note(msg, t0=None):
    print(msg + (f"  [{time.time() - t0:.0f} s]" if t0 else ""), flush=True)


# ---- DD-SINDy ---------------------------------------------------------------------------------------
def ddsindy_ladder(data):
    """Search every candidate, then select (lowest CV RMSE that passes the stability gate)."""
    t0 = time.time()
    ladder = run_ladder(data)
    selected, gate = select(data, ladder)
    _note(f"ladder: {len(ladder)} candidates searched; selected {selected['model']} "
          f"(CV RMSE {selected['cv_rmse']:.1f})", t0)
    return ladder, selected, gate


def validation_forecasts(data, spec, f=None):
    """One forecast from the end of training, and rolling 6-month origins with observed counts
    refreshed (parameters fixed at the final fit).  Both are plug-in recursions (model.forecast):
    conditional on the realised weather, with the model's own mean forecasts as the incidence
    memory after the origin."""
    des = design(data, spec)
    f = f or fit(data, spec, data.fit_rows, des=des)
    val = data.validation_rows
    one, terms = forecast(data, f, val, int(val[0] - 1), des, return_terms=True)
    roll = np.concatenate([forecast(data, f, val[s:s + data.S.horizon], int(val[s] - 1), des)
                           for s in range(0, len(val), data.S.horizon)])
    out = pd.DataFrame(dict(Date=data.months["Date"].iloc[val].to_numpy(), observed=data.y[val],
                            provenance=data.months["provenance"].iloc[val].to_numpy(),
                            one_origin=one, rolling=roll))
    terms.insert(0, "Date", out["Date"].to_numpy())
    return out, terms.reset_index(drop=True)


def ddsindy_final(data, selected):
    """The selected model fitted to all training months, its kernels, equation, CV and validation."""
    spec = spec_of(selected)
    des = design(data, spec)
    f = fit(data, spec, data.fit_rows, des=des)
    f0 = fit(data, Spec(), data.fit_rows)
    rows = data.fit_rows
    fitted = pd.DataFrame(dict(Date=data.months["Date"].iloc[rows].to_numpy(), observed=data.y[rows],
                               provenance=data.months["provenance"].iloc[rows].to_numpy(),
                               selected=in_sample(data, f, rows, des), m0=in_sample(data, f0, rows)))
    val, terms = validation_forecasts(data, spec, f)
    val["m0"] = validation_forecasts(data, Spec(), f0)[0]["one_origin"].to_numpy()
    cvp = cv(data, spec)
    cv0 = cv(data, Spec())
    cvp["m0"] = cv0["mu"].to_numpy()
    cvp.insert(0, "Date", data.months["Date"].iloc[cvp["row"]].to_numpy())
    ok, ratio = stability(data, spec, data.fit_rows)
    S = data.S
    summary = dict(model=selected["model"], settings=spec.settings_text(), grid_edge=grid_edge(data.S, spec),
                   baseline=((f"offset + intercept + {S.harmonics} seasonal pairs" if S.harmonics
                              else "offset + intercept (no seasonal terms)") if spec.terms else
                             f"offset + intercept + {S.reference_harmonics} seasonal pairs (M0)")
                   + (" + linear trend" if S.trend else ""),
                   weather_drivers="anomalies" if S.weather_anomaly else "raw (with their seasonal cycle)",
                   kept=", ".join(f["kept"]) or "none",
                   coefficients_kept=int(np.sum(f["xi"] != 0)), coefficients=len(f["xi"]),
                   fit_rmse=rmse(fitted["observed"], fitted["selected"]), fit_rmse_m0=rmse(fitted["observed"], fitted["m0"]),
                   cv_rmse=rmse(cvp["y"], cvp["mu"]), cv_rmse_m0=rmse(cvp["y"], cvp["m0"]),
                   validation_rmse_one_origin=rmse(val["observed"], val["one_origin"]),
                   validation_rmse_rolling=rmse(val["observed"], val["rolling"]),
                   validation_rmse_m0=rmse(val["observed"], val["m0"]),
                   validation_mae_one_origin=mae(val["observed"], val["one_origin"]),
                   gate_peak_ratio=ratio, alpha=data.alpha)
    if S.trend:                       # the trend is the last baseline coefficient (data.seasonal_design)
        summary.update(trend_per_year=float(f["gamma"][-1]), trend_growth_per_year=float(np.exp(f["gamma"][-1])),
                       trend_per_year_m0=float(f0["gamma"][-1]),
                       trend_growth_per_year_m0=float(np.exp(f0["gamma"][-1])))
    return dict(spec=spec, fit=f, design=des, fitted=fitted, cv=cvp, validation=val, terms=terms,
                kernels=kernels(data, f, des), equation=equation_text(data, f), summary=summary)


def ddsindy_nested(data):
    t0 = time.time()
    pred, picks = nested.nested_cv(data)
    cov = nested.coverage(pred, seed=data.S.seed)
    s = dict(months=len(pred), nested_rmse=rmse(pred["observed"], pred["ddsindy"]),
             nested_rmse_m0=rmse(pred["observed"], pred["m0"]), **{f"coverage_{k}": v for k, v in cov.items()})
    _note(f"nested CV: {len(picks)} outer folds, {len(pred)} months; DD-SINDy {s['nested_rmse']:.1f}, "
          f"M0 {s['nested_rmse_m0']:.1f}; {picks['model'].nunique()} different models chosen", t0)
    return pred, picks, s


def selection_penalty(final, nested_pred):
    """Skill against M0 on the nested months: the selected model's flat CV forecasts (chosen after
    seeing every fold) minus the nested forecasts.  The difference is the price of choosing."""
    cvp = final["cv"].set_index("Date")
    n = nested_pred.set_index("Date")
    shared = n.index.intersection(cvp.index)
    y = n.loc[shared, "observed"]
    flat = 100*(1 - rmse(y, cvp.loc[shared, "mu"])/rmse(y, cvp.loc[shared, "m0"]))
    nest = 100*(1 - rmse(y, n.loc[shared, "ddsindy"])/rmse(y, n.loc[shared, "m0"]))
    return dict(months=len(shared), flat_skill_vs_m0=flat, nested_skill_vs_m0=nest, penalty_pp=flat - nest)


def ddsindy_checks(data, ladder, selected):
    """Degree-day vs calendar lags, the negative control, the kernel bands, the quadrature, the
    fit to observed months only, and the settings on the edge of the grid."""
    t0 = time.time()
    out = dict(axis=checks.axis_comparison(data, ladder, selected["terms"]))
    out["null"] = checks.null_test(data, selected) if data.S.n_null > 0 else None
    out["bands"] = checks.kernel_bands(data, selected) if data.S.n_boot > 0 else None
    out["quadrature"] = checks.quadrature_check(data, selected)
    out["observed_targets"] = checks.observed_targets(data, selected)
    out["edge"] = checks.edge_check(data, selected)
    out["window"] = checks.window_check(data, ladder, selected) if data.S.window_check else None
    _note("checks done: physiological time, negative control, kernel bands, quadrature, observed targets, "
          "grid edge" + (", memory window" if out["window"] is not None else ""), t0)
    return out


def ddsindy_ticks(data, ladder, selected):
    """Tick parameters: screen, choice (Settings.tick_select), particle swarm through DD-SINDy,
    validation and nested checks (tick_calibration.tick_procedure)."""
    t0 = time.time()
    res = tick_procedure(data, ladder, selected)
    if "cv_rmse_estimate" not in res:
        _note(f"tick parameters ({res['select']}): none chosen through {res['model']}", t0)
        return res
    msg = (f"tick parameters ({res['select']}: {res['parameters']}) calibrated through {res['model']}: CV RMSE "
           f"{res['cv_rmse_published']:.2f} -> {res['cv_rmse_estimate']:.2f}, validation "
           f"{res['validation_rmse_published']:.1f} -> {res['validation_rmse_calibrated']:.1f}")
    if "nested" in res:
        msg += (f", nested {res['nested']['nested_rmse_published']:.1f} -> "
                f"{res['nested']['nested_rmse_calibrated']:.1f}")
    _note(msg, t0)
    return res


def ddsindy_bio(data):
    """The biological kernel and its no-ticks control: CV and validation."""
    t0 = time.time()
    out = {}
    for arm, ticks in (("ticks", True), ("no ticks", False)):
        cvp = bio.bio_cv(data, ticks)
        m = bio.fit_bio(data, data.fit_rows, data.alpha, ticks)
        val = bio.bio_validation(data, m)
        out[arm] = dict(cv=cvp, model=m, validation=val, parameters=bio.parameter_table(m),
                        cv_rmse=rmse(cvp["y"], cvp["mu"]),
                        validation_rmse_one_origin=rmse(val["observed"], val["one_origin"]),
                        validation_rmse_rolling=rmse(val["observed"], val["rolling"]))
    _note(f"biological kernel: CV {out['ticks']['cv_rmse']:.1f} (no ticks {out['no ticks']['cv_rmse']:.1f})", t0)
    return out


# ---- the DLM benchmark and the simple comparators -----------------------------------------------------------------
def dlnm_all(data):
    cvp = dlnm.dlnm_cv(data)
    cvp.insert(0, "Date", data.months["Date"].iloc[cvp["row"]].to_numpy())
    f = dlnm.fit_dlnm(data, data.fit_rows)
    val = data.validation_rows
    validation = pd.DataFrame(dict(Date=data.months["Date"].iloc[val].to_numpy(), observed=data.y[val],
                                   dlnm=dlnm.predict_dlnm(data, f, val)))
    rows = data.fit_rows
    fitted = pd.DataFrame(dict(Date=data.months["Date"].iloc[rows].to_numpy(), observed=data.y[rows],
                               dlnm=dlnm.predict_dlnm(data, f, rows)))
    lr = dlnm.lag_response(data, f)
    summary = dict(exposure=data.S.dlnm_exposure, fit_rmse=rmse(fitted["observed"], fitted["dlnm"]),
                   cv_rmse=rmse(cvp["y"], cvp["mu"]),
                   validation_rmse=rmse(validation["observed"], validation["dlnm"]))
    return dict(cv=cvp, fit=f, fitted=fitted, validation=validation, lag_response=lr, summary=summary)


def comparators(data):
    """M0, the seasonal naive forecast and SARIMAX on the CV folds and the validation months."""
    expo = dlnm.monthly_exposure(data)
    cv_rows = []
    for k, fo in enumerate(data.folds):
        sx = dlnm.sarimax_forecast(data, fo.test, fo.origin, expo)
        cv_rows.append(pd.DataFrame(dict(Date=data.months["Date"].iloc[fo.test].to_numpy(), row=fo.test, fold=k,
                                         y=data.y[fo.test],
                                         naive=dlnm.seasonal_naive(data, fo.test, fo.origin),
                                         sarimax=np.nan if sx is None else sx)))
    val = data.validation_rows
    origin = int(val[0] - 1)
    sx = dlnm.sarimax_forecast(data, val, origin, expo)
    validation = pd.DataFrame(dict(Date=data.months["Date"].iloc[val].to_numpy(), observed=data.y[val],
                                   naive_recursive=dlnm.seasonal_naive(data, val, origin),
                                   naive_updated=np.array([dlnm.seasonal_naive(data, [r], r - 1)[0] for r in val]),
                                   sarimax=np.nan if sx is None else sx))
    return dict(cv=pd.concat(cv_rows, ignore_index=True), validation=validation)


# ---- forecasts handed from notebook to notebook -------------------------------------------------------
# Every forecast in one long table: months ("cv", "nested", "validation"), Date, observed,
# forecast (its name) and mu.  Notebook 01 writes the DD-SINDy part, notebook 02 the DLM and the
# comparators, notebook 03 reads both.
def _long(months, dates, observed, columns):
    return pd.concat([pd.DataFrame(dict(months=months, Date=pd.to_datetime(np.asarray(dates)),
                                        observed=np.asarray(observed, float), forecast=name,
                                        mu=np.asarray(v, float)))
                      for name, v in columns.items()], ignore_index=True)


def ddsindy_forecasts(final, nested_pred=None, bio_res=None):
    c, v = final["cv"], final["validation"]
    parts = [_long("cv", c["Date"], c["y"], {"DD-SINDy selected": c["mu"], "M0 (season only)": c["m0"]}),
             _long("validation", v["Date"], v["observed"],
                   {"DD-SINDy selected": v["one_origin"], "DD-SINDy selected, rolling origins": v["rolling"],
                    "M0 (season only)": v["m0"]})]
    if nested_pred is not None:
        parts.append(_long("nested", nested_pred["Date"], nested_pred["observed"],
                           {"DD-SINDy nested": nested_pred["ddsindy"], "M0 (season only)": nested_pred["m0"]}))
    if bio_res is not None:
        b, b0, bv = bio_res["ticks"]["cv"], bio_res["no ticks"]["cv"], bio_res["ticks"]["validation"]
        parts += [_long("cv", c["Date"], b["y"], {"biological kernel": b["mu"],
                                                   "biological kernel, no ticks": b0["mu"]}),
                  _long("validation", bv["Date"], bv["observed"],
                        {"biological kernel": bv["one_origin"],
                         "biological kernel, rolling origins": bv["rolling"]})]
    return pd.concat(parts, ignore_index=True)


def dlnm_forecasts(dl, comp):
    c, v, cc, cv_ = dl["cv"], dl["validation"], comp["cv"], comp["validation"]
    return pd.concat([
        _long("cv", c["Date"], c["y"], {DLM: c["mu"]}),
        _long("cv", cc["Date"], cc["y"], {"SARIMAX": cc["sarimax"], "seasonal naive": cc["naive"]}),
        _long("validation", v["Date"], v["observed"], {DLM: v["dlnm"]}),
        _long("validation", cv_["Date"], cv_["observed"],
              {"SARIMAX": cv_["sarimax"], "seasonal naive (recursive)": cv_["naive_recursive"],
               "seasonal naive (updated)": cv_["naive_updated"]})], ignore_index=True)


def save_forecasts(S, table, part):
    p = Path(S.results_dir)
    p.mkdir(parents=True, exist_ok=True)
    table.to_csv(p/f"forecasts_{part}.csv", index=False)


def load_forecasts(S):
    p = Path(S.results_dir)
    files = sorted(p.glob("forecasts_*.csv"))
    if not files:
        raise FileNotFoundError(f"no forecasts_*.csv in {p}: run notebooks 01 and 02 (or run_all.py) first")
    return pd.concat([pd.read_csv(f, parse_dates=["Date"]) for f in files], ignore_index=True)


# ---- the comparison -------------------------------------------------------------------------------------
def _aligned(fc, months, names, dates=None):
    """Observed values and the named forecasts on the same months (dates)."""
    t = fc[fc["months"] == months]
    piv = t.pivot_table(index="Date", columns="forecast", values="mu", aggfunc="first")
    obs = t.groupby("Date")["observed"].first()
    if dates is not None:
        piv, obs = piv.reindex(dates), obs.reindex(dates)
    cols = {n: piv[n].to_numpy(float) for n in names if n in piv and np.all(np.isfinite(piv[n].to_numpy(float)))}
    return obs.to_numpy(float), cols, obs.index


def comparison(S, fc):
    """Tables of RMSE, MAE and the skill of DD-SINDy against every forecast, one set of months each.

    nested_months          THE PRINCIPAL COMPARISON: the whole DD-SINDy procedure re-chosen in every
                           outer fold; the DLM, SARIMAX and the naive forecast make no choice from the
                           data, so their CV forecasts on the same months are already honest
    cv_months              the selected model on the months it was chosen on (optimistic for DD-SINDy)
    validation_one_origin  one forecast from the end of training, Dec 2022 - May 2026 (retrospective;
                           leads 1-42 from one origin, so its DM p-values are descriptive only)
    validation_updated     forecasts that read the observed counts as they arrive (6-month origins)
    validation_no_provisional  as validation_one_origin, without the provisional months
    validation_error_shares    the five months carrying most of each one-origin forecast's squared error"""
    kw = dict(block=S.ci_block, n_boot=S.n_boot_ci, h=S.horizon, seed=S.seed)
    out = {}
    others = [DLM, "M0 (season only)", "SARIMAX", "seasonal naive"]
    if (fc["months"] == "nested").any():
        y, a, d = _aligned(fc, "nested", ["DD-SINDy nested", "M0 (season only)"])
        _, b, _ = _aligned(fc, "cv", [DLM, "SARIMAX", "seasonal naive"], dates=d)
        out["nested_months"] = comparison_table(y, {**a, **b}, "DD-SINDy nested", **kw)
    y, a, _ = _aligned(fc, "cv", ["DD-SINDy selected"] + others + ["biological kernel", "biological kernel, no ticks"])
    out["cv_months"] = comparison_table(y, a, "DD-SINDy selected", **kw)
    one = ["DD-SINDy selected", DLM, "M0 (season only)", "SARIMAX", "seasonal naive (recursive)", "biological kernel"]
    y, a, d = _aligned(fc, "validation", one)
    out["validation_one_origin"] = comparison_table(y, a, "DD-SINDy selected", dm_valid=False, **kw)
    upd = ["DD-SINDy selected, rolling origins", "seasonal naive (updated)", "biological kernel, rolling origins"]
    y2, b, d2 = _aligned(fc, "validation", upd)
    out["validation_updated"] = comparison_table(y2, b, "DD-SINDy selected, rolling origins", **kw)
    last = d.max().year
    if (d.year == last).sum() < 12:                 # an incomplete last year: its counts are provisional
        keep = np.asarray(d.year < last)
        out["validation_no_provisional"] = comparison_table(y[keep], {k: v[keep] for k, v in a.items()},
                                                            "DD-SINDy selected", dm_valid=False, **kw)
    shares = [error_shares(d, y, mu).assign(forecast=name) for name, mu in a.items()]
    shares += [error_shares(d2, y2, mu).assign(forecast=name) for name, mu in b.items() if name.startswith("DD-SINDy")]
    out["validation_error_shares"] = pd.concat(shares, ignore_index=True)[
        ["forecast", "Date", "observed", "mu", "squared_error", "share", "cumulative_share"]]
    return out


# ---- workbooks ---------------------------------------------------------------------------------------------
def save_tables(path, tables):
    """Write {sheet name: DataFrame or dict} to one Excel workbook."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(path) as xw:
        for name, t in tables.items():
            if t is None:
                continue
            if isinstance(t, dict):
                t = pd.DataFrame([(k, v if (v is None or np.isscalar(v)) else str(v)) for k, v in t.items()],
                                 columns=["item", "value"])
            t.to_excel(xw, sheet_name=name[:31], index=False)
    return path


def save_ddsindy(S, ladder, gate, final, nested_res=None, checks_res=None, ticks=None, bio_res=None):
    """Write ddsindy_results.xlsx and equation.txt."""
    out = Path(S.results_dir)
    pred, picks, nsum = nested_res if nested_res is not None else (None, None, None)
    chk = checks_res or {}
    bands, band_summary = chk.get("bands") or (None, None)
    null = chk.get("null")
    bio_tab = {}
    if bio_res is not None:
        bio_tab = {"bio_cv": bio_res["ticks"]["cv"], "bio_validation": bio_res["ticks"]["validation"],
                   "bio_parameters": bio_res["ticks"]["parameters"],
                   "bio_no_ticks_parameters": bio_res["no ticks"]["parameters"],
                   "bio_summary": {f"{arm}: {k}": v for arm in bio_res for k, v in bio_res[arm].items()
                                   if "rmse" in k},
                   "bio_fits": pd.DataFrame([dict(arm=arm, **{k: bio_res[arm]["model"]["p"][k] for k in ("m", "k", "omega", "log_r")},
                                                  b0=bio_res[arm]["model"]["b0"], kappa=bio_res[arm]["model"]["kappa"])
                                             for arm in bio_res])}
    save_tables(out/"ddsindy_results.xlsx", {
        "summary": final["summary"], "ladder": ladder, "gate": gate, "kernels": final["kernels"],
        "fitted": final["fitted"], "cv_forecasts": final["cv"], "validation": final["validation"],
        "validation_terms": final["terms"], "nested_forecasts": pred, "nested_choices": picks,
        "nested_summary": nsum,
        "selection_penalty": selection_penalty(final, pred) if pred is not None else None,
        "axis_comparison": chk.get("axis"),
        "null_test": None if null is None else {k: v for k, v in null.items() if k != "null"},
        "null_replicates": None if null is None else pd.DataFrame(dict(cv_rmse=null["null"])),
        "kernel_bands": bands, "kernel_stability": band_summary,
        "quadrature_check": None if chk.get("quadrature") is None else chk["quadrature"]["table"],
        "quadrature_summary": None if chk.get("quadrature") is None else
        {k: v for k, v in chk["quadrature"].items() if k != "table"},
        "observed_targets": chk.get("observed_targets"), "grid_edge_check": chk.get("edge"),
        "window_check": None if chk.get("window") is None else chk["window"][0],
        "window_kernels": None if chk.get("window") is None else chk["window"][1],
        "window_forecasts": None if chk.get("window") is None else chk["window"][2],
        "tick_screen": None if ticks is None else ticks["screen"].drop(columns=["perturbation"], errors="ignore"),
        "tick_parameters": None if ticks is None else ticks["table"],
        "tick_summary": None if ticks is None else
        {**{k: v for k, v in ticks.items() if k in ("model", "select", "parameters", "cv_rmse_published",
                                                     "cv_rmse_estimate", "improvement_pct", "evaluations",
                                                     "validation_rmse_published", "validation_rmse_calibrated",
                                                     "validation_change_pct")},
         **{f"nested_{k}": v for k, v in (ticks.get("nested") or {}).items()}},
        "tick_history": None if ticks is None or not len(ticks["history"]) else
        pd.DataFrame(dict(iteration=np.arange(len(ticks["history"])), best_cv_rmse=ticks["history"])),
        "tick_nested_folds": None if ticks is None else ticks.get("nested_folds"),
        "tick_nested_forecasts": None if ticks is None else ticks.get("nested_forecasts"),
        **bio_tab})
    (out/"equation.txt").write_text(final["equation"] + "\n")


def save_dlnm(S, dl, comp):
    P = Path(S.results_dir)
    save_tables(P/"dlnm_results.xlsx", {"summary": dl["summary"], "cv_forecasts": dl["cv"], "fitted": dl["fitted"],
                                         "validation": dl["validation"], "lag_response": dl["lag_response"],
                                         "comparators_cv": comp["cv"], "comparators_validation": comp["validation"]})


def save_settings(S):
    p = Path(S.results_dir)
    p.mkdir(parents=True, exist_ok=True)
    (p/"settings.json").write_text(json.dumps(S.as_dict(), indent=1, default=str))


# ---- a text summary -------------------------------------------------------------------------------------
def summary_text(data, final, nested_res=None, chk=None, ticks=None, bio_res=None, dl=None, tables=None):
    """The main numbers of a run, as plain text."""
    s = final["summary"]
    L = [data.describe(), "",
         f"Selected DD-SINDy model: {s['model']} ({s['settings']})",
         f"   baseline: {s['baseline']}; weather drivers: {s['weather_drivers']}",
         f"   settings at the edge of the grid: {s['grid_edge']}",
         f"   kernels kept: {s['kept']} ({s['coefficients_kept']} of {s['coefficients']} kernel coefficients)",
         f"   RMSE: fit {s['fit_rmse']:.1f} (M0 {s['fit_rmse_m0']:.1f}) | CV {s['cv_rmse']:.1f} (M0 {s['cv_rmse_m0']:.1f}) | "
         f"validation, one forecast {s['validation_rmse_one_origin']:.1f}, rolling {s['validation_rmse_rolling']:.1f} "
         f"(M0 {s['validation_rmse_m0']:.1f})"]
    if "trend_per_year" in s:
        L.append(f"   linear trend (log scale, per year): selected model {s['trend_per_year']:+.4f} "
                 f"(x{s['trend_growth_per_year']:.3f} a year); M0 (season + trend) {s['trend_per_year_m0']:+.4f} "
                 f"(x{s['trend_growth_per_year_m0']:.3f} a year)")
    L += ["", final["equation"], ""]
    if nested_res:
        pred, picks, ns = nested_res
        pen = selection_penalty(final, pred)
        L += [f"Nested CV ({ns['months']} months, the principal comparison): DD-SINDy {ns['nested_rmse']:.1f}, "
              f"M0 {ns['nested_rmse_m0']:.1f}; "
              f"skill vs M0 flat {pen['flat_skill_vs_m0']:+.1f}% -> nested {pen['nested_skill_vs_m0']:+.1f}% "
              f"(selection penalty {pen['penalty_pp']:.1f} points)",
              f"   95% intervals cover {ns['coverage_covered']}/{ns['coverage_months']} "
              f"({100*ns['coverage_coverage']:.1f}%; resampling folds {100*ns['coverage_ci_low']:.1f}-"
              f"{100*ns['coverage_ci_high']:.1f}%)",
              "   models chosen in the outer folds: " + ", ".join(picks["model"]), ""]
    if chk:
        x = chk.get("axis")
        if x:
            L.append(f"Degree-day vs calendar lags ({x['mechanisms']}): RMSE {x['rmse_degree_day']:.1f} vs "
                     f"{x['rmse_calendar']:.1f}; skill of degree-day lags {x['skill_degree_day_vs_calendar']:+.1f}% "
                     f"[{x['ci_low']:+.1f}, {x['ci_high']:+.1f}], DM p = {x['dm_p']:.3f}")
        nu = chk.get("null")
        if nu:
            L.append(f"Negative control (year-shuffled weather and ticks, {len(nu['null'])} shuffles): CV RMSE "
                     f"{nu['observed_cv_rmse']:.1f} vs shuffled median {nu['null_median']:.1f}; p = {nu['p_value']:.3f}")
            L.append("   (conditional: the incidence memory, the degree-day clock, the settings and the axis stay "
                     "as observed and selected)")
        elif nu is None:
            L.append("Negative control: not applicable (the selected model reads no weather or tick driver)")
        if chk.get("bands"):
            L += ["Kernel stability (bootstrap refits and split halves):",
                  chk["bands"][1].to_string(index=False, float_format=lambda v: f"{v:.2f}")]
            if final["spec"].lam <= 1e-3:
                L.append(f"   (lambda = {final['spec'].lam:g}: the sparsity step can remove (almost) nothing, so the "
                         "share of refits keeping a driver is 1 by construction; the bands, the share of the lag "
                         "range where they include 0, and the split-half correlation are the informative part)")
        q = chk.get("quadrature")
        if q:
            ch = q["table"].groupby("driver")["max_change_pct_of_range"].first()
            L.append(f"Quadrature: the daily sums over-integrate a window by at most {q['max_overintegration_pct']:.2f}%; "
                     f"exact integration over each day: CV RMSE {q['cv_rmse_daily']:.2f} -> {q['cv_rmse_exact']:.2f}, "
                     f"validation {q['validation_rmse_daily']:.2f} -> {q['validation_rmse_exact']:.2f}; kernels move by "
                     + ", ".join(f"{d} {v:.1f}%" for d, v in ch.items()) + " of their range")
        ot = chk.get("observed_targets")
        if ot is not None:
            a_, o_ = ot.iloc[0], ot.iloc[1]
            L.append(f"Observed targets only (2009-2015 kept as memory, never fitted; same settings, not re-selected): "
                     f"{o_['fitted_months']} fitted months instead of {a_['fitted_months']}; CV ({o_['cv_months']} months) "
                     f"{o_['cv_rmse']:.1f} vs {a_['cv_rmse']:.1f}; validation one forecast "
                     f"{o_['validation_rmse_one_origin']:.1f} vs {a_['validation_rmse_one_origin']:.1f}, rolling "
                     f"{o_['validation_rmse_rolling']:.1f} vs {a_['validation_rmse_rolling']:.1f}")
        ed = chk.get("edge")
        if ed is not None:
            parts = []
            for grp, g in ed.groupby("group", sort=False):
                g = g.dropna(subset=["cv_rmse"])
                if not len(g):
                    continue
                best, sel = g.iloc[0], g[g["selected"]].iloc[0]
                at = ", ".join(f"{c} {best[c]:g}" for c in ("sigma", "omega", "t_base", "lam")
                               if abs(best[c] - sel[c]) > 1e-9)
                parts.append(f"{grp}: " + (f"best {best['cv_rmse']:.2f} at {at} vs {sel['cv_rmse']:.2f} selected"
                                           if at and best["cv_rmse"] < sel["cv_rmse"] else
                                           f"nothing beyond the grid scores better ({sel['cv_rmse']:.2f} selected)")
                             + f", {int(sel['fitted_months'])} fitted months")
            L.append("Grid edge (descriptive; edge settings moved up to two grid steps beyond the grid): "
                     + "; ".join(parts) + ".  A wider grid would need the whole selection and the nested CV again.")
        if chk.get("window") is not None:
            w = chk["window"][0]
            L.append("Memory window (the selected mechanisms with the window fixed, other settings re-searched; same "
                     "fitted and CV months; nested = window fixed, other settings re-chosen in every outer fold):")
            for _, r_ in w.iterrows():
                L.append(f"   {r_['axis']:10s} {r_['sigma']:>5g} {'mo' if r_['axis'] == 'calendar' else 'yr'}"
                         f" (reaches {r_['reach_months_median']:4.1f} months back)  CV {r_['cv_rmse']:6.1f}  nested "
                         f"{r_['nested_rmse']:6.1f}  validation {r_['validation_rmse_one_origin']:6.1f}  kept {r_['kept']}"
                         + ("  <- selected" if r_["selected"] else ("  <- axis reference" if r_["reference"] else ""))
                         + ("" if r_["gate_passes"] else "  (fails the gate)"))
        L.append("")
    if ticks:
        sc = ticks["screen"]
        idt = sc[sc["in_wu2013"] & (sc["half_width_range"] < data.S.tick_ident_threshold)]["parameter"].tolist()
        L.append(f"Tick parameters ({ticks['select']}), through {ticks['model']}: of the "
                 f"{int(sc['in_wu2013'].sum())} Wu et al. (2013) parameters, identifiable alone within their search "
                 f"range: {', '.join(idt) or 'none'}; calibrated: {ticks['parameters']}")
        if "cv_rmse_estimate" in ticks:
            L.append(f"  CV RMSE {ticks['cv_rmse_published']:.2f} (published) -> {ticks['cv_rmse_estimate']:.2f} "
                     f"({ticks['improvement_pct']:+.2f}%, {ticks['evaluations']} evaluations; tuned on these months); "
                     f"validation one origin {ticks['validation_rmse_published']:.1f} -> "
                     f"{ticks['validation_rmse_calibrated']:.1f} ({ticks['validation_change_pct']:+.1f}%)")
            if "nested" in ticks:
                n_ = ticks["nested"]
                L.append(f"  nested check (screen, choice and swarm repeated inside {n_['folds']} outer folds): "
                         f"{n_['nested_rmse_published']:.1f} (published) -> {n_['nested_rmse_calibrated']:.1f}, skill "
                         f"{n_['nested_skill_pct']:+.1f}% [{n_['skill_ci_low']:+.1f}, {n_['skill_ci_high']:+.1f}], "
                         f"DM p {n_['dm_p']:.2f}; better in {n_['folds_better']} of {n_['folds']} folds")
            L.append(ticks["table"].drop(columns=["meaning", "source"], errors="ignore")
                     .to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        L.append("")
    if bio_res:
        b, b0 = bio_res["ticks"], bio_res["no ticks"]
        L += [f"Biological kernel: CV {b['cv_rmse']:.1f} (no-ticks control {b0['cv_rmse']:.1f}); validation "
              f"one forecast {b['validation_rmse_one_origin']:.1f}, rolling {b['validation_rmse_rolling']:.1f}",
              b["parameters"].to_string(index=False, float_format=lambda v: f"{v:.4g}"), ""]
    if dl:
        L += [f"DLM benchmark (linear in {dl['summary']['exposure']}, spline over lags 0-"
              f"{data.S.dlnm_max_lag}): fit {dl['summary']['fit_rmse']:.1f}, CV {dl['summary']['cv_rmse']:.1f}, "
              f"validation {dl['summary']['validation_rmse']:.1f}", ""]
    for name, t in (tables or {}).items():
        if name == "validation_error_shares":
            e = t[t["forecast"] == "DD-SINDy selected"]
            L += ["== validation_error_shares (DD-SINDy selected, one forecast): "
                  + ", ".join(f"{pd.Timestamp(r_['Date']):%b %Y} {100*r_['share']:.1f}%" for _, r_ in e.iterrows())
                  + f" of the squared error (together {100*e['share'].sum():.1f}%)", ""]
            continue
        L += [f"== {name}", t.to_string(index=False, float_format=lambda v: f"{v:.2f}"), ""]
    if tables:
        L += ["Notes: the nested months are the principal comparison.  Validation forecasts are plug-in recursions "
              "conditional on the realised weather (their NB intervals leave out the uncertainty of the counts fed "
              "back as memory).  One-origin DM p-values are descriptive.  The seasonal naive forecast reads past "
              "counts; the DLM reads 0-12 months of past exposure but no past counts."]
    return "\n".join(L)
