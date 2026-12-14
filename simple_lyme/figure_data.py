"""The data behind every figure, as plain CSV files in results/figure_data/.

make(S) reads the results that notebooks 01-02 (or run_all.py) saved, runs the extra checks of
extras.py, and writes one tidy table per topic.  The Python figures (figures/) and the MATLAB
scripts (matlab/) draw only from these files: nothing is refitted when a figure is drawn.

Every table with months has the columns Date (yyyy-mm-dd) and t (decimal year at mid-month).
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import dlnm
from . import extras as X
from .compare import dm_test, rmse, skill_interval
from .data import load_data
from .model import cv, design, fit, forecast, in_sample
from .search import spec_of
from .tick_calibration import encode, model_for_calibration, tick_params
from .tick_parameters import search_box
from .ticks import OUTPUT_COLUMNS, simulate_ticks


def _t(dates):
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    return d.year + (d.month - 0.5)/12


def code_of(model):
    """A short label: M0, or the mechanisms with /cal or /dd."""
    if str(model).startswith("M0"):
        return "M0"
    terms, axis = str(model).split(" | ")
    return terms + ("/dd" if axis.startswith("degree") else "/cal")


def _note(msg, t0):
    print(f"   {msg}  [{time.time() - t0:.0f} s]", flush=True)


def read_results(S):
    p = Path(S.results_dir)
    dd = pd.read_excel(p/"ddsindy_results.xlsx", sheet_name=None)
    dl = pd.read_excel(p/"dlnm_results.xlsx", sheet_name=None)
    cmp_ = pd.read_excel(p/"comparison.xlsx", sheet_name=None)
    fc = pd.concat([pd.read_csv(f, parse_dates=["Date"]) for f in sorted(p.glob("forecasts_*.csv"))], ignore_index=True)
    dd["ladder"]["terms"] = dd["ladder"]["terms"].fillna("").astype(str)
    return dict(dd=dd, dl=dl, cmp=cmp_, fc=fc)


def _summary_value(sheet, item):
    s = sheet.set_index("item")["value"]
    return s.get(item)


def _fc(fc, months, name):
    t = fc[(fc["months"] == months) & (fc["forecast"] == name)]
    return t.set_index("Date")["mu"]


def make(S, data=None, extras=True):
    """Write results/figure_data/*.csv.  extras=False skips the extra checks (their files are not written)."""
    t0 = time.time()
    out = Path(S.results_dir)/"figure_data"
    out.mkdir(parents=True, exist_ok=True)
    data = data or load_data(S)
    R = read_results(S)
    dd, dl, fc = R["dd"], R["dl"], R["fc"]
    alpha = data.alpha
    months = data.months
    dates = months["Date"]

    def write(name, table):
        table = table.copy()
        if "Date" in table:
            table["Date"] = pd.to_datetime(table["Date"])
            table.insert(table.columns.get_loc("Date") + 1, "t", np.round(_t(table["Date"]), 6))
            table["Date"] = table["Date"].dt.strftime("%Y-%m-%d")
        table.to_csv(out/name, index=False)

    # ---- the selected model ------------------------------------------------------------------------------
    ladder = dd["ladder"]
    sel_name = _summary_value(dd["summary"], "model")
    row = ladder[ladder["model"] == sel_name].iloc[0]
    spec = spec_of(row)
    des = design(data, spec)
    f = fit(data, spec, data.fit_rows, des=des)
    rows, val = data.fit_rows, data.validation_rows

    # ---- common ------------------------------------------------------------------------------------------------
    obs = pd.DataFrame(dict(Date=dates, year=dates.dt.year, month=dates.dt.month, cases=data.y,
                            provenance=months["provenance"], split=months["split"],
                            population=months["population"], rate=months["rate"],
                            fitted=np.isin(np.arange(len(months)), rows).astype(int)))
    write("observed.csv", obs)
    clim = None
    for name in dlnm.EXPOSURES:
        m = dlnm.monthly_exposure(data, name)[["Date", "raw"]].rename(columns={"raw": name})
        clim = m if clim is None else clim.merge(m, on="Date", how="outer")
    ex = dlnm.monthly_exposure(data)
    clim = clim.merge(ex[["Date", "anomaly"]].rename(columns={"anomaly": "exposure_anomaly"}), on="Date", how="left")
    d = data.daily.copy()
    d["dd4_365"] = np.maximum(d["T"] - 4.0, 0.0).rolling(365, min_periods=30).sum()
    d["month"] = d["Date"].dt.to_period("M").dt.to_timestamp()
    clim = clim.merge(d.groupby("month")["dd4_365"].last().rename_axis("Date").reset_index(), on="Date", how="left")
    write("climate_monthly.csv", clim)
    info = dict(alpha=alpha, selected_model=sel_name, selected_code=code_of(sel_name),
                settings=_summary_value(dd["summary"], "settings"), grid_edge=_summary_value(dd["summary"], "grid_edge"),
                first_fitted=f"{dates.iloc[rows[0]]:%Y-%m-%d}", last_training=f"{dates.iloc[data.train_rows[-1]]:%Y-%m-%d}",
                first_validation=f"{dates.iloc[val[0]]:%Y-%m-%d}", last_month=f"{dates.iloc[-1]:%Y-%m-%d}",
                first_cv_month=f"{dates.iloc[data.folds[0].test[0]]:%Y-%m-%d}",
                last_cv_month=f"{dates.iloc[data.folds[-1].test[-1]]:%Y-%m-%d}",
                dlnm_exposure=S.dlnm_exposure, dlnm_exposure_label=dlnm.EXPOSURES[S.dlnm_exposure][2],
                cv_months=sum(len(fo.test) for fo in data.folds), validation_months=len(val),
                harmonics=S.harmonics, reference_harmonics=S.reference_harmonics,
                weather_anomaly=int(S.weather_anomaly), trend=int(S.trend))
    write("run_info.csv", pd.DataFrame(dict(item=list(info), value=list(info.values()))))

    # ---- DD-SINDy: every candidate --------------------------------------------------------------------------
    traj, cand = X.all_candidates(data, ladder)
    _note("every candidate refitted", t0)
    fr_rows, fr = X.free_running(data, spec, f, des)
    traj = pd.concat([traj, pd.DataFrame(dict(model=sel_name, kind="free_running", row=fr_rows,
                                              Date=dates.iloc[fr_rows].to_numpy(), y=data.y[fr_rows], mu=fr))],
                     ignore_index=True)
    traj["code"] = traj["model"].map(code_of)
    traj["lower95"], traj["upper95"] = X.nb_interval(traj["mu"].to_numpy(), alpha)
    traj["provenance"] = months["provenance"].to_numpy()[traj["row"].to_numpy()]
    write("ddsindy_trajectories.csv", traj[["model", "code", "kind", "Date", "y", "mu", "lower95", "upper95", "provenance"]])
    gate = dd["gate"].set_index("model")
    c = ladder.merge(cand, on="model", suffixes=("", "_refit"))
    c["code"] = c["model"].map(code_of)
    c["selected"] = (c["model"] == sel_name).astype(int)
    c["rank_cv"] = c["cv_rmse"].rank(method="first").astype(int)
    c["gate_peak_ratio"] = c["model"].map(gate["peak_ratio"]) if "peak_ratio" in gate else np.nan
    c["gate_checked"] = c["model"].isin(gate.index).astype(int)
    write("ddsindy_candidates.csv", c.drop(columns=["cv_rmse_refit"], errors="ignore"))

    # ---- DD-SINDy: the selected model -------------------------------------------------------------------------
    vt = dd["validation_terms"].copy()
    mem = [col for col in vt.columns if col not in ("Date", "baseline")]
    Rb = S.n_basis
    for j, d_ in enumerate(des.drivers):            # each memory term relative to its mean over the training months
        if d_ in vt:
            m_ = float(np.mean(des.theta[rows, j*Rb:(j + 1)*Rb] @ f["xi"][j*Rb:(j + 1)*Rb]))
            vt[d_] -= m_
            vt["baseline"] += m_
    vt["all_memory"] = vt[mem].sum(1)
    v = dd["validation"]
    vt["forecast"], vt["observed"] = v["one_origin"].to_numpy(), v["observed"].to_numpy()
    write("ddsindy_terms.csv", vt)
    kb = dd["kernel_bands"].rename(columns={"weight": "fit"})
    ks = dd["kernel_stability"].set_index("driver")
    kb["share_of_refits_keeping_it"] = kb["driver"].map(ks["share_of_refits_keeping_it"])
    kb["split_half_correlation"] = kb["driver"].map(ks["split_half_correlation"])
    write("ddsindy_kernels.csv", kb)
    nest = dd["nested_forecasts"].copy()
    write("ddsindy_nested.csv", nest)
    if dd.get("window_check") is not None:                # the memory-window check (checks.window_check)
        write("ddsindy_window_check.csv", dd["window_check"])
        write("ddsindy_window_kernels.csv", dd["window_kernels"])
        write("ddsindy_window_forecasts.csv", dd["window_forecasts"])
    ch = dd["nested_choices"].copy()
    sq = nest.assign(e=(nest["observed"] - nest["ddsindy"])**2).groupby("fold")["e"].sum()
    ch["share_of_squared_error"] = ch["fold"].map(sq/sq.sum())
    ch["code"] = ch["model"].map(code_of)
    write("ddsindy_nested_choices.csv", ch)

    # peaks of the CV forecasts (dd05) and the shape of each year's peak (dd09)
    cvt = traj[(traj["model"] == sel_name) & (traj["kind"] == "cv")]
    pk = []
    for yr, g in cvt.groupby(pd.to_datetime(cvt["Date"]).dt.year):
        o = obs[obs["year"] == yr]
        pk.append(dict(year=yr, observed_peak=o["cases"].max(), forecast_peak=g["mu"].max(),
                       observed_peak_month=int(o.loc[o["cases"].idxmax(), "month"]),
                       forecast_peak_month=int(pd.to_datetime(g.loc[g["mu"].idxmax(), "Date"]).month),
                       months_forecast=len(g)))
    write("ddsindy_peaks.csv", pd.DataFrame(pk))
    fitted = dd["fitted"]
    shape = []
    for yr in range(dates.dt.year.min(), dates.dt.year.max() + 1):
        o = obs[obs["year"] == yr].set_index("month")["cases"]
        if len(o) < 12:
            continue
        pm = int(o.idxmax())
        if pm == 1:
            continue
        span = "validation" if pd.Timestamp(f"{yr}-{pm:02d}-01") >= dates.iloc[val[0]] else "training"
        src = (fitted.set_index("Date")[["selected", "m0"]] if span == "training"
               else v.set_index("Date")[["one_origin", "m0"]].rename(columns={"one_origin": "selected"}))
        a, b = pd.Timestamp(f"{yr}-{pm:02d}-01"), pd.Timestamp(f"{yr}-{pm - 1:02d}-01")
        if a in src.index and b in src.index:
            shape.append(dict(year=yr, span=span, peak_month=pm, observed=o[pm]/max(o[pm - 1], 1),
                              model=src.loc[a, "selected"]/src.loc[b, "selected"], m0=src.loc[a, "m0"]/src.loc[b, "m0"]))
    write("ddsindy_peak_shape.csv", pd.DataFrame(shape))

    # biological kernel
    bf = dd.get("bio_fits")
    if bf is not None:
        fits = {r_["arm"]: dict(m=r_["m"], k=r_["k"], omega=r_["omega"], log_r=r_["log_r"]) for _, r_ in bf.iterrows()}
        delays, hazard = X.bio_profiles(data, fits)
        write("bio_delays.csv", delays)
        if hazard is not None:
            write("bio_hazard_month.csv", hazard)
        bc = dd["bio_cv"]
        bv = dd["bio_validation"]
        nt = _fc(fc, "cv", "biological kernel, no ticks")
        bio_fc = pd.concat([
            pd.DataFrame(dict(arm="ticks", kind="cv", Date=dates.iloc[bc["row"]].to_numpy(), y=bc["y"], mu=bc["mu"])),
            pd.DataFrame(dict(arm="no ticks", kind="cv", Date=nt.index, y=data.y[np.searchsorted(dates.to_numpy(), nt.index.to_numpy())],
                              mu=nt.to_numpy())),
            pd.DataFrame(dict(arm="ticks", kind="val_one", Date=bv["Date"], y=bv["observed"], mu=bv["one_origin"])),
            pd.DataFrame(dict(arm="ticks", kind="val_rolling", Date=bv["Date"], y=bv["observed"], mu=bv["rolling"]))],
            ignore_index=True)
        write("bio_forecasts.csv", bio_fc)
        bp = pd.concat([dd["bio_parameters"].assign(arm="ticks"), dd["bio_no_ticks_parameters"].assign(arm="no ticks")])
        write("bio_parameters.csv", bp)

    # ---- DLM and the comparators -------------------------------------------------------------------------------
    dfit, dcv, dval = dl["fitted"], dl["cv_forecasts"], dl["validation"]
    ccv, cval = dl["comparators_cv"], dl["comparators_validation"]
    m0cv, m0val = _fc(fc, "cv", "M0 (season only)"), _fc(fc, "validation", "M0 (season only)")
    T = [pd.DataFrame(dict(model="DLM", kind="fit", Date=dfit["Date"], y=dfit["observed"], mu=dfit["dlnm"], alpha=alpha)),
         pd.DataFrame(dict(model="DLM", kind="cv", Date=dcv["Date"], y=dcv["y"], mu=dcv["mu"],
                           alpha=dcv["alpha"] if "alpha" in dcv else alpha)),
         pd.DataFrame(dict(model="DLM", kind="val_one", Date=dval["Date"], y=dval["observed"], mu=dval["dlnm"], alpha=alpha)),
         pd.DataFrame(dict(model="M0 (season only)", kind="fit", Date=fitted["Date"], y=fitted["observed"], mu=fitted["m0"],
                           alpha=alpha)),
         pd.DataFrame(dict(model="M0 (season only)", kind="cv", Date=m0cv.index, mu=m0cv.to_numpy(), alpha=alpha)),
         pd.DataFrame(dict(model="M0 (season only)", kind="val_one", Date=m0val.index, mu=m0val.to_numpy(), alpha=alpha)),
         pd.DataFrame(dict(model="seasonal naive", kind="cv", Date=ccv["Date"], y=ccv["y"], mu=ccv["naive"])),
         pd.DataFrame(dict(model="seasonal naive", kind="val_updated", Date=cval["Date"], y=cval["observed"],
                           mu=cval["naive_updated"])),
         pd.DataFrame(dict(model="seasonal naive (recursive)", kind="val_one", Date=cval["Date"], y=cval["observed"],
                           mu=cval["naive_recursive"]))]
    if ccv["sarimax"].notna().any():
        T += [pd.DataFrame(dict(model="SARIMAX", kind="cv", Date=ccv["Date"], y=ccv["y"], mu=ccv["sarimax"])),
              pd.DataFrame(dict(model="SARIMAX", kind="val_one", Date=cval["Date"], y=cval["observed"], mu=cval["sarimax"]))]
    dtraj = pd.concat(T, ignore_index=True)
    dtraj["Date"] = pd.to_datetime(dtraj["Date"])

    # ---- the extra checks ----------------------------------------------------------------------------------------------
    if extras:
        tab, etraj = X.dlnm_exposures(data)
        write("dlnm_exposures.csv", tab)
        etraj = etraj[etraj["exposure"] != S.dlnm_exposure]
        etraj = etraj.assign(model="DLM, " + etraj["exposure"], Date=dates.iloc[etraj["row"]].to_numpy())
        dtraj = pd.concat([dtraj, etraj[["model", "kind", "Date", "y", "mu"]]], ignore_index=True)
        ls, lc = X.dlnm_lag_sensitivity(data)
        write("dlnm_lag_sensitivity.csv", ls)
        write("dlnm_lag_sensitivity_curves.csv", lc)
        write("dlnm_learning_curve.csv", X.dlnm_learning_curve(data))
        write("dlnm_lag_response.csv", X.dlnm_bands(data))
        nu = X.dlnm_nulls(data)
        write("dlnm_nulls.csv", nu)
        write("dlnm_nulls_summary.csv", pd.DataFrame([
            dict(null=name, replicates=len(g), observed_skill=g["observed_skill_vs_m0"].iloc[0],
                 p_value=(1 + np.sum(g["skill_vs_m0"] >= g["observed_skill_vs_m0"].iloc[0]))/(1 + len(g)),
                 null_95pct=np.percentile(g["skill_vs_m0"], 95)) for name, g in nu.groupby("null")]))
        pl = X.dlnm_planted(data)
        write("dlnm_planted.csv", pl["replicates"])
        write("dlnm_planted_summary.csv", pl["summary"])
        wu = X.dlnm_weather_unknown(data)
        write("dlnm_weather_unknown.csv", wu)
        write("dlnm_weather_skill.csv", _dlnm_weather_skill(S, data, wu, dtraj))
        _note("DLM checks", t0)
    else:
        write("dlnm_lag_response.csv", dl["lag_response"].assign(estimator="model-based"))
    dtraj["y"] = data.y[np.searchsorted(dates.to_numpy(), dtraj["Date"].to_numpy())]
    dtraj["lower95"], dtraj["upper95"] = np.nan, np.nan
    has = dtraj["alpha"].notna().to_numpy()                     # intervals for the NB models only
    lo, hi = X.nb_interval(dtraj["mu"].to_numpy()[has], dtraj["alpha"].to_numpy()[has])
    dtraj.loc[has, "lower95"], dtraj.loc[has, "upper95"] = lo, hi
    write("dlnm_trajectories.csv", dtraj.drop(columns=["alpha"]))

    # comparison tables
    ct = []
    for name, t_ in R["cmp"].items():
        if name == "validation_error_shares":
            write("validation_error_shares.csv", t_)
            continue
        sk = [col for col in t_.columns if col.startswith("skill of")]
        t2 = t_.rename(columns={sk[0]: "skill"} if sk else {}).assign(table=name)
        t2["dm_descriptive"] = int("DM p (descriptive)" in t_.columns)
        ct.append(t2.rename(columns={"95% low": "ci_low", "95% high": "ci_high", "DM p": "dm_p",
                                     "DM p (descriptive)": "dm_p", "advantage demonstrated": "demonstrated"}))
    write("comparison_tables.csv", pd.concat(ct, ignore_index=True))

    if extras:
        # DD-SINDy checks
        wu = X.weather_unknown(data, row)
        write("ddsindy_weather_unknown.csv", wu)
        write("ddsindy_weather_skill.csv", _weather_skill(S, data, wu, traj, fc, dtraj, ladder))
        _note("weather unknown", t0)
        ko, kc = X.kernel_order(data, row)
        write("ddsindy_kernel_order_summary.csv", ko)
        write("ddsindy_kernel_order.csv", kc)
        rc = X.recovery_check(data, row)
        write("ddsindy_recovery_example.csv", rc["example"])
        write("ddsindy_recovery_coefficients.csv", rc["coefficients"])
        write("ddsindy_recovery_kernels.csv", rc["kernels"])
        pk_ = X.planted_kernel(data, row)
        write("ddsindy_planted.csv", pk_["replicates"])
        write("ddsindy_planted_summary.csv", pk_["summary"])
        write("ddsindy_planted_kernels.csv", pk_["curves"])
        _note("simulated data checks", t0)
        mn = X.more_nulls(data, row)
        n1 = dd.get("null_replicates")
        nulls = [] if n1 is None else [pd.DataFrame(dict(null="N1 year-block shuffle", replicate=np.arange(len(n1)),
                                                         cv_rmse=n1["cv_rmse"]))]
        nulls = pd.concat(nulls + [mn], ignore_index=True)
        r_m0 = float(ladder.loc[ladder["model"].str.startswith("M0"), "cv_rmse"].iloc[0])
        nulls["skill_vs_m0"] = 100*(1 - nulls["cv_rmse"]/r_m0)
        write("ddsindy_nulls.csv", nulls)
        obs_n1 = float(row["cv_rmse"])
        obs_n3 = float(ladder.loc[ladder["terms"] == row["terms"], "cv_rmse"].min())
        sm = []
        for name, g in nulls.groupby("null"):
            o = obs_n3 if name.startswith("N3") else obs_n1
            sm.append(dict(null=name, replicates=len(g), observed_cv_rmse=o, observed_skill=100*(1 - o/r_m0),
                           p_value=(1 + np.sum(g["cv_rmse"] <= o))/(1 + len(g)),
                           null_95pct_skill=np.percentile(g["skill_vs_m0"], 95), m0_cv_rmse=r_m0))
        write("ddsindy_nulls_summary.csv", pd.DataFrame(sm))
        _note("negative controls", t0)

    # ---- ticks -------------------------------------------------------------------------------------------------------
    tt = dd.get("tick_parameters")
    ticks_pub = data.ticks.copy()
    tm = [ticks_pub.groupby(ticks_pub.index.to_period("M")).mean().assign(params="published")]
    crow = model_for_calibration(ladder, row)
    if tt is not None and len(tt):
        theta = dict(zip(tt["parameter"], tt["estimate"]))
        theta = {k: (int(round(v)) if k == "diapause_doy" else float(v)) for k, v in theta.items()}
        tp = tick_params(theta)
        cal = simulate_ticks(data.daily["Date"], data.daily["T"], params=tp)
        tm.append(cal.groupby(cal.index.to_period("M")).mean().assign(params="calibrated"))
        free = ([(r_["parameter"], float(r_["lower"]), float(r_["upper"]), str(r_["scale"])) for _, r_ in tt.iterrows()]
                if "scale" in tt else [search_box(n) for n in tt["parameter"]])
        tc = tt.copy()
        pub = {r_["parameter"]: r_["published"] for _, r_ in tt.iterrows()}
        tc["u_published"] = encode(pub, free)
        tc["u_estimate"] = encode(theta, free)
        tc["scale"] = [fr_[3] for fr_ in free]
        write("tick_calibration.csv", tc)
        if "tick_history" in dd:
            write("tick_calibration_history.csv", dd["tick_history"])
        cspec = spec_of(crow)
        dcal = data.with_tick_params(tp)
        rows_out = []
        for lab, dx in (("published", data), ("calibrated", dcal)):
            cp = cv(dx, cspec)
            fx = fit(dx, cspec, rows)
            rows_out += [pd.DataFrame(dict(params=lab, kind="cv", Date=dates.iloc[cp["row"]].to_numpy(), y=cp["y"], mu=cp["mu"])),
                         pd.DataFrame(dict(params=lab, kind="val_one", Date=dates.iloc[val].to_numpy(), y=data.y[val],
                                           mu=forecast(dx, fx, val, int(val[0] - 1)))),
                         pd.DataFrame(dict(params=lab, kind="fit", Date=dates.iloc[rows].to_numpy(), y=data.y[rows],
                                           mu=in_sample(dx, fx, rows)))]
        write("tick_calibration_forecasts.csv", pd.concat(rows_out, ignore_index=True).assign(model=crow["model"]))
        if dd.get("tick_nested_folds") is not None:
            write("tick_nested_folds.csv", dd["tick_nested_folds"])
            write("tick_nested_forecasts.csv", dd["tick_nested_forecasts"])
    if dd.get("tick_screen") is not None:                 # the screen the pipeline ran (and chose with)
        write("tick_identifiability.csv", dd["tick_screen"].assign(model=crow["model"]))
    elif extras:
        calibrated = [] if tt is None else list(tt["parameter"])
        ti = X.tick_identifiability(data, crow, calibrated)
        if ti is not None:
            write("tick_identifiability.csv", ti.assign(model=crow["model"]))
        _note("tick identifiability", t0)
    tmon = pd.concat(tm).reset_index().rename(columns={"index": "Date"})
    tmon["Date"] = tmon["Date"].dt.to_timestamp()
    write("ticks_monthly.csv", tmon[["params", "Date"] + OUTPUT_COLUMNS])
    _note(f"figure data written to {out}", t0)
    return out


def _weather_skill(S, data, wu, traj, fc, dtraj, ladder):
    """Skill of the selected model (weather known, climatology, analog years) against the seasonal naive,
    M0 and the best incidence-only model, on the CV months and the validation months (one origin)."""
    c_only = ladder[ladder["terms"] == "c"].sort_values("cv_rmse")
    inc = c_only["model"].iloc[0] if len(c_only) else None
    refs = {"cv": {"seasonal naive": dtraj[(dtraj["model"] == "seasonal naive") & (dtraj["kind"] == "cv")],
                   "M0 (season only)": traj[(traj["code"] == "M0") & (traj["kind"] == "cv")]},
            "val_one": {"seasonal naive (recursive)": dtraj[(dtraj["model"] == "seasonal naive (recursive)")
                                                             & (dtraj["kind"] == "val_one")],
                        "M0 (season only)": traj[(traj["code"] == "M0") & (traj["kind"] == "val_one")]}}
    if inc:
        refs["cv"]["incidence memory only"] = traj[(traj["model"] == inc) & (traj["kind"] == "cv")]
        refs["val_one"]["incidence memory only"] = traj[(traj["model"] == inc) & (traj["kind"] == "val_one")]
    out = []
    for prot, rr in refs.items():
        w = wu[wu["protocol"] == prot]
        for weather in ("known", "analog (mean of years)", "climatology"):
            g = w[w["weather"] == weather].set_index("Date")["mu"]
            g.index = pd.to_datetime(g.index)
            for rname, rt in rr.items():
                r_ = rt.assign(Date=pd.to_datetime(rt["Date"])).set_index("Date")["mu"].reindex(g.index)
                y = data.y[np.searchsorted(data.months["Date"].to_numpy(), g.index.to_numpy())]
                lo, hi = skill_interval(y, g.to_numpy(), r_.to_numpy(), S.ci_block, S.n_boot_ci, S.seed)
                out.append(dict(months=prot, weather=weather, reference=rname, n=len(g),
                                rmse=rmse(y, g), rmse_reference=rmse(y, r_), skill=100*(1 - rmse(y, g)/rmse(y, r_)),
                                ci_low=lo, ci_high=hi, dm_p=dm_test(y, g.to_numpy(), r_.to_numpy(), S.horizon),
                                reference_model=inc if rname == "incidence memory only" else rname))
    return pd.DataFrame(out)


def _dlnm_weather_skill(S, data, wu, dtraj):
    """Skill against the seasonal naive forecast on the CV months: M0 (no weather) and the DLM with
    the exposure after the origin known, replaced by its climatology, or by analog years."""
    nv = dtraj[(dtraj["model"] == "seasonal naive") & (dtraj["kind"] == "cv")].set_index("Date")["mu"]
    m0 = dtraj[(dtraj["model"] == "M0 (season only)") & (dtraj["kind"] == "cv")].set_index("Date")["mu"]
    out = []
    series = [("M0 (season only), no weather", m0)] + [
        (f"DLM, weather {w}", wu[wu["weather"] == w].set_index("Date")["mu"])
        for w in ("known", "climatology", "analog (mean of years)")]
    for name, mu in series:
        mu.index = pd.to_datetime(mu.index)
        ref = nv.reindex(mu.index)
        y = data.y[np.searchsorted(data.months["Date"].to_numpy(), mu.index.to_numpy())]
        lo, hi = skill_interval(y, mu.to_numpy(), ref.to_numpy(), S.ci_block, S.n_boot_ci, S.seed)
        out.append(dict(forecast=name, reference="seasonal naive", n=len(mu), rmse=rmse(y, mu),
                        skill=100*(1 - rmse(y, mu)/rmse(y, ref)), ci_low=lo, ci_high=hi,
                        dm_p=dm_test(y, mu.to_numpy(), ref.to_numpy(), S.horizon)))
    return pd.DataFrame(out)
