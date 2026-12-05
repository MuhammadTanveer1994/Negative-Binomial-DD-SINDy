"""The DLM figures (fig01-fig18), drawn from results/figure_data/.

The benchmark is a distributed-lag model linear in one exposure with a spline over the lags (the file
names call it the DLNM).

fig12 shows the denominator in use (the population offset) and fig13 the incidence-memory kernel K_c(a)
of the selected DD-SINDy model (the DLM reads past exposure, lags 0-12, but no past incidence).  fig02 and
fig03 are sensitivity checks (the exposure and the lag spline are pre-declared, so nothing is screened or
penalised)."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ACC, ACC2, ACC3, ACC4, GREY, INK, acf, pearson, rmse

DLM = "DLM"
LABEL = {"max_of_daily_max": "max of daily max", "mean_of_daily_max": "mean of daily max", "mean_temp": "mean temp",
         "mean_of_daily_min": "mean of daily min", "degree_days_4C": "degree-days > 4C", "cold_days": "cold days"}


def _exposure(fd):
    return LABEL.get(fd.S.dlnm_exposure, fd.S.dlnm_exposure)


def fig01_descriptive(fd):
    o, c = fd.observed, fd.get("climate_monthly")
    c = c[c["Date"] <= fd.last_month]
    fig, ax = plt.subplots(2, 2, figsize=(14, 7), constrained_layout=True)
    ax[0, 0].plot(o["Date"], o["cases"], lw=1.8, color=ACC)
    rec = o[o["provenance"] == "reconstructed"]
    ax[0, 0].plot(rec["Date"], rec["cases"], lw=1.8, color=GREY, label="2009-2015 (annual totals split by 2016's months)")
    ax[0, 0].set(title="Monthly Lyme cases (targets in use)", ylabel="cases")
    ax[0, 0].legend(frameon=False)
    prof = o.groupby("month")["cases"].mean()
    ax[0, 1].bar(prof.index, prof.to_numpy(), color=ACC)
    ax[0, 1].set(title="Mean seasonal profile", xlabel="month", ylabel="mean cases", xticks=range(1, 13))
    for col, lab, colr in (("mean_temp", "mean temperature", ACC), ("mean_of_daily_max", "mean of the daily max", ACC2),
                           ("max_of_daily_max", "max of the daily max (the DLM exposure)", ACC4),
                           ("mean_of_daily_min", "mean of the daily min", ACC3)):
        ax[1, 0].plot(c["Date"], c[col], lw=1.3, color=colr, label=lab)
    ax[1, 0].set(title="Monthly temperature summaries", ylabel="C")
    ax[1, 0].legend(frameon=False, fontsize=7, loc="lower right", ncol=2)
    ax[1, 1].plot(c["Date"], c["degree_days_4C"], color=ACC, lw=1.5, label="degree-days > 4 C in the month")
    ax[1, 1].plot(c["Date"], c["dd4_365"]/10, color=ACC3, lw=1.5, label="past 365 days / 10 (the Dc driver's scale)")
    ax[1, 1].set(title="Degree-day regressors", xlabel="date", ylabel="degree-days")
    ax[1, 1].legend(frameon=False, fontsize=8)
    return fig, dict(cases=o, seasonal_profile=prof.reset_index(), climate=c)


def fig02_exposure_sensitivity(fd):
    t = fd.get("dlnm_exposures").sort_values("skill_vs_m0", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), constrained_layout=True)
    x = np.arange(len(t))
    col = [ACC2 if p else ACC for p in t["predeclared"]]
    ax[0].errorbar(x, t["skill_vs_m0"], yerr=[t["skill_vs_m0"] - t["ci_low"], t["ci_high"] - t["skill_vs_m0"]],
                   fmt="none", ecolor=GREY, capsize=3)
    ax[0].scatter(x, t["skill_vs_m0"], c=col, zorder=3, s=40)
    ax[0].axhline(0, color=INK, lw=1)
    ax[0].set(xticks=x, title="Exposure sensitivity: CV skill against M0 with block-bootstrap 95% CI",
              ylabel="RMSE skill vs M0 (%)")
    ax[0].set_xticklabels([LABEL.get(e, e) for e in t["exposure"]], rotation=40, ha="right")
    ax[1].bar(x, t["share_folds_beating_m0"], color=col)
    ax[1].axhline(0.5, color=INK, ls="--", lw=1)
    ax[1].set(xticks=x, ylim=(0, 1.05), title="Robustness on the same 11 folds",
              ylabel="share of folds beating M0")
    ax[1].set_xticklabels([LABEL.get(e, e) for e in t["exposure"]], rotation=40, ha="right")
    fig.suptitle(f"Orange: the pre-declared exposure ({_exposure(fd)}).  A sensitivity check: the analysis does not "
                 "screen exposures, so these results never change it", fontsize=9)
    return fig, dict(exposures=t)


def fig03_lag_sensitivity(fd):
    t, cur = fd.get("dlnm_lag_sensitivity"), fd.get("dlnm_lag_sensitivity_curves")
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), constrained_layout=True)
    for ml, colr in zip(sorted(t["max_lag"].unique()), (ACC3, ACC, ACC4)):
        s = t[t["max_lag"] == ml]
        ax[0].plot(s["lag_df"], s["cv_rmse"], "o-", color=colr, label=f"lags 0-{ml}")
    p = t[t["predeclared"]]
    ax[0].plot(p["lag_df"], p["cv_rmse"], "o", ms=12, mfc="none", mec=ACC2, mew=2, label="pre-declared (lags 0-12, 4 df)")
    ax[0].set(xlabel="natural-spline basis functions in the lag", ylabel="CV RMSE (cases per month)",
              title="Lag window and spline size (a sensitivity check)")
    ax[0].legend(frameon=False)
    s = cur[cur["max_lag"] == fd.S.dlnm_max_lag]
    for df, colr in zip(sorted(s["lag_df"].unique()), (GREY, ACC2, ACC, ACC3)):
        g = s[s["lag_df"] == df]
        ax[1].plot(g["lag"], g["w"], "o-", ms=3, color=colr, lw=2.2 if df == fd.S.dlnm_lag_df else 1.2, label=f"{df} df")
    ax[1].axhline(0, color=INK, ls="--", lw=1)
    ax[1].set(xlabel="lag (months)", ylabel="log rate ratio per C of anomaly",
              title="The lag response for each spline size (lags 0-12)")
    ax[1].legend(frameon=False)
    return fig, dict(cv=t, curves=cur)


def fig04_development_fit(fd):
    fig, ax = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True, constrained_layout=True)
    m0, dn = fd.dl("M0 (season only)", "fit"), fd.dl(DLM, "fit")
    ax[0].plot(m0["Date"], m0["y"], color=INK, lw=2.1, label="observed (training)")
    for t_, lab, colr in ((m0, "M0 season only (no climate)", ACC), (dn, f"DLM {_exposure(fd)}", ACC2)):
        ax[0].plot(t_["Date"], t_["mu"], lw=1.5, color=colr, label=f"{lab} (RMSE {rmse(t_['y'], t_['mu']):.1f})")
        ax[1].plot(t_["Date"], t_["y"] - t_["mu"], lw=1.3, color=colr, label=lab)
    ax[0].set(ylabel="monthly cases", title="Training months: observed vs fitted (descriptive only)")
    ax[0].legend(frameon=False, ncol=3)
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].set(xlabel="date", ylabel="residual (cases)")
    return fig, dict(m0=m0, dlnm=dn)


def _band(ax, d, lo, hi, color, label, alpha=0.25):
    ax.fill_between(d["lag"], d[lo], d[hi], color=color, alpha=alpha, lw=0, label=label)


def fig05_lag_response(fd):
    lr = fd.get("dlnm_lag_response")
    est = {e: g.reset_index(drop=True) for e, g in lr.groupby("estimator")}
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), constrained_layout=True)
    mb = est["model-based"]
    if "HAC" in est:
        _band(ax[0, 0], est["HAC"], "low95", "high95", ACC, "HAC 95%")
        _band(ax[1, 0], est["HAC"], "cum_low95", "cum_high95", ACC, "HAC 95%")
    if "block bootstrap" in est:
        b = est["block bootstrap"]
        _band(ax[0, 0], b, "low95", "high95", ACC2, "block-bootstrap 95%", 0.2)
        ax[0, 0].plot(b["lag"], b["median"], "--", color=ACC2, lw=1.2, label="bootstrap median")
        _band(ax[1, 1], b, "cum_low95", "cum_high95", ACC2, "block-bootstrap 95%", 0.2)
    _band(ax[0, 1], mb, "low95", "high95", ACC3, "model-based 95%")
    if "block bootstrap" not in est:
        _band(ax[1, 1], mb, "cum_low95", "cum_high95", ACC3, "model-based 95%")
    for a in ax[0]:
        a.plot(mb["lag"], mb["w"], "o-", ms=4, color=ACC, lw=2)
        a.axhline(0, color=INK, ls="--", lw=1)
        a.set(ylabel="log rate ratio per C of anomaly")
        a.legend(frameon=False, loc="upper left")
    for a in ax[1]:
        a.plot(mb["lag"], mb["cumulative"], color=ACC, lw=2)
        a.axhline(0, color=INK, ls="--", lw=1)
        a.set(xlabel="lag (months)", ylabel="cumulative log rate ratio")
        a.legend(frameon=False, loc="lower left")
    e = _exposure(fd)
    ax[0, 0].set_title(f"{e}: lag response (HAC and block bootstrap)")
    ax[0, 1].set_title(f"{e}: lag response (model-based)")
    ax[1, 0].set_title(f"{e}: cumulative lag contribution (HAC)")
    ax[1, 1].set_title(f"{e}: cumulative lag contribution (bootstrap)")
    return fig, {k: v for k, v in est.items()}


def fig06_development_oos(fd):
    fig, ax = plt.subplots(2, 1, figsize=(14, 8), sharex=True, constrained_layout=True)
    o = fd.observed
    o = o[(o["Date"] >= pd.Timestamp("2010-01-01")) & (o["Date"] <= fd.train_end)]
    ax[0].plot(o["Date"], o["cases"], color=INK, lw=2, label="observed (training)")
    d = fd.dl(DLM, "cv")
    ax[0].fill_between(d["Date"], d["lower95"], d["upper95"], color=ACC, alpha=0.15, lw=0,
                       label="DLM 95% NB interval (each fold's dispersion)")
    models = [("seasonal naive", ACC3), ("M0 (season only)", GREY), (DLM, ACC), ("SARIMAX", ACC4)]
    others = [m for m in fd.get("dlnm_trajectories")["model"].unique() if m.startswith("DLM, ")]
    data = {}
    for m, colr in models + [(m, None) for m in others]:
        t_ = fd.dl(m, "cv")
        if not len(t_):
            continue
        lab = f"{m} (RMSE {rmse(t_['y'], t_['mu']):.1f})"
        kw = dict(lw=1.6, marker=".", ms=4, color=colr) if colr else dict(lw=0.8, alpha=0.6)
        for k, g in t_.groupby((t_["Date"].diff() > pd.Timedelta(days=40)).cumsum()):
            ax[0].plot(g["Date"], g["mu"], label=lab if k == 0 else None, **kw)
            ax[1].plot(g["Date"], g["y"] - g["mu"], **kw)
        data[m[:31]] = t_
    ax[0].set(ylabel="monthly cases", title="Rolling-origin forecasts on the training months (11 origins, 6 months each; "
              "weather known)")
    ax[0].legend(frameon=False, ncol=2, fontsize=7.5)
    ax[1].axhline(0, color=INK, lw=1)
    ax[1].set(xlabel="date", ylabel="forecast error (cases)")
    return fig, data


def fig07_residual_diagnostics(fd):
    fits = [("M0 season only", fd.dl("M0 (season only)", "fit")), (f"DLM {_exposure(fd)}", fd.dl(DLM, "fit")),
            (f"DD-SINDy {fd.selected_code}", fd.dd(fd.selected, "fit"))]
    fig, ax = plt.subplots(2, 3, figsize=(15, 7), constrained_layout=True)
    data = {}
    for j, (lab, t_) in enumerate(fits):
        r = pearson(t_["y"], t_["mu"], fd.alpha)
        ax[0, j].plot(t_["Date"], r, lw=1, color=ACC)
        ax[0, j].axhline(0, color=INK, lw=1)
        ax[0, j].set_title(f"{lab}: Pearson residuals")
        lags, rr, band = acf(r)
        ax[1, j].vlines(lags, 0, rr, color=ACC)
        ax[1, j].plot(lags, rr, "o", color=ACC, ms=4)
        ax[1, j].fill_between(lags[1:], -band[1:], band[1:], color=ACC, alpha=0.2, lw=0)
        ax[1, j].axhline(0, color=INK, lw=1)
        ax[1, j].set(ylim=(-1, 1), title=f"{lab}: residual ACF", xlabel="lag (months)")
        data[lab[:31]] = pd.DataFrame(dict(Date=t_["Date"], pearson=r))
        data[("acf " + lab)[:31]] = pd.DataFrame(dict(lag=lags, acf=rr, band95=band))
    return fig, data


def fig08_learning_curve(fd):
    t = fd.get("dlnm_learning_curve")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4), constrained_layout=True)
    for m, colr in (("M0 (season only)", ACC), ("DLM", ACC2)):
        s = t[t["model"] == m]
        ax[0].plot(s["train_months"], s["log_score"], "o-", color=colr, label=m)
        ax[1].plot(s["train_months"], s["rmse"], "o-", color=colr, label=m)
    ax[0].set(xlabel="training months (just before the holdout)", ylabel="NB log score (lower is better)",
              title="Learning curve: the last 24 training months held out")
    ax[1].set(xlabel="training months (just before the holdout)", ylabel="RMSE on the holdout (cases)",
              title="The same holdout, RMSE")
    ax[0].legend(frameon=False)
    return fig, dict(learning_curve=t)


def fig09_validation(fd):
    fig, ax = plt.subplots(figsize=(13, 4.6), constrained_layout=True)
    o = fd.observed
    o = o[o["Date"] >= fd.val_start]
    ax.plot(o["Date"], o["cases"], color=INK, lw=2, label="observed (validation)")
    sel = [("seasonal naive", "val_updated", ACC3, "seasonal naive, updated monthly"),
           ("seasonal naive (recursive)", "val_one", "#E3A008", "seasonal naive, recursive"),
           ("M0 (season only)", "val_one", GREY, "M0 season only (no climate)"),
           (DLM, "val_one", ACC, f"DLM {_exposure(fd)}"),
           ("DLM, degree_days_4C", "val_one", ACC4, "DLM degree-days > 4 C"),
           ("SARIMAX", "val_one", "#8C564B", "SARIMAX + exposure")]
    data = {}
    for m, kind, colr, lab in sel:
        t_ = fd.dl(m, kind)
        if not len(t_):
            continue
        ax.plot(t_["Date"], t_["mu"], color=colr, lw=1.6, label=f"{lab} (RMSE {rmse(t_['y'], t_['mu']):.1f})")
        data[lab[:31]] = t_
    ax.set(ylabel="monthly cases", title="Retrospective validation, one forecast from the end of training "
           "(weather known; the months were inspected during development)")
    ax.legend(frameon=False, ncol=2)
    return fig, data


def fig11_summary_dashboard(fd):
    fig = plt.figure(figsize=(15, 9.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3)
    a = fig.add_subplot(gs[0, :])
    o = fd.observed
    dev, lock = o[o["Date"] <= fd.train_end], o[o["Date"] >= fd.val_start]
    a.plot(dev["Date"], dev["cases"], color=INK, lw=1.6, label="observed, training")
    a.plot(lock["Date"], lock["cases"], color="#777777", lw=1.6, label="observed, validation")
    cv_, va = fd.dl(DLM, "cv"), fd.dl(DLM, "val_one")
    for k, g in cv_.groupby((cv_["Date"].diff() > pd.Timedelta(days=40)).cumsum()):
        a.plot(g["Date"], g["mu"], "--", color=ACC, lw=1.8, label="DLM rolling-origin CV" if k == 0 else None)
    a.plot(va["Date"], va["mu"], color=ACC2, lw=2, label="DLM validation (one origin)")
    a.set(ylabel="cases", title="Observed and out-of-sample DLM trajectories")
    a.legend(frameon=False, ncol=4)
    b = fig.add_subplot(gs[1, 0])
    lr = fd.get("dlnm_lag_response")
    mb = lr[lr["estimator"] == "model-based"]
    bb = lr[lr["estimator"] == ("block bootstrap" if (lr["estimator"] == "block bootstrap").any() else "model-based")]
    b.fill_between(bb["lag"], bb["low95"], bb["high95"], color=ACC2, alpha=0.2, lw=0)
    b.plot(mb["lag"], mb["w"], color=ACC, lw=2)
    b.axhline(0, color=INK, ls="--", lw=1)
    b.set(title=f"{_exposure(fd)}: lag response", xlabel="lag (months)")
    rows = [("seasonal naive", "cv", "val_updated"), ("M0 (season only)", "cv", "val_one"), (DLM, "cv", "val_one"),
            ("SARIMAX", "cv", "val_one")]
    rows += [(m, "cv", "val_one") for m in fd.get("dlnm_trajectories")["model"].unique() if m.startswith("DLM, ")]
    dev_r, val_r = [], []
    for m, k1, k2 in rows:
        t1, t2 = fd.dl(m, k1), fd.dl(m, k2)
        if len(t1):
            dev_r.append((m, rmse(t1["y"], t1["mu"])))
        if len(t2):
            val_r.append((m, rmse(t2["y"], t2["mu"])))
    for gi, (vals, title, colr) in enumerate(((dev_r, "Development (CV) RMSE", ACC), (val_r, "Validation RMSE", ACC2))):
        c = fig.add_subplot(gs[1, gi + 1])
        names = [v[0] for v in vals]
        c.barh(names, [v[1] for v in vals], color=colr)
        c.set(title=title, xlabel="RMSE (cases)")
        c.tick_params(axis="y", labelsize=7.5)
    tx = fig.add_subplot(gs[2, :2])
    tx.axis("off")
    ex = fd.get("dlnm_exposures") if fd.has("dlnm_exposures") else None
    nul = fd.get("dlnm_nulls_summary") if fd.has("dlnm_nulls_summary") else None
    wk = fd.get("dlnm_weather_skill") if fd.has("dlnm_weather_skill") else None
    lines = [f"EXPOSURE         : {fd.info['dlnm_exposure_label']} (pre-declared; anomaly vs 2009-2015 month-of-year mean)",
             f"LAG STRUCTURE    : lags 0-{fd.S.dlnm_max_lag}, natural cubic spline, {fd.S.dlnm_lag_df} basis functions, unpenalised",
             f"BASELINE         : population offset + intercept + {fd.S.reference_harmonics} seasonal harmonics (M0's); NB alpha {fd.alpha:.3f}",
             f"CV RMSE          : DLM {dev_r[2][1]:.1f}  vs  M0 {dev_r[1][1]:.1f}  vs  seasonal naive {dev_r[0][1]:.1f}",
             f"VALIDATION RMSE  : DLM {val_r[2][1]:.1f}  vs  M0 {val_r[1][1]:.1f}  (one forecast from the end of training)"]
    if ex is not None:
        p = ex[ex["predeclared"]].iloc[0]
        lines.append(f"SKILL VS M0 (CV) : {p['skill_vs_m0']:+.1f}% [{p['ci_low']:+.1f}, {p['ci_high']:+.1f}]; "
                     f"beats M0 in {p['share_folds_beating_m0']:.0%} of folds")
    if nul is not None:
        lines.append("NULLS            : " + "; ".join(f"{r_['null']} p = {r_['p_value']:.3f}" for _, r_ in nul.iterrows()))
    if wk is not None:
        k = wk[wk["forecast"].str.contains("known")]
        u = wk[wk["forecast"].str.contains("analog")]
        if len(k) and len(u):
            lines.append(f"WEATHER UNKNOWN  : skill vs seasonal naive {k['skill'].iloc[0]:+.1f}% (known) -> "
                         f"{u['skill'].iloc[0]:+.1f}% (analog years)")
    tx.text(0, 1, "\n".join(lines), family="monospace", fontsize=9, va="top",
            bbox=dict(boxstyle="round", fc="#f4f4f4", ec="#cccccc"))
    return fig, dict(cv=cv_, validation=va, lag_response=mb, cv_rmse=pd.DataFrame(dev_r, columns=["model", "rmse"]),
                     validation_rmse=pd.DataFrame(val_r, columns=["model", "rmse"]))


def fig12_denominator(fd):
    o = fd.observed
    fig, ax = plt.subplots(1, 2, figsize=(13, 3.8), constrained_layout=True)
    known = o[(o["year"] >= 2016) & (o["year"] <= 2025)]
    ax[0].plot(o["Date"], o["population"]/1e6, color=ACC, lw=2, label="population in use (log-linear trend outside 2016-2025)")
    ax[0].plot(known["Date"], known["population"]/1e6, ".", color=INK, ms=4, label="the workbook's population, 2016-2025")
    ax[0].set(ylabel="millions", title="Denominator: Ontario population, offset log(N/100,000)")
    ax[0].legend(frameon=False, fontsize=8)
    ax[1].plot(o["Date"], o["rate"], color=ACC2, lw=1.5)
    ax[1].set(ylabel="cases per 100,000 per month", title="Incidence rate (what the incidence memory c reads, as its log)")
    fig.suptitle("No risk-area or expansion denominator: the growth of the endemic area is left to the memory terms", fontsize=9)
    return fig, dict(population=o[["Date", "population", "rate", "provenance"]])


def fig13_kc_kernel(fd):
    k = fd.get("ddsindy_kernels")
    g = k[k["driver"] == "c"]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    if not len(g):
        for a in ax:
            a.text(0.5, 0.5, "the selected model has no incidence memory", ha="center", transform=a.transAxes)
        return fig, {}
    unit = g["unit"].iloc[0]
    ax[0].fill_between(g["lag"], g["low95"], g["high95"], color=ACC3, alpha=0.25, lw=0, label="95% moving-block band")
    ax[0].plot(g["lag"], g["fit"], color=ACC3, lw=2, label="K_c(a), point estimate")
    ax[0].axhline(0, color=INK, ls="--", lw=1)
    ax[0].set(xlabel=f"lag a ({unit})", ylabel="weight on the log incidence rate", title=f"Incidence-memory kernel K_c(a) of {fd.selected_code}")
    ax[0].legend(frameon=False)
    lag = g["lag"].to_numpy()
    cum = np.concatenate([[0], np.cumsum(np.diff(lag)*(g["fit"].to_numpy()[1:] + g["fit"].to_numpy()[:-1])/2)])
    clo = np.concatenate([[0], np.cumsum(np.diff(lag)*(g["low95"].to_numpy()[1:] + g["low95"].to_numpy()[:-1])/2)])
    chi = np.concatenate([[0], np.cumsum(np.diff(lag)*(g["high95"].to_numpy()[1:] + g["high95"].to_numpy()[:-1])/2)])
    ax[1].plot(lag, cum, color=ACC3, lw=2, label="cumulative weight")
    ax[1].plot(lag, clo, ":", color=ACC3, lw=1, label="pointwise band, integrated (indicative)")
    ax[1].plot(lag, chi, ":", color=ACC3, lw=1)
    ax[1].axhline(0, color=INK, ls="--", lw=1)
    ax[1].set(xlabel=f"lag a ({unit})", ylabel="integral of K_c from 0 to a",
              title="Cumulative weight: a 1% higher past rate over the window moves this month by about this many %")
    ax[1].title.set_fontsize(9)
    ax[1].legend(frameon=False)
    return fig, dict(kernel=g, cumulative=pd.DataFrame(dict(lag=lag, cumulative=cum, low=clo, high=chi)))


def fig14_kernel_uncertainty(fd):
    lr = fd.get("dlnm_lag_response")
    k = fd.get("ddsindy_kernels")
    exo = [d for d in k["driver"].unique() if d != "c"]
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.4), constrained_layout=True)
    mb = lr[lr["estimator"] == "model-based"]
    for e, colr in (("model-based", ACC3), ("HAC", ACC), ("block bootstrap", ACC2)):
        g = lr[lr["estimator"] == e]
        if len(g):
            ax[0].plot(g["lag"], g["low95"], "--", color=colr, lw=1, label=e)
            ax[0].plot(g["lag"], g["high95"], "--", color=colr, lw=1)
    ax[0].plot(mb["lag"], mb["w"], color=INK, lw=2.2, label="point estimate")
    ax[0].axhline(0, color=INK, ls=":", lw=1)
    ax[0].set(title=f"DLM {_exposure(fd)}: three uncertainty estimators", xlabel="lag (months)",
              ylabel="log rate / C of anomaly")
    ax[0].legend(frameon=False, fontsize=7)
    rep = lr[lr["estimator"] == ("block bootstrap" if (lr["estimator"] == "block bootstrap").any() else "model-based")]
    ax[1].fill_between(rep["lag"], rep["low95"], rep["high95"], color=ACC2, alpha=0.25, lw=0)
    ax[1].plot(mb["lag"], mb["w"], "o-", color=ACC2, lw=2, ms=4)
    ax[1].axhline(0, color=INK, ls="--", lw=1)
    ax[1].set(title=f"REPORTED band: {rep['estimator'].iloc[0]}", xlabel="lag (months)")
    for a, d, colr in ((ax[2], exo[-1] if exo else None, ACC), (ax[3], "c", ACC3)):
        g = k[k["driver"] == d]
        if not len(g):
            a.set_visible(False)
            continue
        a.fill_between(g["lag"], g["low95"], g["high95"], color=colr, alpha=0.25, lw=0)
        a.plot(g["lag"], g["fit"], color=colr, lw=2)
        a.axhline(0, color=INK, ls="--", lw=1)
        a.set(title=f"DD-SINDy {fd.selected_code}: K_{d}(a)" + (" (physiological time)" if "degree" in g["unit"].iloc[0] else ""),
              xlabel=f"lag ({g['unit'].iloc[0]})")
    return fig, dict(dlnm=lr, ddsindy_kernels=k)


def fig15_nested_cv(fd):
    n = fd.get("ddsindy_nested")
    dn = fd.dl(DLM, "cv").set_index("Date").reindex(n["Date"])
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    ax[0].plot(n["Date"], n["observed"], color=INK, lw=2, label="observed")
    ax[0].plot(n["Date"], dn["mu"].to_numpy(), color=ACC, lw=2,
               label=f"DLM (RMSE {rmse(n['observed'], dn['mu']):.1f})")
    ax[0].plot(n["Date"], n["m0"], "--", color=ACC2, lw=1.6, label=f"M0, no climate (RMSE {rmse(n['observed'], n['m0']):.1f})")
    ax[0].set(ylabel="monthly cases", title="The nested months, out of sample only")
    ax[0].legend(frameon=False)
    blocks = []
    for fold, g in n.groupby("fold"):
        d = dn.loc[g["Date"]]
        blocks.append(dict(block=f"{g['Date'].iloc[0]:%b %Y}", dlnm=rmse(g["observed"], d["mu"]),
                           m0=rmse(g["observed"], g["m0"]), ddsindy=rmse(g["observed"], g["ddsindy"])))
    b = pd.DataFrame(blocks)
    x = np.arange(len(b))
    for i, (col, lab, colr) in enumerate((("dlnm", "DLM", ACC), ("m0", "M0", GREY), ("ddsindy", "DD-SINDy nested", ACC2))):
        ax[1].bar(x + (i - 1)*0.27, b[col], 0.27, color=colr, label=lab)
    ax[1].set(xticks=x, ylabel="RMSE (cases)", title="RMSE by outer block (the DLM chooses nothing, so its CV is nested)")
    ax[1].set_xticklabels(b["block"], rotation=35, ha="right", fontsize=8)
    ax[1].legend(frameon=False)
    return fig, dict(nested=n.assign(dlnm=dn["mu"].to_numpy()), blocks=b)


def fig16_permutation_nulls(fd):
    nu, sm = fd.get("dlnm_nulls"), fd.get("dlnm_nulls_summary")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), constrained_layout=True)
    for (name, g), colr in zip(nu.groupby("null"), (ACC, ACC3)):
        ax[0].hist(g["skill_vs_m0"], bins=30, alpha=0.5, color=colr, label=name)
    obs = float(sm["observed_skill"].iloc[0])
    ax[0].axvline(obs, color=INK, lw=2.5, label=f"observed {obs:+.2f}%")
    ax[0].set(xlabel="CV skill vs M0 (% RMSE)", ylabel="replicates", title="Null distributions of the DLM's skill")
    ax[0].legend(frameon=False)
    ax[1].barh(sm["null"], sm["p_value"], color=[ACC3 if p < 0.05 else ACC for p in sm["p_value"]])
    ax[1].axvline(0.05, color=INK, ls="--", lw=1)
    ax[1].set(xlabel="one-sided p", title="p-values (0.05 dashed)")
    return fig, dict(nulls=nu, summary=sm)


def fig17_synthetic_recovery(fd):
    s, r = fd.get("dlnm_planted_summary"), fd.get("dlnm_planted")
    obs = float(s["observed_effect"].iloc[0])
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), constrained_layout=True)
    ax[0].plot(s["amplitude"], s["detection"], "s--", color=ACC2, label="lag response declared significant (Wald p < 0.05)")
    ax[0].axhline(0.8, color=INK, ls=":", lw=1)
    ax[0].set(xlabel="planted effect (log-RR of a 1-SD anomaly)", ylabel="rate", ylim=(-0.03, 1.05),
              title="Detection (the exposure is pre-declared)")
    ax[1].plot(s["amplitude"], s["median_corr"], "o-", color=ACC)
    ax[1].axhline(0, color=INK, ls=":", lw=1)
    ax[1].set(xlabel="planted effect", ylabel="corr(recovered, true)", title="Lag-response SHAPE recovery (median)")
    ax[2].plot(s["amplitude"], s["coverage"], "o-", color=ACC)
    ax[2].axhline(0.95, color=INK, ls=":", lw=1)
    ax[2].set(xlabel="planted effect", ylabel="share of lags covered", title="Band coverage of the true lag response")
    for a in ax:
        a.axvline(obs, color=ACC3, lw=2, label=f"observed Ontario effect ({obs:.2f})")
    ax[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    return fig, dict(summary=s, replicates=r)


def fig18_weather_unknown(fd):
    sk, wu = fd.get("dlnm_weather_skill"), fd.get("dlnm_weather_unknown")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
    y = np.arange(len(sk))[::-1]
    for yi, (_, r_) in zip(y, sk.iterrows()):
        colr = ACC if "known" in r_["forecast"] or "M0" in r_["forecast"] else ACC2
        ax[0].plot([r_["ci_low"], r_["ci_high"]], [yi, yi], color=colr, lw=2)
        ax[0].plot(r_["skill"], yi, "o", color=colr, ms=7)
    ax[0].axvline(0, color=INK, lw=1)
    ax[0].set(yticks=y, xlabel="skill vs seasonal naive (%) with 95% CI",
              title="Weather known (blue) vs weather unknown (orange), CV months")
    ax[0].set_yticklabels(sk["forecast"], fontsize=8)
    k = wu[wu["weather"] == "known"]
    u = wu[wu["weather"] == "analog (mean of years)"]
    ax[1].scatter(k["y"], k["mu"], s=14, color=ACC, alpha=0.7, label="weather known")
    ax[1].scatter(u["y"], u["mu"], s=14, color=ACC2, alpha=0.7, label="weather unknown (analog years)")
    m = float(np.nanmax(wu["y"]))
    ax[1].plot([0, m], [0, m], "k--", lw=1)
    ax[1].set(xlabel="observed monthly cases", ylabel="forecast", title="DLM: CV months")
    ax[1].legend(frameon=False)
    return fig, dict(skill=sk, forecasts=wu)


FIGURES = [fig01_descriptive, fig02_exposure_sensitivity, fig03_lag_sensitivity, fig04_development_fit,
           fig05_lag_response, fig06_development_oos, fig07_residual_diagnostics, fig08_learning_curve,
           fig09_validation, fig11_summary_dashboard, fig12_denominator, fig13_kc_kernel, fig14_kernel_uncertainty, fig15_nested_cv,
           fig16_permutation_nulls, fig17_synthetic_recovery, fig18_weather_unknown]
NEEDS = {"fig02_exposure_sensitivity": "dlnm_exposures", "fig03_lag_sensitivity": "dlnm_lag_sensitivity",
         "fig08_learning_curve": "dlnm_learning_curve", "fig16_permutation_nulls": "dlnm_nulls",
         "fig17_synthetic_recovery": "dlnm_planted_summary", "fig18_weather_unknown": "dlnm_weather_skill"}
