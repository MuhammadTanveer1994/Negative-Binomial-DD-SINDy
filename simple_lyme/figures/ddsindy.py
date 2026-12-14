"""The DD-SINDy figures (dd01-dd14 and the biological kernel), drawn from results/figure_data/.

The model has no continuous daily solver: for the "solved trajectory" these figures draw
the free-running monthly recursion (one forecast from the first fitted month to the end of the
record, the model's own output as its incidence memory).  dd01 checks the method on data
simulated from the fitted model, and dd02 plants
a kernel of known shape on the activity driver."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import (ACC, ACC2, ACC3, ACC4, GREY, INK, cap_axis, pearson, plot_observed, rmse,
                     shade_validation)

DRIVER_NAME = {"c": "incidence memory", "A": "activity exp(omega T)", "Dc": "degree-days of the past year",
               "W": "winter cold", "Nq": "simulated questing nymphs (tick model)",
               "Na": "simulated questing adults (tick model)"}


def _title(fd):
    return f"{fd.selected} ({fd.info['settings']})"


def dd01_method_validation(fd):
    ex, co, ke = fd.get("ddsindy_recovery_example"), fd.get("ddsindy_recovery_coefficients"), fd.get("ddsindy_recovery_kernels")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True)
    e = ex[ex["true_mu"].notna()]
    ax[0].plot(e["Date"], e["true_mu"], color=GREY, lw=3, label="true mean (the fitted model)")
    ax[0].plot(e["Date"], e["simulated"], ".", color=INK, ms=4, label="simulated counts")
    ax[0].plot(e["Date"], e["fitted"], "--", color=ACC, lw=1.6, label="refitted: training months")
    ax[0].plot(e["Date"], e["forecast"], "--", color=ACC2, lw=1.6, label="refitted: one forecast, validation months")
    ax[0].axvline(fd.val_start, color=INK, ls=":", lw=1)
    ax[0].set(ylabel="monthly cases", title="(a) one series simulated from the selected model")
    ax[0].legend(frameon=False, fontsize=7.5)
    y = np.arange(len(co))[::-1]
    ax[1].errorbar(co["median"], y, xerr=[co["median"] - co["low95"], co["high95"] - co["median"]], fmt="o",
                   color=ACC, ms=5, capsize=2, label="recovered: median, 95% of series")
    ax[1].plot(co["true"], y, "D", color=INK, ms=6, mfc="none", mew=1.5, label="truth")
    ax[1].axvline(0, color=INK, lw=1)
    ax[1].set(yticks=y, xlabel="standardised coefficient", title=f"(b) recovered terms ({fd.S.n_synthetic} series)")
    ax[1].set_yticklabels(co["coefficient"])
    ax[1].legend(frameon=False, fontsize=7.5)
    for d, colr in zip(ke["driver"].unique(), (ACC3, ACC, ACC4, ACC2, GREY)):
        g = ke[ke["driver"] == d]
        s = max(float(np.abs(g["true"]).max()), 1e-12)
        a = (g["lag"] - g["lag"].min())/max(g["lag"].max() - g["lag"].min(), 1e-12)
        ax[2].fill_between(a, g["low95"]/s, g["high95"]/s, color=colr, alpha=0.15, lw=0)
        ax[2].plot(a, g["true"]/s, color=colr, lw=2.4, label=f"K_{d} true")
        ax[2].plot(a, g["median"]/s, "--", color=colr, lw=1.6, label=f"K_{d} recovered (r = {g['corr'].iloc[0]:.2f})")
    ax[2].axhline(0, color=INK, lw=1)
    ax[2].set(xlabel="lag, as a share of each kernel's window", ylabel="kernel / max |true kernel|",
              title="(c) kernel shapes: truth vs recovered (median, 95% band)")
    ax[2].legend(frameon=False, fontsize=7, ncol=2)
    return fig, dict(example=ex, coefficients=co, kernels=ke)


def dd02_claims_budget(fd):
    s, r, k = fd.get("ddsindy_planted_summary"), fd.get("ddsindy_planted"), fd.get("ddsindy_planted_kernels")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True)
    fpr = float(s.loc[s["amplitude"] == 0, "power"].iloc[0]) if (s["amplitude"] == 0).any() else np.nan
    ax[0].plot(s["amplitude"], s["power"], "o-", color=ACC, lw=2, label="power (calibrated likelihood-ratio test)")
    ax[0].plot(s["amplitude"], s["kept"], "v-", color=GREY, label="kept by the sparsity step (lambda 0.05)")
    ax[0].plot(s["amplitude"], s["median_corr"], "s--", color=ACC2, label="median kernel correlation")
    ax[0].axhline(0.8, color=INK, ls=":", lw=1)
    ax[0].axhline(fpr, color=ACC3, ls="--", lw=1.2, label=f"false-positive rate = {fpr:.0%}")
    obs = s["observed_A_term_sd"].iloc[0] if "observed_A_term_sd" in s else np.nan
    if np.isfinite(obs):
        ax[0].axvline(obs, color=ACC4, lw=1.5, label=f"size of the selected model's A term ({obs:.2f})")
    ax[0].set(xlabel="planted effect size (SD of the planted term in log mu)", ylabel="rate / correlation",
              ylim=(-0.03, 1.05), title="Detection and shape recovery")
    ax[0].legend(frameon=False, fontsize=7.5)
    pos = r[r["amplitude"] > 0]
    amps = sorted(pos["amplitude"].unique())
    rng = np.random.default_rng(0)
    for a_, colr in zip(amps, (ACC3, ACC, ACC4, ACC2, GREY, INK, "#8C564B")):
        g = pos[pos["amplitude"] == a_]
        ax[1].plot(np.full(len(g), a_)*np.exp(rng.normal(0, 0.06, len(g))), g["mean_lag"], "o", ms=4, alpha=0.7, color=colr)
    ax[1].axhline(float(s["true_mean_lag"].iloc[0]), color=INK, lw=2, label="planted mean lag")
    ax[1].set(xscale="log" if len(amps) > 1 else "linear", xlabel="planted effect size", ylabel="recovered mean lag (months)",
              title="Mean-lag recovery")
    ax[1].legend(frameon=False)
    pl = k.drop_duplicates("lag")
    ax[2].plot(pl["lag"], pl["planted"]/pl["planted"].sum(), color=INK, lw=2.5, label="planted kernel")
    for a_, colr in zip([a for a in amps if a <= 0.4] or amps[:1], (ACC3, ACC, ACC4, ACC2)):
        g = k[k["amplitude"] == a_]
        for i, (_, gg) in enumerate(g.groupby("replicate")):
            if i > 1:
                break
            w = gg["weight"]/max(abs(gg["weight"].sum()), 1e-12)
            ax[2].plot(gg["lag"], w, color=colr, lw=1.1, label=f"size {a_:g}" if i == 0 else None)
    ax[2].axhline(0, color=INK, lw=1)
    ax[2].set(xlabel="lag a (months)", ylabel="kernel / its mass", title="Recovered kernels, mass-normalised")
    ax[2].legend(frameon=False, fontsize=7.5)
    return fig, dict(summary=s, replicates=r, kernels=k)


def dd03_nulls(fd):
    nu, sm = fd.get("ddsindy_nulls"), fd.get("ddsindy_nulls_summary")
    names = list(sm["null"])
    fig, ax = plt.subplots(1, len(names), figsize=(5.4*len(names), 3.8), constrained_layout=True, squeeze=False)
    for a, name in zip(ax[0], names):
        g = nu[nu["null"] == name]
        r_ = sm[sm["null"] == name].iloc[0]
        a.hist(g["skill_vs_m0"], bins=30, color="#b3b3b3")
        a.axvline(r_["null_95pct_skill"], color=ACC3, ls="--", lw=1.5, label="null 95th pct")
        a.axvline(r_["observed_skill"], color=ACC2, lw=2.5, label=f"observed ({r_['observed_skill']:+.1f}%)")
        a.set(xlabel="CV skill vs M0 (%)", title=f"{name}   p = {r_['p_value']:.3f}")
        a.legend(frameon=False, fontsize=7.5)
    return fig, dict(nulls=nu, summary=sm)


def dd04_kernel_bands(fd):
    k = fd.get("ddsindy_kernels")
    drivers = list(dict.fromkeys(k["driver"]))
    fig, ax = plt.subplots(1, len(drivers), figsize=(6.2*len(drivers), 4.3), constrained_layout=True, squeeze=False)
    for a, d in zip(ax[0], drivers):
        g = k[k["driver"] == d]
        a.fill_between(g["lag"], g["low95"], g["high95"], color=ACC, alpha=0.22, lw=0, label="95% moving-block ensemble")
        a.plot(g["lag"], g["median"], color=ACC, lw=1.8, label="ensemble median")
        a.plot(g["lag"], g["fit"], "--", color=ACC2, lw=2, label="point estimate")
        a.axhline(0, color=INK, ls=":", lw=1)
        share = g["share_of_refits_keeping_it"].iloc[0]
        a.set(title=f"K_{d} {DRIVER_NAME.get(d, d)}   (kept in {share:.0%} of refits)", xlabel=f"lag a ({g['unit'].iloc[0]})",
              ylabel="kernel weight")
        a.legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"{_title(fd)}: bands CONDITIONAL on the selected model and settings; "
                 f"{fd.S.n_boot} moving-block bootstrap refits of the training months; "
                 "model-selection and tick-parameter uncertainty not included", fontsize=9)
    return fig, dict(kernels=k)


def _segments(t, gap_days=40):
    return t.groupby((t["Date"].diff() > pd.Timedelta(days=gap_days)).cumsum())


def dd05_trajectory(fd):
    cvt, fr = fd.dd(fd.selected, "cv"), fd.dd(fd.selected, "free_running")
    m0 = fd.dd("M0 (season only)", "cv")
    fig = plt.figure(figsize=(16, 10.5), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.25, 1, 1])
    a = fig.add_subplot(gs[0, :])
    plot_observed(a, fd)
    a.plot(fr["Date"], fr["mu"], color=ACC4, lw=2.2, label="free-running recursion from the first fitted month")
    for k, g in _segments(cvt):
        a.fill_between(g["Date"], g["lower95"], g["upper95"], color=ACC2, alpha=0.18, lw=0)
        a.plot(g["Date"], g["mu"], color=ACC2, lw=2.4, label="rolling-origin 6-month forecasts (CV)" if k == 0 else None)
    shade_validation(a, fd)
    cap_axis(a, fd.observed["cases"].max(), 1.15)
    a.set(ylabel="monthly cases", title=f"Observed vs recovered trajectory - {_title(fd)}\nrolling-origin curves = the "
          f"SELECTED model refitted on the {fd.info['cv_months']} CV months that selected it (not selection-aware: the "
          "nested procedure is dd08)")
    a.legend(frameon=False, ncol=3, fontsize=7.5, loc="upper left")
    b = fig.add_subplot(gs[1, 0])
    b.scatter(cvt["y"], cvt["mu"], color=ACC2, s=18, label="rolling-origin")
    m = max(cvt["y"].max(), cvt["mu"].max())*1.05
    b.plot([0, m], [0, m], "k--", lw=1)
    b.set(xlim=(0, m), ylim=(0, m), xlabel="observed", ylabel="predicted", title="Predicted vs observed")
    c = fig.add_subplot(gs[1, 1])
    r = pearson(cvt["y"], cvt["mu"], fd.alpha)
    c.vlines(cvt["Date"], 0, r, color=ACC)
    c.plot(cvt["Date"], r, "o", color=ACC, ms=4)
    c.axhline(0, color=INK, lw=1)
    for h in (-2, 2):
        c.axhline(h, color=GREY, ls=":", lw=1)
    c.set(ylabel="Pearson residual", title="Rolling-origin residuals")
    d = fig.add_subplot(gs[1, 2])
    mon = cvt.assign(month=cvt["Date"].dt.month).groupby("month")[["y", "mu"]].mean()
    d.plot(mon.index, mon["y"], "o-", color=INK, lw=1.8, label="observed")
    d.plot(mon.index, mon["mu"], "s--", color=ACC2, lw=1.8, label="forecast")
    d.set(xlabel="month", ylabel="mean cases", title="Seasonal shape reproduced?")
    d.legend(frameon=False)
    pk = fd.get("ddsindy_peaks")
    e = fig.add_subplot(gs[2, 0])
    x = np.arange(len(pk))
    e.bar(x - 0.2, pk["observed_peak"], 0.4, color=INK, label="observed")
    e.bar(x + 0.2, pk["forecast_peak"], 0.4, color=ACC2, label="forecast")
    e.set(xticks=x, xlabel="year", ylabel="peak month cases", title="Peak size")
    e.set_xticklabels(pk["year"])
    e.legend(frameon=False)
    f = fig.add_subplot(gs[2, 1])
    f.scatter(pk["observed_peak_month"], pk["forecast_peak_month"], color=ACC2, s=60, zorder=3)
    f.plot([1, 12], [1, 12], "k--", lw=1)
    f.set(xlim=(1, 12), ylim=(1, 12), xlabel="observed peak month", ylabel="forecast peak month", title="Peak timing")
    gbar = fig.add_subplot(gs[2, 2])
    frt = fr[fr["Date"] <= fd.train_end]
    frv = fr[fr["Date"] >= fd.val_start]
    vo, vr = fd.dd(fd.selected, "val_one"), fd.dd(fd.selected, "val_rolling")
    bars = [(f"rolling-origin CV - {fd.selected_code}", rmse(cvt["y"], cvt["mu"]), ACC2),
            ("rolling-origin CV - M0", rmse(m0["y"], m0["mu"]), GREY),
            ("free-running, training span", rmse(frt["y"], frt["mu"]), ACC3),
            ("free-running, validation span", rmse(frv["y"], frv["mu"]), ACC4),
            ("validation, one forecast", rmse(vo["y"], vo["mu"]), ACC),
            ("validation, rolling origins", rmse(vr["y"], vr["mu"]), ACC)]
    gbar.barh([b_[0] for b_ in bars][::-1], [b_[1] for b_ in bars][::-1], color=[b_[2] for b_ in bars][::-1])
    gbar.set(xlabel="RMSE (cases)", title="Forecast protocols")
    gbar.tick_params(axis="y", labelsize=8)
    return fig, dict(cv=cvt, free_running=fr, peaks=pk, rmse=pd.DataFrame(bars, columns=["protocol", "rmse", "colour"]))


def dd06_full_record(fd):
    fit_, vr, vo = fd.dd(fd.selected, "fit"), fd.dd(fd.selected, "val_rolling"), fd.dd(fd.selected, "val_one")
    fig, ax = plt.subplots(figsize=(16, 5), constrained_layout=True)
    plot_observed(ax, fd)
    ax.plot(fit_["Date"], fit_["mu"], color=ACC4, lw=2, label=f"training: fitted (RMSE {rmse(fit_['y'], fit_['mu']):.1f})")
    ax.fill_between(vr["Date"], vr["lower95"], vr["upper95"], color=ACC2, alpha=0.18, lw=0)
    ax.plot(vr["Date"], vr["mu"], color=ACC2, lw=3, label=f"validation: rolling 6-month origins (RMSE {rmse(vr['y'], vr['mu']):.1f})")
    ax.plot(vo["Date"], vo["mu"], "--", color=ACC4, lw=2,
            label=f"validation: one forecast from {fd.train_end:%b %Y} (RMSE {rmse(vo['y'], vo['mu']):.1f})")
    shade_validation(ax, fd)
    ax.set(ylabel="monthly cases", title=f"Full record, training and retrospective validation - {_title(fd)}")
    ax.legend(frameon=False, ncol=3, fontsize=8, loc="upper left")
    return fig, dict(fit=fit_, validation_rolling=vr, validation_one=vo)


def dd07_weather_unknown(fd):
    sk = fd.get("ddsindy_weather_skill")
    parts = [(m, sk[sk["months"] == m]) for m in ("cv", "val_one") if (sk["months"] == m).any()]
    fig, ax = plt.subplots(1, len(parts), figsize=(9*len(parts), 4.6), constrained_layout=True, squeeze=False)
    colr = {"known": ACC, "analog (mean of years)": ACC2, "climatology": ACC3}
    for a, (m, g) in zip(ax[0], parts):
        g = g.reset_index(drop=True)
        y = np.arange(len(g))[::-1]
        for yi, (_, r_) in zip(y, g.iterrows()):
            a.plot([r_["ci_low"], r_["ci_high"]], [yi, yi], color=colr[r_["weather"]], lw=2.2)
            a.plot(r_["skill"], yi, "o", color=colr[r_["weather"]], ms=7)
        a.axvline(0, color=INK, lw=1)
        a.set(yticks=y, xlabel="DD-SINDy skill vs reference (%) with 95% CI",
              title=("CV months (66)" if m == "cv" else "validation months, one forecast (42)"))
        a.set_yticklabels([f"weather {r_['weather']}  vs  {r_['reference']}" for _, r_ in g.iterrows()], fontsize=7.5)
    fig.suptitle("Weather known (blue) vs weather unknown: analog years (orange), climatology (green); "
                 "the tick model is re-run on the replaced weather", fontsize=10)
    return fig, dict(skill=sk)


def dd08_nested_procedure(fd):
    n, ch = fd.get("ddsindy_nested"), fd.get("ddsindy_nested_choices")
    fig, ax = plt.subplots(2, 1, figsize=(13.5, 7.6), gridspec_kw=dict(height_ratios=[2.2, 1]), constrained_layout=True)
    for i, (fold, g) in enumerate(n.groupby("fold")):
        if i % 2 == 0:
            ax[0].axvspan(g["Date"].min() - pd.Timedelta(days=15), g["Date"].max() + pd.Timedelta(days=15),
                          color="#efe6f1", lw=0)
    ax[0].plot(n["Date"], n["observed"], "k.-", lw=1, ms=4, label="observed")
    ax[0].plot(n["Date"], n["ddsindy"], color=ACC, lw=2.2,
               label=f"nested DD-SINDy procedure (RMSE {rmse(n['observed'], n['ddsindy']):.1f}, {len(n)} months)")
    ax[0].plot(n["Date"], n["m0"], "--", color=GREY, lw=1.8, label=f"nested M0, no memory (RMSE {rmse(n['observed'], n['m0']):.1f})")
    ax[0].set(ylabel="monthly cases", title="Nested procedure: mechanisms, lag axis, settings and dispersion re-chosen "
              "inside every outer fold from the folds before it; shaded = outer blocks")
    ax[0].legend(frameon=False, loc="upper left")
    x = np.arange(len(ch))
    ax[1].bar(x - 0.2, ch["rmse_block"], 0.4, color=ACC, label="nested procedure")
    ax[1].bar(x + 0.2, ch["rmse_block_m0"], 0.4, color=GREY, label="nested M0")
    for xi, (_, r_) in zip(x, ch.iterrows()):
        ax[1].text(xi - 0.2, 1, f"{r_['share_of_squared_error']:.0%}", ha="center", va="bottom", fontsize=7.5, color="white")
    ax[1].set(xticks=x, ylabel="RMSE (cases)", title="RMSE by outer block and the model chosen in it "
              "(% = share of the procedure's squared error)")
    ax[1].set_xticklabels([f"{r_['block']}\n{r_['code']}" for _, r_ in ch.iterrows()], fontsize=7)
    ax[1].legend(frameon=False)
    return fig, dict(nested=n, choices=ch)


def dd09_forecast_diagnostics(fd):
    vo, vr = fd.dd(fd.selected, "val_one"), fd.dd(fd.selected, "val_rolling")
    m0 = fd.dd("M0 (season only)", "val_one")
    terms, shape, cand = fd.get("ddsindy_terms"), fd.get("ddsindy_peak_shape"), fd.get("ddsindy_candidates")
    fig, ax = plt.subplots(2, 2, figsize=(15.5, 10.2), constrained_layout=True)
    a = ax[0, 0]
    o = fd.observed
    o = o[o["Date"] >= fd.val_start]
    a.plot(o["Date"], o["cases"], "k.-", lw=1, ms=4, label="observed")
    a.plot(vo["Date"], vo["mu"], color=ACC, lw=2.2, label=f"{fd.selected_code}, one origin (RMSE {rmse(vo['y'], vo['mu']):.1f})")
    a.plot(vr["Date"], vr["mu"], ":", color=ACC, lw=1.8, label=f"{fd.selected_code}, rolling origins (RMSE {rmse(vr['y'], vr['mu']):.1f})")
    a.plot(m0["Date"], m0["mu"], "--", color=GREY, lw=1.8, label=f"M0, no memory (RMSE {rmse(m0['y'], m0['mu']):.1f})")
    e2 = (vo["y"] - vo["mu"])**2
    i = int(np.argmax(e2.to_numpy()))
    r_ = vo.iloc[i]
    a.annotate(f"{r_['Date']:%b %Y}: {e2.iloc[i]/e2.sum():.0%} of the\none-origin squared error", xy=(r_["Date"], r_["y"]),
               xytext=(r_["Date"] - pd.Timedelta(days=500), r_["y"]*0.95), fontsize=8, arrowprops=dict(arrowstyle="->"))
    a.set(ylabel="monthly cases", title=f"(a) Validation, {len(vo)} months (retrospective)")
    a.legend(frameon=False, fontsize=8)
    b = ax[0, 1]
    mem = [col for col in terms.columns if col not in ("Date", "t", "baseline", "all_memory", "forecast", "observed")]
    for col, colr in zip(mem, (ACC, ACC2, ACC3, ACC4, GREY)):
        b.plot(terms["Date"], terms[col], color=colr, lw=1.5, label=f"memory term {col}")
    b.plot(terms["Date"], terms["all_memory"], color=INK, lw=2.4, label="all memory terms")
    b.axhline(0, color=GREY, lw=1)
    b.set(ylabel="contribution to log(mean), relative to the training mean",
          title=f"(b) {fd.selected_code}: what its memory terms add along the forecast\n"
          "(0 = the term's average over the training months; -0.7 halves the forecast)")
    b.legend(frameon=False, fontsize=8)
    c = ax[1, 0]
    c.plot(shape["year"], shape["observed"], "o-", color=INK, lw=1.8, label="observed")
    c.plot(shape["year"], shape["model"], "o-", color=ACC, lw=1.8,
           label=f"{fd.selected_code}: in-sample fit (training years), one-origin forecast (validation years)")
    c.plot(shape["year"], shape["m0"], "--", color=GREY, lw=1.5, label="M0, no memory")
    vy = shape.loc[shape["span"] == "validation", "year"]
    if len(vy):
        c.axvspan(vy.min() - 0.5, vy.max() + 0.5, color="#efe6f1", lw=0)
    c.set(xlabel="year", ylabel="peak month / month before", title="(c) The shape of each year's peak (shaded: validation)")
    c.legend(frameon=False, fontsize=8)
    d = ax[1, 1]
    cc = cand[cand["val_rolling_rmse"].notna()]
    d.scatter(cc["feedback_gain"], cc["val_rolling_rmse"], color=GREY, s=36)
    sel = cc[cc["selected"] == 1]
    d.scatter(sel["feedback_gain"], sel["val_rolling_rmse"], color=ACC2, s=80, zorder=3, label="selected")
    for _, r_ in cc.sort_values("cv_rmse").head(15).iterrows():
        d.annotate(r_["code"], (r_["feedback_gain"], r_["val_rolling_rmse"]), fontsize=6.5, xytext=(3, 2),
                   textcoords="offset points")
    d.set(yscale="log", xlabel="feedback gain G (median over the training months)",
          ylabel="validation RMSE, rolling origins (cases)",
          title="(d) Every candidate: feedback gain vs validation error\n(descriptive - not a selection rule; "
          "labels: the 15 best by CV)")
    d.legend(frameon=False)
    return fig, dict(validation=pd.concat([vo, vr, m0]), terms=terms, peak_shape=shape, candidates=cc)


def dd10_bio_kernel(fd):
    dl, fc, hz, bp = fd.get("bio_delays"), fd.get("bio_forecasts"), fd.get("bio_hazard_month"), fd.get("bio_parameters")
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), constrained_layout=True)
    for arm, colr in (("ticks", ACC), ("no ticks", GREY)):
        g = dl[dl["arm"] == arm]
        if len(g):
            ax[0].plot(g["day"], np.maximum(g["density"], 1e-12), color=colr, lw=2,
                       label=f"{arm}: mean {g['mean'].iloc[0]:.0f} d, shape {g['shape'].iloc[0]:.2f}")
    ax[0].set(yscale="log", ylim=(1e-6, None), xlabel="days from bite to reported case", ylabel="density",
              title="(a) Fitted delay kernel g(a)")
    ax[0].legend(frameon=False, fontsize=8)
    o = fd.observed
    ax[1].plot(o["Date"], o["cases"], color=GREY, lw=1, label="observed")
    cv_ = fc[(fc["arm"] == "ticks") & (fc["kind"] == "cv")]
    vo = fc[(fc["arm"] == "ticks") & (fc["kind"] == "val_one")]
    ax[1].plot(cv_["Date"], cv_["mu"], ".", color=ACC, ms=5, label=f"rolling-origin CV (RMSE {rmse(cv_['y'], cv_['mu']):.1f})")
    ax[1].plot(vo["Date"], vo["mu"], color=ACC3, lw=2, label=f"validation, one origin (RMSE {rmse(vo['y'], vo['mu']):.1f})")
    ax[1].set(ylabel="monthly cases", title="(b) Ticks arm: forecasts")
    ax[1].legend(frameon=False, fontsize=8)
    x = np.arange(1, 13)
    ax[2].bar(x - 0.2, hz["nymphs"], 0.4, color=ACC, label="nymphs")
    ax[2].bar(x + 0.2, hz["adults"], 0.4, color=ACC4, label="adults")
    ax[2].set(xticks=x, xlabel="calendar month", ylabel="share of the peak month's hazard",
              title="(c) Tick hazard by stage (training fit)")
    ax[2].legend(frameon=False)
    return fig, dict(delays=dl, forecasts=fc, hazard=hz, parameters=bp)


def dd11_ladder(fd, n=20):
    c = fd.get("ddsindy_candidates").sort_values("cv_rmse").head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.3*len(c) + 1.4), constrained_layout=True)
    colr = [ACC2 if s else (ACC if a == "calendar" else ACC3) for s, a in zip(c["selected"], c["axis"])]
    ax.barh(c["model"], c["cv_rmse"], color=colr)
    for i, v in enumerate(c["cv_rmse"]):
        ax.text(v, i, f" {v:.1f}", va="center", fontsize=7.5)
    ax.set(xlabel=f"CV RMSE (cases per month, {fd.info['cv_months']} forecast months)",
           title="The best candidates (blue: calendar lags, green: degree-day lags, orange: selected)")
    ax.title.set_fontsize(9)
    return fig, dict(ladder=c)


def dd12_kernel_order(fd):
    sm, k = fd.get("ddsindy_kernel_order_summary"), fd.get("ddsindy_kernel_order")
    drivers = list(dict.fromkeys(k["driver"]))
    fig, ax = plt.subplots(1, len(drivers), figsize=(5.2*len(drivers), 4.0), constrained_layout=True, squeeze=False)
    sty = {"quadratic (production)": dict(color="#2a78d6", lw=2.6, ls="-"),
           "linear, same settings": dict(color=GREY, lw=1.8, ls="--"),
           "linear, settings re-searched": dict(color=INK, lw=1.8, ls="-")}
    for a, d in zip(ax[0], drivers):
        for name, g in k[k["driver"] == d].groupby("variant", sort=False):
            r_ = sm[sm["variant"] == name].iloc[0]
            lab = f"{name}, CV {r_['cv_rmse']:.1f}" + (f" ({r_['change_pct']:+.0f}%)" if "linear" in name else "")
            a.plot(g["lag"], g["weight"], label=lab, **sty.get(name, {}))
        a.axhline(0, color="#666666", lw=1)
        a.set(title=f"K_{d} {DRIVER_NAME.get(d, d)}", xlabel=f"lag a ({k.loc[k['driver'] == d, 'unit'].iloc[0]})",
              ylabel="kernel weight")
    ax[0][0].legend(frameon=False, fontsize=7.5, loc="best")
    fig.suptitle(f"{fd.selected}'s kernels: a quadratic kernel (production) bends; a linear kernel cannot", fontsize=10,
                 fontweight="bold")
    return fig, dict(summary=sm, kernels=k)


def _window_colours(n):
    """Light (short window) to dark (long window)."""
    return plt.cm.viridis_r(np.linspace(0.15, 0.95, n))


def dd13_memory_window(fd):
    """How far back the kernels reach: the selected mechanisms with the window fixed at each length (other
    settings re-searched; same fitted and CV months).  Row 1: CV, nested and validation RMSE against the
    window on each lag axis.  Rows 2-3: the fitted kernels for every window (degree-day, calendar)."""
    w, k = fd.get("ddsindy_window_check"), fd.get("ddsindy_window_kernels")
    axes_ = [a for a in ("degree-day", "calendar") if a in set(w["axis"])]
    drivers = list(dict.fromkeys(k["driver"]))
    fig = plt.figure(figsize=(5.0*max(len(drivers), 2), 4.0 + 3.4*len(axes_)), constrained_layout=True)
    gs = fig.add_gridspec(1 + len(axes_), 2*len(drivers) if len(drivers) > 1 else 2)
    half = (2*len(drivers) if len(drivers) > 1 else 2)//2
    letters = iter("abcdefghijklmnop")
    for i, axis in enumerate(axes_):
        a = fig.add_subplot(gs[0, i*half:(i + 1)*half])
        t = w[w["axis"] == axis].sort_values("sigma")
        x = t["sigma"].to_numpy(float)
        for col, colr, mk, lab in (("cv_rmse", ACC, "o", "CV, 66 months (settings chosen on these)"),
                                   ("nested_rmse", ACC2, "s", "nested, 54 months (window fixed)"),
                                   ("validation_rmse_one_origin", ACC4, "^", "validation, one origin, 42 months")):
            a.plot(x, t[col], "-", marker=mk, color=colr, lw=1.8, ms=6, label=lab)
        bad = t[~t["gate_passes"].astype(bool)]
        if len(bad):
            a.plot(bad["sigma"], bad["cv_rmse"], "x", color="#b00000", ms=11, mew=2, label="fails the stability gate")
        ref = t[t["reference"].astype(bool)]
        for _, r_ in ref.iterrows():
            a.axvline(r_["sigma"], color=GREY, ls="--", lw=1)
            a.text(r_["sigma"], 0.98, ("selected " if r_["selected"] else "best on this axis "), rotation=90,
                   va="top", ha="right", fontsize=7.5, color="#555555", transform=a.get_xaxis_transform())
        unit = "months" if axis == "calendar" else "years of warmth"
        a.set_xticks(x)
        a.set_xticklabels([f"{v:g}" + ("" if axis == "calendar" else f"\n~{m:.0f} mo")
                           for v, m in zip(x, t["reach_months_median"])], fontsize=7.5)
        a.set(xlabel=f"memory window sigma ({unit})" + ("" if axis == "calendar" else "; ~ median months it reaches back"),
              ylabel="RMSE (cases per month)", title=f"({next(letters)}) {axis} lags: error against the memory window")
        if i == len(axes_) - 1:
            a.legend(frameon=False, fontsize=7, loc="upper left")
    for i, axis in enumerate(axes_):
        kk = k[k["axis"] == axis]
        sig = sorted(set(kk["sigma"]))
        cols = dict(zip(sig, _window_colours(len(sig))))
        for j, d in enumerate(drivers):
            a = fig.add_subplot(gs[1 + i, 2*j:2*j + 2] if len(drivers) > 1 else gs[1 + i, :])
            # the y-axis follows the kernels of the longer half of the windows; short windows concentrate the
            # same effect on a short stretch of lags, so their weights are larger and may run off the axis
            long_ = kk[(kk["driver"] == d) & (kk["sigma"] >= np.median(sig)) & kk["kept"].astype(bool)]["weight"]
            cut = False
            for sg in sig:
                g = kk[(kk["driver"] == d) & (kk["sigma"] == sg)]
                if not len(g):
                    continue
                removed = not bool(g["kept"].iloc[0])
                a.plot(g["lag"], g["weight"], color=cols[sg], lw=2.4 if sg == max(sig) else 1.5,
                       ls=":" if removed else "-", label=f"{sg:g}" + (" (removed)" if removed else ""))
                if len(long_) and not removed:
                    cut |= bool(g["weight"].max() > 1.6*max(long_.max(), 0.05) or
                                g["weight"].min() < 1.6*min(long_.min(), -0.05))
            if len(long_):
                lo_, hi_ = min(long_.min(), 0.0), max(long_.max(), 0.0)
                pad = 0.6*max(hi_ - lo_, 0.1)
                a.set_ylim(lo_ - pad, hi_ + pad)
                if cut:
                    a.text(0.99, 0.02, "shorter windows run off the axis (see the data file)", ha="right", va="bottom",
                           fontsize=6.5, color="#666666", transform=a.transAxes)
            a.axhline(0, color="#666666", lw=0.8)
            unit_ = kk["unit"].iloc[0] if len(kk) else ""
            a.set(xlabel=f"lag a ({unit_})", ylabel="kernel weight",
                  title=f"({next(letters)}) K_{d} {DRIVER_NAME.get(d, d)}, {axis} lags")
            a.title.set_fontsize(9)
            if j == 0:
                a.legend(frameon=False, fontsize=7, title="window" + (" (months)" if axis == "calendar" else " (years)"),
                         title_fontsize=7, ncol=2)
    fig.suptitle(f"Memory window of {'+'.join(drivers)}: how far back the kernels reach (dotted: kernel removed by the "
                 "sparsity step)", fontsize=10, fontweight="bold")
    return fig, dict(window_check=w, kernels=k)


def dd14_memory_window_forecasts(fd):
    """The validation forecasts (one origin) and the nested forecasts for every window."""
    w, f = fd.get("ddsindy_window_check"), fd.get("ddsindy_window_forecasts")
    axes_ = [a for a in ("degree-day", "calendar") if a in set(w["axis"])]
    fig, ax = plt.subplots(len(axes_), 2, figsize=(16, 4.2*len(axes_)), constrained_layout=True, squeeze=False,
                           width_ratios=[1, 1.15])
    letters = iter("abcdefgh")
    for i, axis in enumerate(axes_):
        t = w[w["axis"] == axis].set_index("sigma")
        sig = sorted(t.index)
        cols = dict(zip(sig, _window_colours(len(sig))))
        unit = "mo" if axis == "calendar" else "yr"
        for j, kind in enumerate(("nested", "validation one origin")):
            a = ax[i, j]
            g0 = f[(f["axis"] == axis) & (f["kind"] == kind)]
            if not len(g0):
                continue
            plot_observed(a, fd, start=g0["Date"].min() - pd.DateOffset(months=1), end=g0["Date"].max())
            col = "nested_rmse" if kind == "nested" else "validation_rmse_one_origin"
            for sg in sig:
                g = g0[g0["sigma"] == sg]
                for n_, (_, s_) in enumerate(_segments(g)):
                    a.plot(s_["Date"], s_["mu"], color=cols[sg], lw=2.2 if t.loc[sg, "reference"] else 1.3,
                           label=f"{sg:g} {unit} (RMSE {t.loc[sg, col]:.1f})" if n_ == 0 else None)
            if kind != "nested":
                shade_validation(a, fd)
            cap_axis(a, g0["y"].max())
            a.set(ylabel="monthly cases", title=f"({next(letters)}) {axis} lags: "
                  + ("nested forecasts (window fixed, other settings re-chosen in each outer fold)" if kind == "nested"
                     else "validation, one forecast from the end of training"))
            a.title.set_fontsize(9)
            a.legend(frameon=False, fontsize=7, ncol=2, loc="upper left" if kind == "nested" else "upper right")
    fig.suptitle("Forecasts with each memory window (thick line: the window chosen on this axis)", fontsize=10,
                 fontweight="bold")
    return fig, dict(window_check=w, forecasts=f)


FIGURES = [dd01_method_validation, dd02_claims_budget, dd03_nulls, dd04_kernel_bands, dd05_trajectory, dd06_full_record,
           dd07_weather_unknown, dd08_nested_procedure, dd09_forecast_diagnostics, dd10_bio_kernel, dd11_ladder,
           dd12_kernel_order, dd13_memory_window, dd14_memory_window_forecasts]
NEEDS = {"dd01_method_validation": "ddsindy_recovery_example", "dd02_claims_budget": "ddsindy_planted_summary",
         "dd03_nulls": "ddsindy_nulls_summary", "dd07_weather_unknown": "ddsindy_weather_skill",
         "dd10_bio_kernel": "bio_delays", "dd12_kernel_order": "ddsindy_kernel_order",
         "dd13_memory_window": "ddsindy_window_check", "dd14_memory_window_forecasts": "ddsindy_window_forecasts"}
