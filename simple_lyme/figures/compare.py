"""The comparison figures (comparison_*), DD-SINDy against the DLM and the simple
forecasts, drawn from results/figure_data/."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ACC, ACC2, ACC3, ACC4, GREY, INK, cap_axis, plot_observed, rmse, shade_history, shade_validation

DLM = "DLM"


def _seg(ax, t, **kw):
    """Draw a series with breaks where months are missing."""
    label = kw.pop("label", None)
    for k, g in t.groupby((t["Date"].diff() > pd.Timedelta(days=40)).cumsum()):
        ax.plot(g["Date"], g["mu"], label=label if k == 0 else None, **kw)


def comparison_ddsindy_all_candidates(fd):
    c = fd.get("ddsindy_candidates").sort_values("cv_rmse")
    T = fd.get("ddsindy_trajectories")
    ymax = fd.observed["cases"].max()
    cap = 1.3*ymax
    show = [fd.selected] + [m for m in c["model"] if m.startswith("M0")] + [m for m in c["model"] if m != fd.selected][:12]
    fig, ax = plt.subplots(figsize=(16, 8), constrained_layout=True)
    plot_observed(ax, fd)
    cmap = plt.get_cmap("gist_rainbow")
    off = []
    for i, (_, r_) in enumerate(c.iterrows()):
        m = r_["model"]
        colr = cmap(i/len(c))
        cvt, vr = T[(T["model"] == m) & (T["kind"] == "cv")], T[(T["model"] == m) & (T["kind"] == "val_rolling")]
        lw = 3 if m == fd.selected else 1
        lab = (f"{m}{' [selected]' if m == fd.selected else ''} (CV {r_['cv_rmse']:.1f}, validation {r_['val_rolling_rmse']:.1f})"
               if m in show else None)
        _seg(ax, cvt, color=colr, lw=lw, alpha=0.9)
        ax.plot(vr["Date"], vr["mu"], "--", color=colr, lw=lw, alpha=0.9, label=lab)
        peak = max(cvt["mu"].max(), vr["mu"].max())
        if peak > cap:
            off.append(f"{r_['code']} {peak:,.0f}")
    shade_validation(ax, fd)
    ax.set_ylim(-0.02*cap, cap)
    ax.set_ylabel("monthly cases")
    title = ("Every DD-SINDy candidate: solid = CV months (rolling origins), dashed = validation (rolling origins)\n"
             "y-axis cut at 1.3 x the largest observed month")
    if off:
        title += "; off scale: " + ", ".join(off[:8]) + (f" and {len(off) - 8} more" if len(off) > 8 else "")
    ax.set_title(title + f"\nlegend: the selected model, M0 and the 12 lowest CV RMSEs of {len(c)} candidates", fontsize=10)
    ax.legend(frameon=True, fontsize=7, ncol=2, loc="upper left")
    return fig, dict(candidates=c, trajectories=T[T["kind"].isin(["cv", "val_rolling"])])


def _dlnm_models(fd):
    D = fd.get("dlnm_trajectories")
    base = [("seasonal naive", "val_updated", "#1f77b4"), ("seasonal naive (recursive)", "val_one", "#aec7e8"),
            ("M0 (season only)", "val_one", GREY), (DLM, "val_one", ACC2), ("SARIMAX", "val_one", "#8C564B")]
    others = [(m, "val_one", None) for m in D["model"].unique() if m.startswith("DLM, ")]
    return D, base + others


def comparison_dlnm_all_models(fd):
    D, models = _dlnm_models(fd)
    fig, ax = plt.subplots(figsize=(16, 6), constrained_layout=True)
    plot_observed(ax, fd)
    pal = plt.get_cmap("tab20")
    for i, (m, vk, colr) in enumerate(models):
        colr = colr or pal(i % 20)
        cvt = D[(D["model"] == m) & (D["kind"] == "cv")]
        vt = D[(D["model"] == m) & (D["kind"] == vk)]
        if m == "seasonal naive (recursive)":
            cvt = cvt.iloc[0:0]
        lab = f"{m}{' [pre-declared]' if m == DLM else ''}"
        if len(cvt):
            lab += f" (CV RMSE {rmse(cvt['y'], cvt['mu']):.1f}"
            lab += f", validation {rmse(vt['y'], vt['mu']):.1f})" if len(vt) else ")"
        elif len(vt):
            lab += f" (validation {rmse(vt['y'], vt['mu']):.1f})"
        lw = 3 if m == DLM else 1.5
        _seg(ax, cvt, color=colr, lw=lw)
        ax.plot(vt["Date"], vt["mu"], "--", color=colr, lw=lw, label=lab)
    shade_validation(ax, fd)
    ax.set(ylabel="monthly cases",
           title="Every DLM-side model: solid = CV months (rolling origins), dashed = validation (one origin; "
                 "the seasonal naive updated monthly)")
    ax.legend(frameon=True, fontsize=7, ncol=3, loc="upper left")
    return fig, dict(trajectories=D)


def comparison_error_by_month(fd):
    dsf, dlf = fd.dd(fd.selected, "fit"), fd.dl(DLM, "fit")
    shared = set(dsf["Date"]) & set(dlf["Date"])
    dsf, dlf = dsf[dsf["Date"].isin(shared)], dlf[dlf["Date"].isin(shared)]
    dsv, dlv = fd.dd(fd.selected, "val_one"), fd.dl(DLM, "val_one")
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.4), constrained_layout=True, sharey=False)
    out = {}
    for a, (d1, d2, title) in zip(ax, ((dlf, dsf, f"Training: fit on all training months ({len(shared)} months)"),
                                       (dlv, dsv, f"Validation: one forecast from {fd.train_end:%b %Y} ({len(dsv)} months)"))):
        m1 = d1.assign(month=d1["Date"].dt.month).groupby("month")[["y", "mu"]].apply(lambda g: rmse(g["y"], g["mu"]))
        m2 = d2.assign(month=d2["Date"].dt.month).groupby("month")[["y", "mu"]].apply(lambda g: rmse(g["y"], g["mu"]))
        x = np.arange(1, 13)
        a.bar(x - 0.2, m1.reindex(x), 0.4, color=ACC, label="DLM")
        a.bar(x + 0.2, m2.reindex(x), 0.4, color=ACC2, label=f"DD-SINDy {fd.selected_code}")
        a.set(xticks=x, xlabel="month", title=title + f"\nDLM {fd.info['dlnm_exposure']} vs DD-SINDy {fd.selected_code}")
        a.title.set_fontsize(9)
        out[title[:12]] = pd.DataFrame(dict(month=x, dlnm=m1.reindex(x).to_numpy(), ddsindy=m2.reindex(x).to_numpy()))
    ax[0].set_ylabel("RMSE (cases)")
    ax[0].legend(frameon=False)
    return fig, out


def comparison_holdout_rmse(fd):
    T, D = fd.get("ddsindy_trajectories"), fd.get("dlnm_trajectories")
    bio = fd.get("bio_forecasts") if fd.has("bio_forecasts") else None

    def r(t):
        return rmse(t["y"], t["mu"])
    upd = [(f"DD-SINDy {fd.selected_code}, rolling 6-month origins", r(T[(T["model"] == fd.selected) & (T["kind"] == "val_rolling")]), ACC2),
           ("seasonal naive (updated monthly)", r(D[(D["model"] == "seasonal naive") & (D["kind"] == "val_updated")]), GREY)]
    one = [(f"DD-SINDy {fd.selected_code}, one 42-month recursion", r(T[(T["model"] == fd.selected) & (T["kind"] == "val_one")]), ACC2)]
    for m, colr in (("SARIMAX", ACC), ("seasonal naive (recursive)", GREY), ("M0 (season only)", GREY), (DLM, ACC)):
        t = D[(D["model"] == m) & (D["kind"] == "val_one")]
        if len(t):
            one.append((m if m != DLM else f"DLM {fd.info['dlnm_exposure']}", r(t), colr))
    if bio is not None:
        b1 = bio[(bio["arm"] == "ticks") & (bio["kind"] == "val_one")]
        b2 = bio[(bio["arm"] == "ticks") & (bio["kind"] == "val_rolling")]
        one.append(("biological kernel, one origin", r(b1), ACC3))
        upd.append(("biological kernel, rolling origins", r(b2), ACC3))
    one = sorted(one, key=lambda v: v[1])
    upd = sorted(upd, key=lambda v: v[1])
    fig, ax = plt.subplots(2, 1, figsize=(11, 7.5), gridspec_kw=dict(height_ratios=[len(upd), len(one)]),
                           constrained_layout=True)
    xmax = 1.15*max(v[1] for v in one + upd)
    for a, vals, title in ((ax[0], upd, "updated with observed counts (rolling 6-month origins)"),
                           (ax[1], one, f"one origin ({fd.train_end:%b %Y}), no updating")):
        names = [v[0] for v in vals][::-1]
        a.barh(names, [v[1] for v in vals][::-1], color=[v[2] for v in vals][::-1])
        for i, v in enumerate([v[1] for v in vals][::-1]):
            a.text(v, i, f" {v:.1f}", va="center", fontsize=8)
        a.set(xlim=(0, xmax), title=title)
        a.title.set_fontsize(9)
        a.title.set_horizontalalignment("left")
    ax[1].set_xlabel(f"RMSE (cases), {fd.val_start:%b %Y} - {fd.last_month:%b %Y} ({fd.info['validation_months']} months)")
    fig.suptitle("Validation RMSE by forecast protocol (orange DD-SINDy, blue DLM side, grey baselines, green biological kernel)",
                 fontsize=10)
    return fig, dict(updated=pd.DataFrame(upd, columns=["forecast", "rmse", "colour"]),
                     one_origin=pd.DataFrame(one, columns=["forecast", "rmse", "colour"]))


def comparison_nested_procedure(fd):
    n, ch = fd.get("ddsindy_nested"), fd.get("ddsindy_nested_choices")
    dn = fd.dl(DLM, "cv").set_index("Date").reindex(n["Date"])["mu"].to_numpy()
    ct = fd.get("comparison_tables")
    row = ct[(ct["table"] == "nested_months") & (ct["forecast"].str.startswith("DLM"))]
    fig, ax = plt.subplots(2, 1, figsize=(13, 8.2), gridspec_kw=dict(height_ratios=[2.2, 1]), constrained_layout=True)
    for i, (fold, g) in enumerate(n.groupby("fold")):
        if i % 2 == 1:
            ax[0].axvspan(g["Date"].min() - pd.Timedelta(days=15), g["Date"].max() + pd.Timedelta(days=15), color="#f7efe8", lw=0)
    ax[0].plot(n["Date"], n["observed"], "k.-", lw=1, ms=4, label="observed")
    ax[0].plot(n["Date"], n["ddsindy"], color=ACC2, lw=2.4, label=f"DD-SINDy nested procedure (RMSE {rmse(n['observed'], n['ddsindy']):.1f})")
    ax[0].plot(n["Date"], n["m0"], "--", color=GREY, lw=1.8, label=f"DD-SINDy nested M0, no memory (RMSE {rmse(n['observed'], n['m0']):.1f})")
    ax[0].plot(n["Date"], dn, color=ACC, lw=2.2, label=f"DLM (CV forecasts, RMSE {rmse(n['observed'], dn):.1f} on the same months)")
    sub = ""
    if len(row):
        r_ = row.iloc[0]
        sub = (f"\nDD-SINDy vs DLM on the {len(n)} shared months: {r_['skill']:+.1f}% [{r_['ci_low']:+.1f}, {r_['ci_high']:+.1f}], "
               f"DM p = {r_['dm_p']:.2f}")
    ax[0].set(ylabel="monthly cases", title="Nested procedures: DD-SINDy's whole choice redone inside every outer fold; "
              "the DLM chooses nothing, so its CV forecasts are already nested" + sub)
    ax[0].title.set_fontsize(9.5)
    ax[0].legend(frameon=True, fontsize=8, loc="upper left")
    blocks = []
    for (fold, g), (_, c_) in zip(n.groupby("fold"), ch.iterrows()):
        d = pd.Series(dn, index=n["Date"]).loc[g["Date"]]
        blocks.append(dict(block=c_["block"], code=c_["code"], ddsindy=rmse(g["observed"], g["ddsindy"]),
                           m0=rmse(g["observed"], g["m0"]), dlnm=rmse(g["observed"], d), share=c_["share_of_squared_error"]))
    b = pd.DataFrame(blocks)
    x = np.arange(len(b))
    ax[1].bar(x - 0.27, b["ddsindy"], 0.27, color=ACC2, label="DD-SINDy nested")
    ax[1].bar(x, b["m0"], 0.27, color=GREY, label="DD-SINDy nested M0")
    ax[1].bar(x + 0.27, b["dlnm"], 0.27, color=ACC, label="DLM")
    for xi, s in zip(x, b["share"]):
        ax[1].text(xi - 0.27, 1, f"{s:.0%}", ha="center", va="bottom", fontsize=7.5, color="white")
    ax[1].set(xticks=x, ylabel="RMSE (cases)", title="RMSE by outer block (% = share of DD-SINDy's squared error)")
    ax[1].set_xticklabels([f"{r_['block']}\n{r_['code']}" for _, r_ in b.iterrows()], fontsize=7)
    ax[1].legend(frameon=False)
    return fig, dict(nested=n.assign(dlnm=dn), blocks=b)


def comparison_simple_train_valid(fd):
    dsf, dsv = fd.dd(fd.selected, "fit"), fd.dd(fd.selected, "val_one")
    dlf, dlv = fd.dl(DLM, "fit"), fd.dl(DLM, "val_one")
    fig, ax = plt.subplots(figsize=(15, 5), constrained_layout=True)
    plot_observed(ax, fd)
    ax.plot(dsf["Date"], dsf["mu"], color=ACC2, lw=1.8,
            label=f"DD-SINDy {fd.selected_code}: fit on all training months (RMSE {rmse(dsf['y'], dsf['mu']):.1f})")
    ax.plot(dsv["Date"], dsv["mu"], "--", color=ACC2, lw=2.4,
            label=f"DD-SINDy {fd.selected_code}: one forecast from {fd.train_end:%b %Y} (RMSE {rmse(dsv['y'], dsv['mu']):.1f})")
    ax.plot(dlf["Date"], dlf["mu"], color=ACC, lw=1.8,
            label=f"DLM {fd.info['dlnm_exposure']}: fit on all training months (RMSE {rmse(dlf['y'], dlf['mu']):.1f})")
    ax.plot(dlv["Date"], dlv["mu"], "--", color=ACC, lw=2.4,
            label=f"DLM {fd.info['dlnm_exposure']}: one forecast (RMSE {rmse(dlv['y'], dlv['mu']):.1f})")
    shade_validation(ax, fd)
    ax.set(ylabel="monthly cases", title=f"Training {fd.observed['Date'].min():%b %Y} - {fd.train_end:%b %Y} (fit on all "
           f"training months) and validation {fd.val_start:%b %Y} - {fd.last_month:%b %Y} (one forecast, no updating)")
    ax.legend(frameon=True, fontsize=7.5, ncol=2, loc="upper left")
    return fig, dict(ddsindy_fit=dsf, ddsindy_validation=dsv, dlnm_fit=dlf, dlnm_validation=dlv)


def comparison_trajectories(fd):
    fig, ax = plt.subplots(2, 1, figsize=(16, 11), constrained_layout=True)
    D = fd.get("dlnm_trajectories")
    a = ax[0]
    plot_observed(a, fd)
    shade_history(a, fd, "history only for DD-SINDy:\nits memory window reads earlier counts")
    for m, kind, colr, style, lab in ((fd.selected, "fit", ACC2, "-", f"DD-SINDy {fd.selected_code}: fit on all training months"),
                                      (fd.selected, "val_one", ACC2, "--", f"DD-SINDy {fd.selected_code}: one forecast"),):
        t = fd.dd(m, kind)
        a.plot(t["Date"], t["mu"], style, color=colr, lw=2, label=f"{lab} (RMSE {rmse(t['y'], t['mu']):.1f})")
    for m, kind, colr, style, lab in ((DLM, "fit", ACC, "-", "DLM: fit on all training months"),
                                      (DLM, "val_one", ACC, "--", "DLM: one forecast"),
                                      ("SARIMAX", "val_one", ACC4, "--", "SARIMAX: one forecast")):
        t = D[(D["model"] == m) & (D["kind"] == kind)]
        if len(t):
            a.plot(t["Date"], t["mu"], style, color=colr, lw=2, label=f"{lab} (RMSE {rmse(t['y'], t['mu']):.1f})")
    shade_validation(a, fd)
    cap_axis(a, fd.observed["cases"].max(), 1.15)
    a.set(ylabel="monthly cases", title=f"(a) Fitted on all training months, then ONE forecast from {fd.train_end:%b %Y} "
          "for every validation month (same rule for every method)")
    a.legend(frameon=True, fontsize=7.5, ncol=2, loc="upper left")
    b = ax[1]
    plot_observed(b, fd)
    b.axvspan(fd.observed["Date"].min(), fd.cv_start - pd.Timedelta(days=15), color="#eeeeee", lw=0, zorder=0)
    b.text(0.01, 0.6, f"no forecasts before {fd.cv_start:%b %Y}:\nthe first origin needs\nenough fitted months",
           transform=b.transAxes, fontsize=7.5, color="#555555", va="top")
    t = fd.dd(fd.selected, "cv")
    _seg(b, t, color=ACC2, lw=2, label=f"DD-SINDy {fd.selected_code}: rolling-origin CV (RMSE {rmse(t['y'], t['mu']):.1f})")
    t = fd.dd(fd.selected, "val_rolling")
    b.plot(t["Date"], t["mu"], color=ACC2, lw=3, label=f"DD-SINDy {fd.selected_code}: validation, rolling origins (RMSE {rmse(t['y'], t['mu']):.1f})")
    for m, colr in ((DLM, ACC), ("SARIMAX", ACC4)):
        t = D[(D["model"] == m) & (D["kind"] == "cv")]
        if len(t):
            _seg(b, t, color=colr, lw=1.8, label=f"{m}: rolling-origin CV (RMSE {rmse(t['y'], t['mu']):.1f})")
    t = D[(D["model"] == DLM) & (D["kind"] == "val_one")]
    b.plot(t["Date"], t["mu"], color=ACC, lw=3, label=f"DLM: validation (no case input, any origin gives this; RMSE {rmse(t['y'], t['mu']):.1f})")
    shade_validation(b, fd)
    cap_axis(b, fd.observed["cases"].max(), 1.15)
    b.set(ylabel="monthly cases", title="(b) Rolling-origin forecasts: every month predicted by a model fitted only on "
          "earlier months (the selected models refitted on the folds that selected them - not selection-aware)")
    b.legend(frameon=True, fontsize=7.5, ncol=2, loc="upper left")
    T = fd.get("ddsindy_trajectories")
    return fig, dict(ddsindy=T[T["model"] == fd.selected], dlnm=D)


def ms_fig1_validation_forecasts(fd):
    """ms_fig1: the validation months, one forecast from the end of training (a figure of the paper)."""
    o = fd.observed
    o = o[o["Date"] >= fd.val_start]
    dd, dl, sx = fd.dd(fd.selected, "val_one"), fd.dl(DLM, "val_one"), fd.dl("SARIMAX", "val_one")
    fig, ax = plt.subplots(figsize=(7.2, 3.0), constrained_layout=True)
    pro = o[o["provenance"] == "provisional"]
    if len(pro):
        ax.axvspan(pro["Date"].min() - pd.Timedelta(days=15), pro["Date"].max() + pd.Timedelta(days=15), color="#ececec", lw=0)
        ax.text(pro["Date"].min(), 0.97, " provisional", transform=ax.get_xaxis_transform(), va="top", fontsize=7, color="#555555")
    ax.plot(dl["Date"], dl["mu"], "--", color=GREY, lw=1.2, label=f"DLM, {fd.info['dlnm_exposure'].replace('_', ' ')}")
    if len(sx):
        ax.plot(sx["Date"], sx["mu"], color="#8a8a8a", lw=1.2, label="SARIMAX + exposure")
    ax.plot(o["Date"], o["cases"], "k.-", lw=1.4, ms=4, label="observed")
    ax.plot(dd["Date"], dd["mu"], color="#2a78d6", lw=2, label=f"DD-SINDy {fd.selected_code}")
    e = (dd["y"] - dd["mu"]).to_numpy()
    i = int(np.argmax(np.abs(e)))
    r_ = dd.iloc[i]
    ax.annotate(f"{abs(e[i]):.0f}\n{'short' if e[i] > 0 else 'over'}", xy=(r_["Date"], r_["mu"]), xytext=(r_["Date"] + pd.Timedelta(days=25), (r_["y"] + r_["mu"])/2),
                fontsize=7, arrowprops=dict(arrowstyle="-", lw=0.6))
    ax.set(ylabel="cases per month")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper left")
    return fig, dict(observed=o, ddsindy=dd, dlnm=dl, sarimax=sx)


def ms_fig2_validation_rmse(fd):
    """ms_fig2: validation RMSE, DD-SINDy highlighted, grouped by protocol (a figure of the paper)."""
    T, D = fd.get("ddsindy_trajectories"), fd.get("dlnm_trajectories")

    def r(t):
        return rmse(t["y"], t["mu"])
    one = [(f"DD-SINDy {fd.selected_code}", r(T[(T["model"] == fd.selected) & (T["kind"] == "val_one")]), True)]
    for m, lab in (("SARIMAX", "SARIMAX + exposure"), ("seasonal naive (recursive)", "Seasonal naive, recursive"),
                   ("M0 (season only)", "M0, no memory"), (DLM, f"DLM, {fd.info['dlnm_exposure'].replace('_', ' ')}")):
        t = D[(D["model"] == m) & (D["kind"] == "val_one")]
        if len(t):
            one.append((lab, r(t), False))
    one.sort(key=lambda v: v[1])
    upd = sorted([(f"DD-SINDy {fd.selected_code}, rolling 6-month origins", r(T[(T["model"] == fd.selected) & (T["kind"] == "val_rolling")]), True),
                  ("Seasonal naive, updated", r(D[(D["model"] == "seasonal naive") & (D["kind"] == "val_updated")]), False)],
                 key=lambda v: v[1])
    rows = [("One forecast from the end of training", None, None)] + one + [("", None, None), ("Updated with observed counts", None, None)] + upd
    fig, ax = plt.subplots(figsize=(7.5, 0.26*len(rows) + 0.6), constrained_layout=True)
    y = np.arange(len(rows))[::-1]
    for yi, (lab, v, hi) in zip(y, rows):
        if v is None:
            ax.text(-0.01, yi, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                    fontweight="bold")
            continue
        ax.barh(yi, v, 0.66, color="#2a78d6" if hi else "#a8a7a2")
        ax.text(v, yi, f"  {v:.1f}", va="center", fontsize=7)
        ax.text(-0.01, yi, lab, transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=7.5,
                fontweight="bold" if hi else "normal", color=INK if hi else "#555555")
    ax.set_yticks([])
    ax.set_xlabel(f"RMSE, cases per month ({fd.info['validation_months']} validation months)")
    ax.spines["left"].set_visible(False)
    ax.grid(axis="y", visible=False)
    return fig, dict(rmse=pd.DataFrame([r_ for r_ in rows if r_[1] is not None], columns=["forecast", "rmse", "ddsindy"]))


FIGURES = [comparison_ddsindy_all_candidates, comparison_dlnm_all_models, comparison_error_by_month,
           comparison_holdout_rmse, comparison_nested_procedure, comparison_simple_train_valid, comparison_trajectories,
           ms_fig1_validation_forecasts, ms_fig2_validation_rmse]
