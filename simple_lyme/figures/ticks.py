"""The tick-model figures: the simulated tick series, the tick parameters estimated through DD-SINDy,
and the identifiability screen, drawn from results/figure_data/."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .common import ACC, ACC2, ACC3, ACC4, GREY, INK, rmse, shade_validation

from ..tick_parameters import CATALOGUE

LABELS = {n: f"{n}  {m}" for n, m in zip(CATALOGUE["parameter"], CATALOGUE["meaning"])}


def _share_by_month(t, col):
    g = t.assign(month=t["Date"].dt.month).groupby("month")[col].mean()
    return g/g.sum()


def simulated_ticks(fd):
    t = fd.get("ticks_monthly")
    p = t[t["params"] == "published"]
    p = p[p["Date"] <= fd.last_month + pd.DateOffset(months=3)]
    fig, ax = plt.subplots(2, 3, figsize=(16, 8), constrained_layout=True)
    ax[0, 0].plot(p["Date"], p["questing_nymphs"], color=ACC, label="questing nymphs")
    ax[0, 0].plot(p["Date"], p["infected_nymphs"], color=ACC2, label="infected questing nymphs")
    ax[0, 0].set_title("Simulated monthly density, nymphs (arbitrary units)")
    ax[0, 0].legend(frameon=False)
    ax[0, 1].plot(p["Date"], p["nymph_infection"], color=ACC2, label="nymphs")
    ax[0, 1].plot(p["Date"], p["adult_infection"], color=ACC4, label="adults")
    ax[0, 1].set_title("Infection prevalence of questing ticks")
    ax[0, 1].legend(frameon=False)
    ax[0, 2].plot(p["Date"], p["infected_mice"], color=ACC3)
    ax[0, 2].set_title("Infected fraction of mice")
    ax[1, 0].plot(p["Date"], p["questing_adults"], color=ACC, label="questing adults")
    ax[1, 0].plot(p["Date"], p["infected_adults"], color=ACC4, label="infected questing adults")
    ax[1, 0].set_title("Simulated monthly density, adults (arbitrary units)")
    ax[1, 0].legend(frameon=False)
    for a, col, lab, colr in ((ax[1, 1], "active_infected_nymphs", "nymphs (driver Nq)", ACC2),
                              (ax[1, 2], "active_infected_adults", "adults (driver Na)", ACC4)):
        s = _share_by_month(p, col)
        a.bar(s.index, s.to_numpy(), color=colr)
        a.set(xticks=range(1, 13), xlabel="calendar month", title=f"Share of active infected {lab} by month")
    fig.suptitle("Wu et al. (2013) tick model driven by the Ontario temperature record (published parameters)", fontsize=11)
    return fig, dict(monthly=p)


def tick_calibration(fd):
    tc, hist = fd.get("tick_calibration"), (fd.get("tick_calibration_history") if fd.has("tick_calibration_history") else None)
    fc, tm = fd.get("tick_calibration_forecasts"), fd.get("ticks_monthly")
    model = fc["model"].iloc[0]
    fig, ax = plt.subplots(2, 2, figsize=(15, 9.5), constrained_layout=True)
    a = ax[0, 0]
    y = np.arange(len(tc))[::-1]
    for yi, (_, r_) in zip(y, tc.iterrows()):
        a.plot([0, 1], [yi, yi], color="#cccccc", lw=6, solid_capstyle="round", zorder=1)
        a.plot(r_["u_published"], yi, "D", color=GREY, ms=9, zorder=3, label="published" if yi == y[0] else None)
        a.plot(r_["u_estimate"], yi, "o", color=ACC2, ms=10, zorder=4, mec="#b00000" if r_["at_bound"] else ACC2,
               mew=2.5 if r_["at_bound"] else 1, label="estimate through DD-SINDy" if yi == y[0] else None)
        fmt = (lambda v: f"{v:.0f}") if r_["parameter"] == "diapause_doy" else (lambda v: f"{v:.4g}")
        a.text(-0.02, yi + 0.22, f"{fmt(r_['lower'])}", ha="left", fontsize=7, color="#777777")
        a.text(1.02, yi + 0.22, f"{fmt(r_['upper'])}", ha="right", fontsize=7, color="#777777")
        a.text(r_["u_estimate"], yi - 0.32, f"{fmt(r_['estimate'])}" + ("  (on a bound)" if r_["at_bound"] else ""),
               ha="center", fontsize=7.5, color=ACC2)
    a.set(yticks=y, xlim=(-0.05, 1.05), ylim=(-0.8, len(tc) - 0.4), xlabel="position in the search range (log scale for rates)",
          title=f"(a) {len(tc)} tick parameter{'s' if len(tc) > 1 else ''}, calibrated through {model}")
    a.set_yticklabels([LABELS.get(p_, p_) for p_ in tc["parameter"]], fontsize=8)
    a.legend(frameon=False, loc="lower right", fontsize=8)
    b = ax[0, 1]
    pub = fc[(fc["params"] == "published") & (fc["kind"] == "cv")]
    if hist is not None and len(hist):
        b.plot(hist["iteration"], hist["best_cv_rmse"], "o-", color=ACC2, label="best CV RMSE of the swarm")
    b.axhline(rmse(pub["y"], pub["mu"]), color=GREY, ls="--", label=f"published parameters ({rmse(pub['y'], pub['mu']):.2f})")
    b.set(xlabel="swarm iteration", ylabel="CV RMSE (cases)", title="(b) Particle swarm on the CV RMSE "
          f"({fd.S.tick_particles} particles; the same folds chose the model: an optimised development score)")
    b.title.set_fontsize(9)
    b.legend(frameon=False)
    c = ax[1, 0]
    for params, ls in (("published", "-"), ("calibrated", "--")):
        t = tm[(tm["params"] == params) & (tm["Date"] <= fd.train_end)]
        if not len(t):
            continue
        for col, colr, lab in (("active_infected_nymphs", ACC2, "nymphs"), ("active_infected_adults", ACC4, "adults")):
            s = _share_by_month(t, col)
            c.plot(s.index, s.to_numpy(), ls, marker="o", ms=4, color=colr, lw=2, label=f"{lab}, {params}")
    c.set(xticks=range(1, 13), xlabel="calendar month", ylabel="share of the year's activity",
          title="(c) The tick season the drivers carry: published vs calibrated parameters")
    c.legend(frameon=False, fontsize=8)
    d = ax[1, 1]
    o = fd.observed
    o = o[o["Date"] >= pd.Timestamp("2016-07-01")]
    d.plot(o["Date"], o["cases"], "k.-", lw=1, ms=4, label="observed")
    for params, colr in (("published", GREY), ("calibrated", ACC2)):
        for kind, ls in (("cv", "-"), ("val_one", "--")):
            t = fc[(fc["params"] == params) & (fc["kind"] == kind)]
            for k, g in t.groupby((t["Date"].diff() > pd.Timedelta(days=40)).cumsum()):
                d.plot(g["Date"], g["mu"], ls, color=colr, lw=1.8,
                       label=f"{params}, {'CV' if kind == 'cv' else 'validation one origin'} (RMSE {rmse(t['y'], t['mu']):.1f})"
                       if k == 0 else None)
    shade_validation(d, fd)
    d.set(ylabel="monthly cases", title=f"(d) {model} with published vs calibrated tick parameters")
    d.legend(frameon=False, fontsize=7.5)
    fig.suptitle("Tick-model parameters estimated through DD-SINDy (reported only: the analysis keeps the published values)",
                 fontsize=11)
    return fig, dict(parameters=tc, history=hist, forecasts=fc)


def tick_identifiability(fd):
    t = fd.get("tick_identifiability")
    model = t["model"].iloc[0]
    CAP = 1e5
    hw = t["half_width_natural_steps"].to_numpy(float)
    noeff = ~np.isfinite(hw)
    t = t.assign(hw=np.where(noeff | (hw > CAP), CAP, hw), noeff=noeff, capped=(hw > CAP) & ~noeff)
    t = t.sort_values("hw", ascending=False).reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.4, 9.2), dpi=110)
    y = np.arange(len(t))
    ax.axvspan(1e-2, 1, color="#eaf2fc", zorder=0)
    ax.axvline(1, color="#2a78d6", lw=1, zorder=1)
    for i, r_ in t.iterrows():
        ax.plot([1e-2, r_["hw"]], [i, i], color="#e4e3df", lw=0.8, zorder=1)
        if r_["noeff"]:
            ax.text(CAP*1.3, i, "no effect", va="center", fontsize=6.5, color="#52514e")
        elif r_["capped"]:
            ax.text(CAP*1.3, i, "> 1e5", va="center", fontsize=6.5, color="#52514e")
    ident = t["hw"] < 1
    ax.scatter(t["hw"][~ident], y[~ident], s=26, color="#9a9893", zorder=3, linewidths=0, label="not identifiable alone")
    ax.scatter(t["hw"][ident], y[ident], s=34, color="#2a78d6", zorder=3, linewidths=0, label="identifiable alone")
    m = t["calibrated"].astype(bool)
    ax.scatter(t["hw"][m], y[m], s=90, facecolors="none", edgecolors="#eb6834", linewidths=1.6, zorder=4,
               label="calibrated through DD-SINDy")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{p}  {mn}" for p, mn in zip(t["parameter"], t["meaning"])], fontsize=6.3)
    ax.set_xscale("log")
    ax.set(xlim=(1e-2, 2e5), ylim=(-0.8, len(t) - 0.2), xlabel="95% interval half-width, natural steps (log scale)\n"
           "1 step = factor 2 (rates, coefficients, exponents); 10 days; 1 C")
    ax.grid(axis="y", visible=False)
    ax.text(0.85, 2.0, "identifiable\n(< 1 step)", ha="right", va="center", fontsize=7, color="#2a78d6")
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=3, frameon=False, fontsize=7)
    fig.suptitle(f"Which tick-model parameters can monthly cases inform through {model}?", x=0.02, ha="left", y=0.995,
                 fontsize=10, fontweight="bold")
    fig.text(0.02, 0.962, "Local Fisher information, one parameter at a time, after the model's own coefficients; "
             "training months.", fontsize=7, color="#52514e")
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    return fig, dict(identifiability=t)


GROUP_OF = {"D1_a": "development and diapause", "D1_b": "development and diapause", "D2_a": "development and diapause",
            "D2_b": "development and diapause", "D3_a": "development and diapause", "D3_b": "development and diapause",
            "D4_a": "development and diapause", "D4_b": "development and diapause", "diapause_doy": "development and diapause",
            "d3": "development and diapause", "m1": "mortality", "m2": "mortality", "m3": "mortality", "m4": "mortality",
            "m5_base": "mortality", "m6": "mortality", "m7": "mortality", "m8_base": "mortality", "m9": "mortality",
            "m10": "mortality", "m11_base": "mortality", "m12": "mortality", "dd_coef": "mortality",
            "d5": "feeding and host finding", "d8": "feeding and host finding", "d11": "feeding and host finding",
            "hf_imm_coef": "feeding and host finding", "hf_adult_coef": "feeding and host finding",
            "hf_exponent": "feeding and host finding", "p": "reproduction", "fec_c0": "reproduction", "fec_c1": "reproduction",
            "sex_fraction": "reproduction", "R": "hosts and transmission", "D": "hosts and transmission",
            "b_M": "hosts and transmission", "b_L": "hosts and transmission", "b_N": "hosts and transmission",
            "mouse_turnover": "hosts and transmission", "active_half_T": "questing activity", "adult_T_lo": "questing activity",
            "adult_T_hi": "questing activity"}
LABEL_SHORT = {"D4_b": "D4 exp.", "D4_a": "D4 coef.", "D3_b": "D3 exp.", "D3_a": "D3 coef.", "m7": "m7", "diapause_doy": "diapause"}
LABEL_OFFSET = {"D4_a": (3, -10), "D3_a": (3, -10), "diapause_doy": (3, 6)}


def ms_fig3_tick_identifiability(fd):
    """ms_fig3: the identifiability screen, one row per group of tick parameters (a figure of the paper)."""
    t = fd.get("tick_identifiability")
    groups = ["development and diapause", "mortality", "feeding and host finding", "reproduction", "hosts and transmission",
              "questing activity"]
    hw = np.where(np.isfinite(t["half_width_natural_steps"]), t["half_width_natural_steps"], 1e5).clip(max=1e5)
    t = t.assign(hw=hw, group=t["parameter"].map(GROUP_OF).fillna("other"))
    fig, ax = plt.subplots(figsize=(5.4, 3.3), constrained_layout=True)
    ax.axvspan(1e-2, 1, color="#eaf2fc", zorder=0)
    ax.axvline(1, color=INK, ls=":", lw=1)
    rng = np.random.default_rng(1)
    for gi, g in enumerate(groups):
        s = t[t["group"] == g]
        y = len(groups) - 1 - gi + rng.uniform(-0.18, 0.18, len(s))
        ident = s["hw"] < 1
        ax.scatter(s["hw"][~ident], y[~ident.to_numpy()], s=16, color="#b0afab", zorder=3, lw=0)
        ax.scatter(s["hw"][ident], y[ident.to_numpy()], s=22, color="#2a78d6", zorder=3, lw=0)
        cal = s["calibrated"].astype(bool).to_numpy()
        ax.scatter(s["hw"][cal], y[cal], s=60, facecolors="none", edgecolors=INK, lw=1, zorder=4)
        for (_, r_), yy in zip(s.iterrows(), y):
            if r_["parameter"] in LABEL_SHORT:
                ax.annotate(LABEL_SHORT[r_["parameter"]], (r_["hw"], yy), xytext=LABEL_OFFSET.get(r_["parameter"], (3, 5)),
                            textcoords="offset points", fontsize=6.5)
    ax.set_xscale("log")
    ax.set(xlim=(5e-2, 2e4), ylim=(-0.6, len(groups) - 0.4), yticks=range(len(groups)),
           xlabel="95% interval half-width, alone, natural steps (log)")
    ax.set_yticklabels(groups[::-1], fontsize=8)
    ax.text(0.5, 0.3, "within\none step", fontsize=7, color="#2a78d6", ha="center")
    ax.scatter([], [], s=60, facecolors="none", edgecolors=INK, label="calibrated through DD-SINDy")
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.grid(axis="y", visible=False)
    return fig, dict(identifiability=t)


def _short_model(m):
    m = str(m).replace("climate", "cl")
    return m.replace(" | degree-day", ", dd").replace(" | calendar", ", cal").replace("M0 (season only)", "M0")


def tick_joint_selection(fd, label="six"):
    """Tick parameters estimated jointly with the choice of the model (run_joint.py --free <label>), against
    the main analysis's sequential choice and its calibration afterwards: the candidates, what the swarm
    minimises, the nested comparison and the validation forecasts."""
    pre = f"ticks_joint_{label}_"
    cand, ap = fd.get(pre + "candidates"), fd.get(pre + "approaches")
    val = fd.get(pre + "validation")
    land = fd.get("ticks_joint_landscape") if fd.has("ticks_joint_landscape") else None
    steps = fd.get("ticks_joint_steps") if fd.has("ticks_joint_steps") else None
    nest = fd.get(pre + "nested") if fd.has(pre + "nested") else None
    colours = {"sequential (published ticks)": ACC, "select, then calibrate": ACC4, "joint": ACC2}
    fig = plt.figure(figsize=(17, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3)
    # (a) the best candidates: CV RMSE with published ticks and at their own estimates
    a = fig.add_subplot(gs[0, 0])
    top = cand.sort_values("cv_rmse").head(15).iloc[::-1].reset_index(drop=True)
    for i, r_ in top.iterrows():
        a.plot([r_["cv_rmse_published"], r_["cv_rmse"]], [i, i], color="#cccccc", lw=2, zorder=1)
        a.plot(r_["cv_rmse_published"], i, "D", color=GREY, ms=6, zorder=2)
        if r_["stage"] == "swarm and grid":
            a.plot(r_["cv_rmse"], i, "o", color=ACC2, ms=7, zorder=3)
    a.plot([], [], "D", color=GREY, ms=6, label="published ticks")
    a.plot([], [], "o", color=ACC2, ms=7, label="tick parameters estimated with the model")
    a.set_yticks(range(len(top)))
    a.set_yticklabels([_short_model(m) + (" (chosen)" if bool(s_) else "") for m, s_ in zip(top["model"], top["selected"])],
                      fontsize=7.5)
    for lab, s_ in zip(a.get_yticklabels(), top["selected"]):
        if bool(s_):
            lab.set_fontweight("bold")
    a.set(xlabel="CV RMSE, development (cases per month)", title=f"(a) The 15 best candidates, joint choice ({label})")
    a.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.04), ncol=2)
    # (b) the CV landscape over two tick parameters for the main analysis's selected model
    b = fig.add_subplot(gs[0, 1])
    if land is not None:
        n1, n2 = land["parameter_1"].iloc[0], land["parameter_2"].iloc[0]
        u1, u2 = np.sort(land["u_1"].unique()), np.sort(land["u_2"].unique())
        Z = land.pivot_table(index="u_2", columns="u_1", values="cv_rmse").to_numpy()
        hi = float(np.nanpercentile(Z, 98))
        im = b.pcolormesh(u1, u2, np.minimum(Z, hi), cmap="viridis_r", shading="nearest")
        fig.colorbar(im, ax=b, shrink=0.85, label="CV RMSE (cases per month)")
        v1 = land.groupby("u_1")["value_1"].first()
        v2 = land.groupby("u_2")["value_2"].first()
        k1, k2 = np.linspace(0, len(u1) - 1, 5).astype(int), np.linspace(0, len(u2) - 1, 5).astype(int)
        b.set_xticks(u1[k1])
        b.set_xticklabels([f"{v1.iloc[k]:.4g}" for k in k1], fontsize=7)
        b.set_yticks(u2[k2])
        b.set_yticklabels([f"{v2.iloc[k]:.3g}" for k in k2], fontsize=7)
        if fd.has("tick_calibration"):
            tc = fd.get("tick_calibration").set_index("parameter")
            if n1 in tc.index and n2 in tc.index:
                b.plot(tc.loc[n1, "u_published"], tc.loc[n2, "u_published"], "D", color="white", mec=INK, ms=8,
                       label="published")
                b.plot(tc.loc[n1, "u_estimate"], tc.loc[n2, "u_estimate"], "*", color="white", mec=INK, ms=13,
                       label="calibrated after the choice")
                b.legend(frameon=True, fontsize=7, loc="upper right")
        b.set(xlabel=n1, ylabel=n2, title="(b) What the swarm minimises: CV RMSE of the selected model")
        b.grid(False)
    # (c) small steps of one parameter: the score (and, dashed, the simulated adult driver)
    c = fig.add_subplot(gs[0, 2])
    if steps is not None:
        c2 = c.twinx()
        pal = [ACC, ACC2, ACC3, ACC4, GREY, INK]
        for name, colr in zip(steps["parameter"].unique(), pal):
            t = steps[(steps["parameter"] == name) & (steps["step"] > 0)]
            c.plot(t["step"]*100, t["cv_rmse"], "-o", color=colr, ms=3.5, lw=1.3, label=f"{name}: CV RMSE")
            if name == "D4_a" and "Na_daily_corr" in t:               # D3_a leaves it at 1
                c2.plot(t["step"]*100, t["Na_daily_corr"], "--", color=colr, lw=1.1,
                        label=f"{name}: correlation of the adult driver")
        c.axhline(float(steps["cv_rmse"].iloc[0]), color=GREY, lw=0.8, ls=":")
        c.set_xscale("log")
        c.set(xlabel="step (% of the published value, log scale)", ylabel="CV RMSE",
              title="(c) A small step of one parameter changes the score")
        c2.set_ylabel("correlation of the daily driver with the published one")
        # the curves in the lower 55% of both axes, the legend above them
        cv_ = steps["cv_rmse"].to_numpy(float)
        lo_ = np.nanmin(cv_) - 0.1*(np.nanmax(cv_) - np.nanmin(cv_))
        c.set_ylim(lo_, lo_ + (np.nanmax(cv_) - lo_)/0.55)
        c2.set_ylim(-0.05, 1.05/0.55 - 0.05)
        c2.set_yticks(np.linspace(0, 1, 6))
        h1, l1 = c.get_legend_handles_labels()
        h2, l2 = c2.get_legend_handles_labels()
        c.legend(h1 + h2, l1 + l2, frameon=False, fontsize=6.3, loc="upper left")
    # (d) nested comparison by outer fold
    d = fig.add_subplot(gs[1, 0])
    if nest is not None:
        x = np.arange(len(nest))
        cols_ = [("rmse_sequential", "sequential (published ticks)"), ("rmse_select_then_calibrate", "select, then calibrate"),
                 ("rmse_joint", "joint")]
        for j, (col, lab_) in enumerate(cols_):
            if col in nest:
                d.bar(x + (j - 1)*0.27, nest[col], 0.27, color=colours[lab_], label=lab_)
        d.set_xticks(x)
        d.set_xticklabels([f"{b_.split(' - ')[0]}: {_short_model(m)}" for b_, m in zip(nest["block"], nest["joint_model"])],
                          fontsize=6.3, rotation=90)
        top_ = np.nanmax(nest[[c_ for c_, _ in cols_ if c_ in nest]].to_numpy(float))
        d.set_ylim(0, top_/0.72)                                          # the bars below the legend
        d.set(ylabel="RMSE of the outer block", title="(d) Nested comparison (labels: model chosen jointly)")
        d.legend(frameon=False, fontsize=7, loc="upper left")
    else:
        d.text(0.5, 0.5, "nested comparison not run yet\n(run_joint.py --part nested)", ha="center", va="center",
               transform=d.transAxes, fontsize=9, color=GREY)
        d.set_axis_off()
    # (e) validation forecasts from one origin
    e = fig.add_subplot(gs[1, 1:])
    one = val[val["kind"] == "one origin"]
    obs = one.drop_duplicates("Date")
    e.plot(obs["Date"], obs["observed"], "o", color=INK, ms=3.5, label="observed")
    for name, t in one.groupby("approach", sort=False):
        r_ = ap.set_index("approach").loc[name]
        e.plot(t["Date"], t["mu"], color=colours.get(name, GREY), lw=1.8,
               label=f"{name}: {_short_model(r_['model'])} (validation RMSE {r_['validation_rmse_one_origin']:.1f})")
    e.set(ylabel="cases per month", title="(e) Validation forecasts from one origin")
    e.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle(f"Tick-model parameters estimated jointly with the choice of the DD-SINDy model ({label})", fontsize=11)
    return fig, dict(candidates=cand, approaches=ap, validation=val, landscape=land, steps=steps, nested=nest)


FIGURES = [simulated_ticks, tick_calibration, tick_identifiability, ms_fig3_tick_identifiability]
NEEDS = {"tick_calibration": "tick_calibration", "tick_identifiability": "tick_identifiability",
         "ms_fig3_tick_identifiability": "tick_identifiability"}
# tick_joint_selection(fd, label) is drawn by run_joint.py, once for every set of parameters (--free)
