"""Checks of the selected DD-SINDy model.

axis_comparison   physiological time (RQ2): the selected mechanisms on calendar lags against the
                  same mechanisms on degree-day lags, each with its own best settings, paired on
                  the same CV months.
null_test         negative control: the selected model refitted with the weather and tick drivers
                  replaced by the same series with whole years shuffled.  The test is CONDITIONAL:
                  the incidence memory and, on the degree-day axis, the degree-day clock (the lag
                  axis itself) stay as observed, and the settings and the axis stay as selected.
                  If the real series are not better than the shuffled ones, the weather/tick
                  terms carry no year-specific information beyond chance.
kernel_bands      uncertainty of the kernels: refits on moving-block bootstrap resamples of the
                  training months (rho fixed), the share of refits that keep each driver (trivially
                  1 when lambda is 0 or tiny), the share of the lag range where the 95% band
                  includes zero, and the correlation of each kernel fitted on the first and the
                  second half of the months.
quadrature_check  the daily sums against the exact integral (library.py): how much each window is
                  over-integrated, and the selected model refitted with exact integration.
observed_targets  the selected model (same settings) fitted only to observed months: the
                  2009-2015 months rebuilt from annual totals stay as memory but are never fitted.
edge_check        CV RMSE one and two grid steps beyond every setting that sits on the edge of its
                  grid (descriptive: a wider grid would need the whole selection and nested CV again).
window_check      the memory window sigma (how far back the kernels reach): the selected mechanisms
                  with the window fixed at 3 ... 30 months (calendar) or 0.25 ... 2.5 years of warmth
                  (degree-day), the other settings re-searched, scored on the same fitted and CV
                  months: CV, nested (window fixed, other settings re-chosen in every outer fold),
                  validation, stability, kernels, and how far back each window reaches.
"""
import itertools
from dataclasses import replace

import numpy as np
import pandas as pd

from .compare import dm_test, rmse, skill_interval
from .data import DPM, Data, m0_alpha
from .library import nodes, window_coverage
from .model import Spec, cv, cv_rmse, design, fit, forecast, in_sample, kernels, stability
from .parallel import get_data, n_workers, pmap
from .search import edge_settings, spec_of


# ---- physiological time ------------------------------------------------------------------------
def axis_comparison(data, ladder, terms):
    """The same mechanisms on both lag axes (each at its best settings), paired on the CV months."""
    rows = ladder[ladder["terms"] == terms]
    if set(rows["axis"]) != {"calendar", "degree-day"}:
        return None
    cal = spec_of(rows[rows["axis"] == "calendar"].iloc[0])
    dd = spec_of(rows[rows["axis"] == "degree-day"].iloc[0])
    pc, pd_ = cv(data, cal), cv(data, dd)
    y = pc["y"].to_numpy()
    lo, hi = skill_interval(y, pd_["mu"], pc["mu"], data.S.ci_block, data.S.n_boot_ci, data.S.seed)
    return dict(mechanisms=terms, rmse_calendar=rmse(y, pc["mu"]), rmse_degree_day=rmse(y, pd_["mu"]),
                skill_degree_day_vs_calendar=100*(1 - rmse(y, pd_["mu"])/rmse(y, pc["mu"])),
                ci_low=lo, ci_high=hi, dm_p=dm_test(y, pd_["mu"], pc["mu"], data.S.horizon),
                months=len(y))


# ---- negative control -----------------------------------------------------------------------------
def year_shuffle(values, dates, perm_years, years):
    """Move whole calendar years of a daily series: year years[i] gets the days of perm_years[i]
    (matched by day of year).  Years not listed (the incomplete last year) stay in place."""
    dates = pd.DatetimeIndex(dates)
    yr, doy = dates.year.to_numpy(), dates.dayofyear.to_numpy()
    out = np.array(values, float, copy=True)
    for dst, src in zip(years, perm_years):
        m_dst, m_src = yr == dst, yr == src
        out[m_dst] = np.interp(doy[m_dst], doy[m_src], np.asarray(values, float)[m_src])
    return out


def _null_task(S, row, seeds):
    data = get_data(S)
    spec = spec_of(row)
    exo = [d for d in S.drivers_of(spec.terms) if d != "c"]
    base = {d: data.driver(d, spec.omega, spec.t_base) for d in exo}
    dates = data.daily["Date"]
    counts = dates.dt.year.value_counts()
    years = np.array(sorted(y for y, n in counts.items() if n >= 365))
    out = []
    for s in seeds:
        perm = np.random.default_rng(s).permutation(years)       # one permutation for every driver
        shuffled = {d: year_shuffle(x, dates, perm, years) for d, x in base.items()}
        out.append(cv_rmse(data.with_drivers(shuffled), spec))
    return out


def null_test(data, selected_row, n=None):
    """Year-shuffled weather and tick drivers: (observed CV RMSE, null CV RMSEs, one-sided p)."""
    S = data.S
    spec = spec_of(selected_row)
    if not [d for d in S.drivers_of(spec.terms) if d != "c"]:
        return None                                   # nothing but incidence memory: nothing to shuffle
    n = S.n_null if n is None else n
    seeds = [S.seed + 1000 + b for b in range(n)]
    k = max(1, min(n, 4*n_workers(S)))
    chunks = [seeds[i::k] for i in range(k)]
    row = dict(selected_row)
    null = np.concatenate([np.asarray(r, float) for r in
                           pmap(_null_task, [(S, row, c) for c in chunks], S, "nulls")])
    observed = cv_rmse(data, spec)
    p = (1 + np.sum(null <= observed))/(1 + len(null))
    return dict(observed_cv_rmse=observed, null=null, p_value=float(p),
                null_median=float(np.median(null)), null_5pct=float(np.percentile(null, 5)))


# ---- kernel uncertainty ---------------------------------------------------------------------------
def kernel_bands(data, selected_row, n_boot=None, seed=None):
    """Bootstrap bands of the kernels, the share of refits keeping each driver, split-half r."""
    S = data.S
    spec = spec_of(selected_row)
    if not spec.terms:
        return None
    des = design(data, spec)
    rows = data.fit_rows
    n, block = len(rows), S.boot_block
    n_boot = S.n_boot if n_boot is None else n_boot
    rng = np.random.default_rng(S.seed if seed is None else seed)
    base = kernels(data, fit(data, spec, rows, des=des), des)
    curves, kept = [], []
    for _ in range(n_boot):
        starts = rng.integers(0, n, int(np.ceil(n/block)))
        idx = np.concatenate([np.arange(s, s + block) % n for s in starts])[:n]   # circular blocks
        f = fit(data, spec, rows[idx], des=des)
        curves.append(kernels(data, f, des)["weight"].to_numpy())
        kept.append(f["kept"])
    curves = np.array(curves)
    bands = base.rename(columns={"weight": "fit"}).copy()
    bands["low95"] = np.percentile(curves, 2.5, axis=0)
    bands["median"] = np.percentile(curves, 50, axis=0)
    bands["high95"] = np.percentile(curves, 97.5, axis=0)
    drivers = list(des.drivers)
    inclusion = {d: float(np.mean([d in k for k in kept])) for d in drivers}
    zero = (bands["low95"] <= 0) & (bands["high95"] >= 0)
    zero_share = {d: float(zero[bands["driver"] == d].mean()) for d in drivers}
    half = n//2
    k1 = kernels(data, fit(data, spec, rows[:half], des=des), des)
    k2 = kernels(data, fit(data, spec, rows[half:], des=des), des)
    split_r = {}
    for d in drivers:
        a, b = k1.loc[k1["driver"] == d, "weight"].to_numpy(), k2.loc[k2["driver"] == d, "weight"].to_numpy()
        split_r[d] = float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else np.nan
    summary = pd.DataFrame(dict(driver=drivers, kept_in_final_fit=[d in base.loc[base["kept"], "driver"].unique()
                                                                   for d in drivers],
                                share_of_refits_keeping_it=[inclusion[d] for d in drivers],
                                share_of_lags_band_includes_0=[zero_share[d] for d in drivers],
                                split_half_correlation=[split_r[d] for d in drivers]))
    return bands, summary


# ---- the quadrature ---------------------------------------------------------------------------------
def quadrature_check(data, selected_row):
    """The daily sums against the exact integral, for the selected model.

    coverage   sum of a window's daily weights over the window's length, on the fitted months
               (1 = exact; above 1 where the degree-day sum counts its last day whole)
    refit      the model refitted with every day integrated exactly over its own stretch of the lag
               axis (Settings.quadrature = "exact"): CV and validation RMSE, and the largest change
               of each kernel relative to the kernel's range."""
    S = data.S
    spec = spec_of(selected_row)
    if not spec.terms:
        return None
    rows = data.fit_rows
    cov = []
    for d in S.drivers_of(spec.terms):
        c = window_coverage(data, spec.axis, spec.sigma, spec.t_base, d == "c")[0][rows]
        cov.append(dict(driver=d, axis=spec.axis, coverage_median=float(np.median(c)), coverage_max=float(c.max())))
    exact = Data(S.with_changes(quadrature="exact"), data.months, data.daily, data.ticks,
                 dict(data.tick_params), dict(data.overrides))
    val = data.validation_rows
    out, curves = {}, {}
    for name, dx in (("daily", data), ("exact", exact)):
        f = fit(dx, spec, rows)
        curves[name] = kernels(dx, f)
        out[name] = dict(cv_rmse=cv_rmse(dx, spec),
                         validation_rmse=rmse(dx.y[val], forecast(dx, f, val, int(val[0] - 1))))
    kd, ke = curves["daily"], curves["exact"]
    change = []
    for d in kd["driver"].unique():
        a, b = kd.loc[kd["driver"] == d, "weight"].to_numpy(), ke.loc[ke["driver"] == d, "weight"].to_numpy()
        span = max(np.ptp(a), np.max(np.abs(a)), 1e-12)
        change.append(dict(driver=d, max_change_pct_of_range=100*float(np.max(np.abs(b - a))/span)))
    table = pd.DataFrame(cov).merge(pd.DataFrame(change), on="driver", how="left")
    return dict(table=table, cv_rmse_daily=out["daily"]["cv_rmse"], cv_rmse_exact=out["exact"]["cv_rmse"],
                validation_rmse_daily=out["daily"]["validation_rmse"],
                validation_rmse_exact=out["exact"]["validation_rmse"],
                max_overintegration_pct=100*(max(r["coverage_max"] for r in cov) - 1))


# ---- observed targets only -----------------------------------------------------------------------------
def observed_targets(data, selected_row):
    """The selected model, same settings, fitted only to the observed training months (the
    2009-2015 months, rebuilt from annual totals, stay as incidence memory but are never fitted;
    the NB dispersion is re-estimated on the observed months).  CV on the folds that keep at least
    min_train_months fitted months (origins Dec 2017 - Dec 2021), and the validation forecasts;
    the main fit on the same CV months for comparison.  The model is not re-selected."""
    spec = spec_of(selected_row)
    obs = Data(data.S.with_changes(fit_reconstructed=False), data.months, data.daily, data.ticks,
               dict(data.tick_params), dict(data.overrides))
    val, H = data.validation_rows, data.S.horizon
    res = {}
    for name, dx in (("all targets", data), ("observed targets", obs)):
        f = fit(dx, spec, dx.fit_rows)
        one = forecast(dx, f, val, int(val[0] - 1))
        roll = np.concatenate([forecast(dx, f, val[s:s + H], int(val[s] - 1)) for s in range(0, len(val), H)])
        res[name] = dict(f=f, one=one, roll=roll, cv=cv(dx, spec))
    shared = np.intersect1d(res["all targets"]["cv"]["row"], res["observed targets"]["cv"]["row"])
    rows = []
    for name, r in res.items():
        c = r["cv"].set_index("row").loc[shared]
        rows.append(dict(fit=name, fitted_months=len((data if name == "all targets" else obs).fit_rows),
                         alpha=(data if name == "all targets" else obs).alpha,
                         cv_months=len(shared), cv_rmse=rmse(c["y"], c["mu"]),
                         validation_rmse_one_origin=rmse(data.y[val], r["one"]),
                         validation_rmse_rolling=rmse(data.y[val], r["roll"]),
                         kept=", ".join(r["f"]["kept"]) or "none"))
    return pd.DataFrame(rows)


# ---- settings on the edge of the grid ------------------------------------------------------------------
def edge_check(data, selected_row, steps=2):
    """CV RMSE of the selected model with its edge settings (search.edge_settings) moved one and two
    grid steps beyond the grid.  omega, T_b and lambda (all combinations) are scored on the same
    fitted months as the selection; a longer memory window sigma needs a longer history, so sigma
    is moved on its own and scored, with the selected point, on the months complete for it.
    Descriptive only: the grid is pre-declared, and a wider grid would need the whole selection,
    with its nested CV, again."""
    S = data.S
    spec = spec_of(selected_row)
    edges = edge_settings(S, spec)
    if not edges:
        return None
    options = {}
    for name, v, grid, side in edges:
        g = sorted(grid)
        step = (g[-1] - g[-2]) if side == "highest" else (g[1] - g[0])
        vals = [v + k*step if side == "highest" else v - k*step for k in range(steps + 1)]
        if name in ("sigma", "omega"):
            vals = [x for x in vals if x > 0]
        options[name] = [round(x, 6) for x in vals]
    rows = data.fit_rows
    drivers = S.drivers_of(spec.terms)

    def complete(sp):
        return all(nodes(data, sp.axis, sp.sigma, sp.t_base, d == "c")[-1][rows].all() for d in drivers)

    out = []
    names = [n for n in options if n != "sigma"]
    for combo in itertools.product(*(options[n] for n in names)):
        sp = replace(spec, **dict(zip(names, combo)))
        moved = [n for n, v in zip(names, combo) if abs(v - getattr(spec, n)) > 1e-9]
        out.append(dict(group="omega, T_b, lambda", sigma=sp.sigma, omega=sp.omega, t_base=sp.t_base, lam=sp.lam,
                        moved=", ".join(moved) or "none (selected)",
                        cv_rmse=cv_rmse(data, sp) if complete(sp) else np.nan, fitted_months=len(rows)))
    if "sigma" in options:
        field = "sigma_months" if spec.axis == "calendar" else "sigma_warmth_years"
        dx = Data(S.with_changes(**{field: tuple(sorted(set(getattr(S, field)) | set(options["sigma"])))}),
                  data.months, data.daily, data.ticks, dict(data.tick_params), dict(data.overrides))
        for v in options["sigma"]:
            sp = replace(spec, sigma=v)
            out.append(dict(group="sigma", sigma=v, omega=sp.omega, t_base=sp.t_base, lam=sp.lam,
                            moved="sigma" if abs(v - spec.sigma) > 1e-9 else "none (selected)",
                            cv_rmse=cv_rmse(dx, sp), fitted_months=len(dx.fit_rows)))
    t = pd.DataFrame(out)
    t["selected"] = t["moved"] == "none (selected)"
    return t.sort_values(["group", "cv_rmse"], ascending=[False, True]).reset_index(drop=True)


# ---- the memory window: how far back the kernels reach ------------------------------------------------------------
def _window_points(S, terms, axis):
    """The settings searched with the window fixed: omega (only with A), T_b (degree-day axis or Dc), lambda."""
    drivers = S.drivers_of(terms)
    omegas = S.omega if "A" in drivers else (0.0,)
    t_bases = S.t_base if (axis == "degree-day" or "Dc" in drivers) else (0.0,)
    return list(itertools.product(omegas, t_bases, S.lam))


def _window_task(S, terms, axis, sigma):
    """One window length: the best other settings on all CV folds (as the ladder chooses them), and the
    nested score with the window fixed (the other settings re-chosen inside every outer fold from its
    inner folds, with that fold's own NB dispersion)."""
    data = get_data(S)
    specs = [Spec(tuple(terms), axis, sigma, om, tb, lam) for om, tb, lam in _window_points(S, terms, axis)]
    cvs = np.array([cv_rmse(data, sp) for sp in specs])
    best = specs[int(np.argmin(cvs))]
    folds, nested = data.folds, []
    for k, fo in enumerate(folds):
        inner = [fi for fi in folds if fi.test.max() <= fo.origin]
        if len(inner) < 2:
            continue
        a = m0_alpha(data, fo.train)
        sp = specs[int(np.argmin([cv_rmse(data, s, inner, a) for s in specs]))]
        mu = forecast(data, fit(data, sp, fo.train, a), fo.test, fo.origin)
        nested.append(pd.DataFrame(dict(fold=k + 1, row=fo.test, y=data.y[fo.test], mu=mu,
                                        settings=sp.settings_text())))
    return dict(axis=axis, sigma=sigma, best=best, cv_rmse=float(cvs.min()), points=len(specs),
                nested=pd.concat(nested, ignore_index=True))


def _window_reach(data, spec):
    """How far back the window reaches in calendar months over the fitted months (median, min, max), the
    months of history the record needs before the first month whose windows are all complete, and the
    training months that would be fitted if this were the widest window searched (the DLM's 12 lags
    also need a year of exposure history, so never more than the months from Jan 2010)."""
    S = data.S
    t = data.months["day"].to_numpy()
    days, lag, weight, lo, hi, _ = nodes(data, spec.axis, spec.sigma, spec.t_base, False)
    w = np.asarray(np.broadcast_to(weight, days.shape))
    earliest = np.where(w > 0, days, np.iinfo(np.int64).max).min(1)
    reach = ((t - earliest)/DPM)[data.fit_rows]
    ok = np.ones(len(t), bool)
    ok[0] = False                                        # the first month has no past incidence
    for d in S.drivers_of(spec.terms):
        ok &= nodes(data, spec.axis, spec.sigma, spec.t_base, d == "c")[-1]
    train = np.array(data.months["split"] == "training", bool)
    if not S.fit_reconstructed:
        train = train & np.array(data.months["provenance"] != "reconstructed", bool)
    from .dlnm import crossbasis                         # the DLM's 12 lags need a year of exposure too
    train = train & np.isfinite(crossbasis(data)).all(1)
    first = int(np.flatnonzero(ok)[0])
    return dict(reach_months_median=float(np.median(reach)), reach_months_min=float(reach.min()),
                reach_months_max=float(reach.max()), history_months=first,
                first_month_complete=f"{data.months['Date'].iloc[first]:%b %Y}",
                fitted_months_if_widest=int((ok & train).sum()))


def window_check(data, ladder, selected_row):
    """The memory window (sigma: how far back every kernel reaches).  The selected mechanisms on both lag
    axes with the window fixed at each length of Settings.window_months / window_warmth_years, the other
    settings (omega, T_b, lambda) re-searched for each window, all scored on the SAME fitted months and
    CV months as the selection (windows longer than the grid's longest are skipped: they would need a
    longer history).  For each window: CV RMSE; nested RMSE with the window fixed (the other settings
    re-chosen inside every outer fold); skill of both against the axis's own selected window (block
    bootstrap interval, DM p); validation (one origin, rolling); in-sample fit; stability gate; the
    kernels; and how far back the window reaches in calendar months.  Returns (table, kernels,
    forecasts) or None."""
    S = data.S
    terms = tuple(t for t in str(selected_row["terms"]).split("+") if t and t != "nan")
    if not terms:
        return None
    windows = {"calendar": [float(s) for s in S.window_months if s <= max(S.sigma_months)],
               "degree-day": [float(s) for s in S.window_warmth_years if s <= max(S.sigma_warmth_years)]}
    tasks = [(S, terms, axis, s) for axis in S.axes for s in windows[axis]]
    res = pmap(_window_task, tasks, S, "memory window")
    lad = ladder[ladder["terms"].fillna("").astype(str) == "+".join(terms)]
    ref = {r_["axis"]: float(r_["sigma"]) for _, r_ in lad.iterrows()}
    val, H, dates = data.validation_rows, S.horizon, data.months["Date"]
    cvs, rows, kern, fcs = {}, [], [], []
    for r in res:
        sp = r["best"]
        cvp = cv(data, sp)
        f = fit(data, sp, data.fit_rows)
        one = forecast(data, f, val, int(val[0] - 1))
        roll = np.concatenate([forecast(data, f, val[s:s + H], int(val[s] - 1)) for s in range(0, len(val), H)])
        passes, ratio = stability(data, sp, data.fit_rows)
        cvs[(sp.axis, sp.sigma)] = (cvp, r["nested"])
        rows.append(dict(axis=sp.axis, sigma=sp.sigma, unit="months" if sp.axis == "calendar" else "years of warmth",
                         reference=bool(abs(ref.get(sp.axis, -1) - sp.sigma) < 1e-9),
                         selected=bool(sp.axis == selected_row["axis"] and abs(float(selected_row["sigma"]) - sp.sigma) < 1e-9),
                         omega=sp.omega, t_base=sp.t_base, lam=sp.lam, settings_searched=r["points"],
                         **_window_reach(data, sp), cv_rmse=r["cv_rmse"],
                         nested_rmse=rmse(r["nested"]["y"], r["nested"]["mu"]),
                         fit_rmse=rmse(data.y[data.fit_rows], in_sample(data, f, data.fit_rows)),
                         validation_rmse_one_origin=rmse(data.y[val], one), validation_rmse_rolling=rmse(data.y[val], roll),
                         gate_ratio=ratio, gate_passes=bool(passes), kept=", ".join(f["kept"]) or "none"))
        kern.append(kernels(data, f).assign(axis=sp.axis, sigma=sp.sigma))
        fcs.append(pd.DataFrame(dict(axis=sp.axis, sigma=sp.sigma, kind="validation one origin",
                                     Date=dates.iloc[val].to_numpy(), y=data.y[val], mu=one)))
        fcs.append(pd.DataFrame(dict(axis=sp.axis, sigma=sp.sigma, kind="nested",
                                     Date=dates.iloc[r["nested"]["row"]].to_numpy(), y=r["nested"]["y"].to_numpy(),
                                     mu=r["nested"]["mu"].to_numpy())))
    table = pd.DataFrame(rows)
    for col in ("cv_skill_vs_ref", "cv_ci_low", "cv_ci_high", "cv_dm_p",
                "nested_skill_vs_ref", "nested_ci_low", "nested_ci_high", "nested_dm_p"):
        table[col] = np.nan
    for i, r_ in table.iterrows():
        key, rk = (r_["axis"], r_["sigma"]), (r_["axis"], ref.get(r_["axis"]))
        if rk not in cvs or key == rk:
            continue
        for kind, j in (("cv", 0), ("nested", 1)):
            a_, b_ = cvs[key][j], cvs[rk][j]
            y = a_["y"].to_numpy()
            lo, hi = skill_interval(y, a_["mu"], b_["mu"], S.ci_block, S.n_boot_ci, S.seed)
            table.loc[i, [f"{kind}_skill_vs_ref", f"{kind}_ci_low", f"{kind}_ci_high", f"{kind}_dm_p"]] = [
                100*(1 - rmse(y, a_["mu"])/rmse(y, b_["mu"])), lo, hi, dm_test(y, a_["mu"], b_["mu"], S.horizon)]
    return table, pd.concat(kern, ignore_index=True), pd.concat(fcs, ignore_index=True)
