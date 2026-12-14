"""Tick-model parameters estimated JOINTLY with the choice of the DD-SINDy model.

The main analysis chooses the model with the tick drivers simulated at the published parameters and only
then calibrates the tick parameters through the chosen model (tick_calibration.py): "select, then
calibrate".  Here the tick parameters theta join the other non-linear settings rho = (sigma, omega, T_b,
lambda) in the outer loop, and the model, its settings and theta are chosen by one criterion:

    (m, rho, theta)_hat = argmin  CV RMSE(m, rho, theta)      subject to the stability gate

A candidate that reads no tick driver does not depend on theta: its ladder score stands.  A candidate
that reads Nq or Na goes through these steps:

  1  rho0   its best grid point with the published ticks (the ladder)
  2  free   the parameters to estimate, by Settings.tick_select: "identifiable" - the ones the
            identifiability screen chooses through this candidate at rho0, fitted to the selection's own
            months (tick_parameters.screen and choose; at most tick_max_free; nothing chosen: the
            candidate keeps the published values); "listed" - the names in tick_free for every candidate
            (run_joint.py --free four: m7, D3_a, D3_b, diapause_doy; --free six: these and D4_a, D4_b);
            a group name - every Wu et al. (2013) parameter of that group
  3  a particle swarm over free at rho0 (tick_particles x tick_iterations, the budget of the main
     calibration; the first particle at the published values), then the grid over rho with theta
     fixed.  With joint_rounds = 2 the swarm runs again where the grid moved rho (block coordinate
     descent).

Every candidate gets the same search (Settings.joint_keep = 0).  joint_keep = k > 0 is a cheaper variant
(successive halving): every candidate gets a short swarm (joint_short_particles x joint_short_iterations)
and only the k best of them the full one.  The stability gate is checked with each candidate's own ticks.

The CV score of the joint choice is optimistic twice over: the same folds chose the model and tuned
theta.  nested_fold() repeats the WHOLE procedure inside every outer fold of the nested comparison (inner
ladder with published ticks, screen, swarms, gate; only that fold's training months and inner folds)
together with the sequential choice of the main analysis, and forecasts the outer block with both.
landscape() and step_response() show what the swarm minimises: the CV RMSE over a grid of two tick
parameters, and how the simulated driver and the score change with small steps of one parameter.
run_joint.py runs everything and writes results/joint_ticks.xlsx.
"""
import numpy as np
import pandas as pd

from . import tick_parameters as TP
from .compare import dm_test, rmse, skill_interval
from .data import m0_alpha
from .library import block
from .model import Spec, cv, cv_rmse, fit, forecast, kernels, stability
from .parallel import get_data, pmap
from .search import _search_task, ladder_models, search, select, spec_of
from .tick_calibration import PUBLISHED, decode, encode, particle_swarm, tick_params
from .ticks import WU_2013

ERRORS = (np.linalg.LinAlgError, ValueError, FloatingPointError, ZeroDivisionError)
TICK_DRIVERS = ("Nq", "Na")


def terms_of(row):
    return tuple(t for t in str(row["terms"]).split("+") if t and t != "nan")


def reads_ticks(row):
    return bool(set(TICK_DRIVERS) & set(terms_of(row)))


def model_reads_ticks(model):
    """From a model name such as 'c+A+Na | degree-day'."""
    return bool(set(TICK_DRIVERS) & set(str(model).split(" | ")[0].split("+")))


def with_theta(data, theta):
    """The data with the tick model re-simulated at these parameter values (the data itself if none)."""
    return data.with_tick_params(tick_params(theta)) if theta else data


def theta_text(theta):
    if not theta:
        return "published"
    return "; ".join(f"{n} {v:.0f}" if n == "diapause_doy" else f"{n} {v:.4g}" for n, v in theta.items())


# ---- the identifiability screen for every candidate ---------------------------------------------------------------
class Sensitivities:
    """d(library columns of a tick driver)/d(parameter) at the published values, for any window.

    TP.sensitivities re-simulates the tick model twice per parameter for every model it screens.  The
    library is linear in the driver, so here the 2 x 35 perturbed simulations are made once, the difference
    quotients of the standardised drivers are kept, and the library block of a difference quotient is built
    once for each (driver, axis, sigma, T_b) a candidate needs: the same numbers as TP.sensitivities.
    Lives in the main process; the parallel tasks receive what .of(row) returns."""

    def __init__(self, data, names=TP.WU2013_CANDIDATES):
        self.data, self.names = data, list(names)
        self._series, self._blocks = {}, {}

    def _quotient(self, name):
        if name not in self._series:
            P = {**WU_2013, **self.data.tick_params}
            how = TP.CATALOGUE.loc[name, "perturbation"]
            x = {}
            for sign in (+1, -1):
                dp, step, unit = TP._perturbed(P, how, sign)
                d = self.data.with_tick_params({**self.data.tick_params, **dp})
                x[sign] = {k: d.driver(k) for k in TICK_DRIVERS}
            self._series[name] = ({k: (x[1][k] - x[-1][k])/(2*step) for k in TICK_DRIVERS}, step, unit)
        return self._series[name]

    def _block(self, name, driver, axis, sigma, t_base):
        key = (name, driver, axis, float(sigma), float(t_base) if axis == "degree-day" else 0.0)
        if key not in self._blocks:
            q, _, _ = self._quotient(name)
            dq = self.data.with_drivers({driver: q[driver]})
            self._blocks[key] = block(dq, driver, axis, sigma, 0.0, t_base)["theta"]
        return self._blocks[key]

    def of(self, row):
        """The sensitivities of one candidate, in the form TP.screen reads."""
        spec = spec_of(row)
        ticks = [d for d in self.data.S.drivers_of(spec.terms) if d in TICK_DRIVERS]
        res = {}
        for nm in self.names:
            _, step, unit = self._quotient(nm)
            res[nm] = ({d: self._block(nm, d, spec.axis, spec.sigma, spec.t_base) for d in ticks}, step, unit)
        return dict(row=dict(row), names=self.names, res=res)


# ---- scoring and the swarm (inside one parallel task, so evaluated one after another) ----------------------------
def _folds(data, fold_ids):
    return None if fold_ids is None else [data.folds[k] for k in fold_ids]


def _score(data, spec, theta, fold_ids, alpha):
    try:
        return cv_rmse(with_theta(data, theta), spec, _folds(data, fold_ids), alpha)
    except ERRORS:
        return np.inf


def _swarm(data, spec, free, start, fold_ids, alpha, n_particles, n_iterations, seed):
    """Particle swarm over `free` [(name, lower, upper, scale)] with the model's settings fixed; the first
    particle starts at `start` (a dict of values; missing names: published), so the result is never worse
    than the start.  Returns (estimate, its score, evaluations, score at the start)."""
    cache = {}

    def f(U):
        out = np.empty(len(U))
        for i, u in enumerate(U):
            th = decode(u, free)
            key = tuple(sorted(th.items()))
            if key not in cache:
                cache[key] = _score(data, spec, th, fold_ids, alpha)
            out[i] = cache[key]
        return out

    u0 = encode({n: start.get(n, PUBLISHED[n]) for n, *_ in free}, free)
    u, best, _ = particle_swarm(f, len(free), n_particles, n_iterations, seed, u0)
    return decode(u, free), float(best), len(cache), float(f(u0[None, :])[0])


def free_boxes(S, data, row, sens, rows, alpha):
    """The search boxes [(name, lower, upper, scale)] of the tick parameters to estimate through one
    candidate (Settings.tick_select; see the module notes)."""
    if S.tick_select == "identifiable":
        try:
            table, Rm = TP.screen(data, row, sens, rows, alpha)
        except ERRORS:
            return []
        names, _ = TP.choose(table, Rm, S.tick_ident_threshold, S.tick_max_free)
        return [TP.search_box(n) for n in names]
    return TP.tick_free(S)


def _free_task(S, row, sens, fold_ids, rows, alpha, seed, short):
    """Step 2 for one candidate (the parameters to estimate), and with `short` a short swarm."""
    data = get_data(S)
    free = free_boxes(S, data, row, sens, rows, alpha)
    out = dict(model=row["model"], free=free, parameters=", ".join(f[0] for f in free) or "(none)", theta={},
               cv_rmse_published=float(row["cv_rmse"]), cv_rmse_short=np.nan, evaluations_short=0)
    if free and short:
        theta, best, n_eval, _ = _swarm(data, spec_of(row), free, {}, fold_ids, alpha,
                                        S.joint_short_particles, S.joint_short_iterations, seed)
        out.update(theta=theta, cv_rmse_short=best, evaluations_short=n_eval)
    return out


def _full_task(S, row, free, theta, fold_ids, alpha, seed):
    """Step 3 for one candidate: the swarm at its ladder settings, then the grid over rho with theta fixed
    (and, with joint_rounds > 1, the swarm again wherever the grid moved rho)."""
    data = get_data(S)
    terms, axis = terms_of(row), str(row["axis"])
    spec = spec_of(row)
    free = [TP.search_box(e) for e in free]
    folds = _folds(data, fold_ids)
    rounds, n_eval, score, start_score = [], 0, np.inf, np.nan
    for r in range(max(1, S.joint_rounds)):
        theta, after_swarm, ne, at_start = _swarm(data, spec, free, theta, fold_ids, alpha,
                                                  S.tick_particles, S.tick_iterations, seed + 7919*r)
        start_score = at_start if r == 0 else start_score
        n_eval += ne
        g = search(with_theta(data, theta), terms, axis, folds, alpha)
        new = spec_of(g)
        rounds.append(dict(model=row["model"], round=r + 1, settings_before=spec.settings_text(),
                           cv_after_swarm=after_swarm, settings_after=new.settings_text(), cv_after_grid=g["cv_rmse"],
                           estimates=theta_text(theta)))
        score, moved, spec = float(g["cv_rmse"]), new != spec, new
        if not moved:
            break
    return dict(spec=spec, theta=theta, cv_rmse=score, evaluations=n_eval, rounds=rounds, cv_rmse_start=start_score)


# ---- one selection ---------------------------------------------------------------------------------------------
def joint_select(data, ladder, sens, fold_ids=None, rows=None, alpha=None, tag=0, keep=None, label="joint"):
    """The joint choice of model, settings and tick parameters from a ladder scored with the published ticks
    (fold_ids, rows, alpha: the CV folds, fitted months and NB dispersion of this selection; None = those of
    the main analysis).  Returns dict(candidates, selected (row), theta, gate, rounds, thetas)."""
    S = data.S
    rows = data.fit_rows if rows is None else np.asarray(rows, int)
    alpha = data.alpha if alpha is None else alpha
    keep = S.joint_keep if keep is None else int(keep)
    lad = ladder.copy()
    lad["terms"] = lad["terms"].fillna("").astype(str)
    index = {(t, a): i for i, (t, a) in enumerate(ladder_models(S))}
    tick = [dict(r) for _, r in lad.iterrows() if reads_ticks(r)]
    seeds = [S.seed + 1000*tag + index.get((terms_of(r), r["axis"]), 0) for r in tick]
    screen = S.tick_select == "identifiable"
    scr = pmap(_free_task, [(S, r, sens.of(r) if screen else None, fold_ids, rows, alpha, sd, keep > 0)
                            for r, sd in zip(tick, seeds)],
               S, f"{label}: " + ("screens" if screen else "parameters") + (" and short swarms" if keep > 0 else ""))
    with_free = [i for i in range(len(tick)) if scr[i]["free"]]
    if keep > 0:                                            # successive halving: the k best after the short swarm
        with_free = sorted(with_free, key=lambda i: scr[i]["cv_rmse_short"])[:keep]
    full = pmap(_full_task, [(S, tick[i], scr[i]["free"], scr[i]["theta"], fold_ids, alpha, seeds[i] + 500)
                             for i in with_free], S, f"{label}: swarms ({len(with_free)} candidates)")
    full = dict(zip(with_free, full))
    recs, thetas, rounds = [], {}, []
    pos = {r["model"]: i for i, r in enumerate(tick)}
    for _, r in lad.iterrows():
        base = dict(model=r["model"], terms=r["terms"], axis=r["axis"], n_mechanisms=r.get("n_mechanisms"),
                    cv_rmse_published=float(r["cv_rmse"]), sigma_published=r["sigma"], omega_published=r["omega"],
                    t_base_published=r["t_base"], lam_published=r["lam"], cv_rmse_start_check=np.nan)
        i = pos.get(r["model"])
        if i is None:
            rec = dict(stage="no tick driver", parameters="", cv_rmse_short=np.nan, spec=spec_of(r), theta={},
                       cv_rmse=float(r["cv_rmse"]), evaluations=0, rounds=0)
        elif not scr[i]["free"]:
            rec = dict(stage="nothing identifiable", parameters="(none)", cv_rmse_short=np.nan, spec=spec_of(r),
                       theta={}, cv_rmse=float(r["cv_rmse"]), evaluations=0, rounds=0)
        elif i in full:
            fr = full[i]
            rec = dict(stage="swarm and grid", parameters=scr[i]["parameters"], cv_rmse_short=scr[i]["cv_rmse_short"],
                       spec=fr["spec"], theta=fr["theta"], cv_rmse=fr["cv_rmse"],
                       evaluations=scr[i]["evaluations_short"] + fr["evaluations"], rounds=len(fr["rounds"]))
            base["cv_rmse_start_check"] = fr["cv_rmse_start"] if keep == 0 else np.nan
            rounds += fr["rounds"]
        else:
            rec = dict(stage="short swarm only", parameters=scr[i]["parameters"], cv_rmse_short=scr[i]["cv_rmse_short"],
                       spec=spec_of(r), theta=scr[i]["theta"], cv_rmse=scr[i]["cv_rmse_short"],
                       evaluations=scr[i]["evaluations_short"], rounds=0)
        sp, th = rec.pop("spec"), rec.pop("theta")
        thetas[r["model"]] = th
        recs.append({**base, **rec, "sigma": sp.sigma, "omega": sp.omega, "t_base": sp.t_base, "lam": sp.lam,
                     "settings": sp.settings_text(), "estimates": theta_text(th)})
    cand = pd.DataFrame(recs)
    cand["rank_published"] = cand["cv_rmse_published"].rank(method="first").astype(int)
    cand = cand.sort_values("cv_rmse", kind="stable").reset_index(drop=True)
    cand["rank_joint"] = np.arange(1, len(cand) + 1)
    gate, chosen = [], None
    for _, r in cand.iterrows():
        ok, ratio = stability(with_theta(data, thetas[r["model"]]), spec_of(r), rows, alpha)
        gate.append(dict(model=r["model"], cv_rmse=r["cv_rmse"], estimates=r["estimates"], peak_ratio=ratio, passes=ok))
        if ok:
            chosen = r
            break
    if chosen is None:
        raise RuntimeError("no candidate passes the stability gate")
    cand["selected"] = cand["model"] == chosen["model"]
    return dict(candidates=cand, selected=chosen, theta=thetas[chosen["model"]], gate=pd.DataFrame(gate),
                rounds=pd.DataFrame(rounds), thetas=thetas)


# ---- the development months: sequential and joint, side by side -----------------------------------------------
def _forecasts(data, spec, theta):
    """CV forecasts and the validation forecasts (one origin, rolling) of one model at given tick values."""
    from .pipeline import validation_forecasts
    dx = with_theta(data, theta)
    f = fit(dx, spec, dx.fit_rows)
    val, _ = validation_forecasts(dx, spec, f)
    cvp = cv(dx, spec)
    ok, ratio = stability(dx, spec, dx.fit_rows)
    return dict(fit=f, data=dx, validation=val, cv=cvp, cv_rmse=rmse(cvp["y"], cvp["mu"]),
                validation_one=rmse(val["observed"], val["one_origin"]), validation_rolling=rmse(val["observed"], val["rolling"]),
                gate_ratio=ratio, gate_passes=ok)


def calibrate_selected(data, row, sens, fold_ids=None, rows=None, alpha=None, seed=None):
    """"Select, then calibrate": the tick parameters estimated through one model chosen with the published
    ticks, its settings fixed - the same choice of parameters (Settings.tick_select) and the same swarm as
    the joint estimation.  With the defaults (all CV folds, seed S.seed) it is the calibration of
    tick_calibration.calibrate_ticks.  Returns (estimates, CV RMSE at them, search boxes)."""
    S = data.S
    rows = data.fit_rows if rows is None else np.asarray(rows, int)
    if not reads_ticks(row):
        return {}, np.nan, []
    free = free_boxes(S, data, row, sens.of(row) if S.tick_select == "identifiable" else None, rows, alpha)
    if not free:
        return {}, np.nan, []
    theta, best, _, _ = _swarm(data, spec_of(row), free, {}, fold_ids, alpha, S.tick_particles, S.tick_iterations,
                               S.seed if seed is None else seed)
    return theta, best, free


def development(data, ladder, selected, sens, theta_after=None, keep=None):
    """The joint choice on the development months, against the sequential choice of the main analysis
    (published ticks) and the same model calibrated afterwards ("select, then calibrate": theta_after, or
    calibrate_selected with the same parameters as the joint estimation)."""
    res = joint_select(data, ladder, sens, keep=keep, label="development")
    if theta_after is None:
        theta_after, _, _ = calibrate_selected(data, selected, sens)
    spec_s = spec_of(selected)
    approaches = [("sequential (published ticks)", selected["model"], spec_s, {}),
                  ("select, then calibrate", selected["model"], spec_s, dict(theta_after or {})),
                  ("joint", res["selected"]["model"], spec_of(res["selected"]), res["theta"])]
    rows, val, cvs = [], None, []
    for name, model, spec, theta in approaches:
        if name == "select, then calibrate" and not theta:
            continue
        fc = _forecasts(data, spec, theta)
        rows.append(dict(approach=name, model=model, settings=spec.settings_text(), estimates=theta_text(theta),
                         cv_rmse=fc["cv_rmse"], validation_rmse_one_origin=fc["validation_one"],
                         validation_rmse_rolling=fc["validation_rolling"], gate_peak_ratio=fc["gate_ratio"],
                         gate_passes=fc["gate_passes"], kept=", ".join(fc["fit"]["kept"]) or "none"))
        v = fc["validation"][["Date", "observed", "one_origin", "rolling"]].rename(
            columns={"one_origin": f"{name}: one origin", "rolling": f"{name}: rolling"})
        val = v if val is None else val.merge(v.drop(columns="observed"), on="Date")
        cvs.append(fc["cv"].assign(approach=name, Date=data.months["Date"].iloc[fc["cv"]["row"]].to_numpy()))
        if name == "joint":
            res["kernels"] = kernels(fc["data"], fc["fit"])
    res.update(approaches=pd.DataFrame(rows), validation=val, cv=pd.concat(cvs, ignore_index=True))
    return res


# ---- the nested comparison: one outer fold -----------------------------------------------------------------------
def outer_folds(data):
    """[(k, inner fold ids)] of the nested comparison (outer folds with at least two inner folds)."""
    out = []
    for k, fo in enumerate(data.folds):
        inner = [j for j, fi in enumerate(data.folds) if fi.test.max() <= fo.origin]
        if len(inner) >= 2:
            out.append((k, inner))
    return out


def inner_ladder(data, k, inner):
    """The ladder of outer fold k with the published ticks, scored on its inner folds (as nested.nested_cv)."""
    S = data.S
    a = m0_alpha(data, data.folds[k].train)
    return pd.DataFrame(pmap(_search_task, [(S, t, ax, inner, a) for t, ax in ladder_models(S)], S,
                             f"fold {k + 1}: inner ladder"))


def nested_fold(data, k, inner, sens, keep=None, ladder=None):
    """Outer fold k, from its inner ladder with the published ticks (inner_ladder; computed if not given):
    the sequential choice; the same model with its tick parameters calibrated on the inner folds ("select,
    then calibrate"); and the joint choice.  Each forecasts the outer block."""
    S, fo = data.S, data.folds[k]
    a = m0_alpha(data, fo.train)
    ladder = inner_ladder(data, k, inner) if ladder is None else ladder
    seq, _ = select(data, ladder, fo.train, a)
    th_sc, _, _ = calibrate_selected(data, seq, sens, inner, fo.train, a, S.seed + 100 + k)
    res = joint_select(data, ladder, sens, inner, fo.train, a, tag=k + 1, keep=keep, label=f"fold {k + 1}")
    jo, th = res["selected"], res["theta"]
    mu_s = forecast(data, fit(data, spec_of(seq), fo.train, a), fo.test, fo.origin)
    dsc = with_theta(data, th_sc)
    mu_sc = forecast(dsc, fit(dsc, spec_of(seq), fo.train, a), fo.test, fo.origin)
    dx = with_theta(data, th)
    mu_j = forecast(dx, fit(dx, spec_of(jo), fo.train, a), fo.test, fo.origin)
    mu_0 = forecast(data, fit(data, Spec(), fo.train, a), fo.test, fo.origin)
    dates, y = data.months["Date"], data.y[fo.test]
    pick = dict(fold=k + 1, block=f"{dates.iloc[fo.test[0]]:%b %Y} - {dates.iloc[fo.test[-1]]:%b %Y}",
                inner_folds=len(inner), alpha=a,
                sequential_model=seq["model"], sequential_settings=spec_of(seq).settings_text(),
                sequential_inner_cv=float(seq["cv_rmse"]), select_then_calibrate_estimates=theta_text(th_sc),
                joint_model=jo["model"], joint_settings=spec_of(jo).settings_text(), joint_stage=jo["stage"],
                joint_estimates=theta_text(th), joint_inner_cv=float(jo["cv_rmse"]),
                same_model=bool(jo["model"] == seq["model"]),
                rmse_sequential=rmse(y, mu_s), rmse_select_then_calibrate=rmse(y, mu_sc), rmse_joint=rmse(y, mu_j),
                rmse_m0=rmse(y, mu_0))
    fc = pd.DataFrame(dict(fold=k + 1, Date=dates.iloc[fo.test].to_numpy(), observed=y, sequential=mu_s,
                           select_then_calibrate=mu_sc, joint=mu_j, m0=mu_0, sequential_model=seq["model"],
                           joint_model=jo["model"]))
    rounds = res["rounds"].assign(fold=k + 1) if len(res["rounds"]) else res["rounds"]
    return dict(pick=pick, forecasts=fc, candidates=res["candidates"].assign(fold=k + 1),
                gate=res["gate"].assign(fold=k + 1), rounds=rounds)


def nested_summary(S, forecasts, picks):
    y = forecasts["observed"].to_numpy()
    s, c, j, m0 = (forecasts[k].to_numpy() for k in ("sequential", "select_then_calibrate", "joint", "m0"))
    lo, hi = skill_interval(y, j, s, S.ci_block, S.n_boot_ci, S.seed)
    clo, chi = skill_interval(y, c, s, S.ci_block, S.n_boot_ci, S.seed)
    return dict(months=len(y), folds=len(picks), nested_rmse_sequential=rmse(y, s),
                nested_rmse_select_then_calibrate=rmse(y, c), nested_rmse_joint=rmse(y, j),
                nested_rmse_m0=rmse(y, m0), skill_joint_vs_sequential_pct=100*(1 - rmse(y, j)/rmse(y, s)),
                skill_ci_low=lo, skill_ci_high=hi, dm_p=dm_test(y, j, s, S.horizon),
                skill_select_then_calibrate_vs_sequential_pct=100*(1 - rmse(y, c)/rmse(y, s)),
                skill_select_then_calibrate_ci_low=clo, skill_select_then_calibrate_ci_high=chi,
                dm_p_select_then_calibrate=dm_test(y, c, s, S.horizon),
                skill_sequential_vs_m0_pct=100*(1 - rmse(y, s)/rmse(y, m0)),
                skill_joint_vs_m0_pct=100*(1 - rmse(y, j)/rmse(y, m0)),
                folds_same_model=int(picks["same_model"].sum()),
                folds_joint_better=int((picks["rmse_joint"] < picks["rmse_sequential"] - 1e-9).sum()),
                folds_joint_worse=int((picks["rmse_joint"] > picks["rmse_sequential"] + 1e-9).sum()),
                folds_joint_reads_ticks=int(picks["joint_model"].map(model_reads_ticks).sum()),
                folds_sequential_reads_ticks=int(picks["sequential_model"].map(model_reads_ticks).sum()))


# ---- what the swarm minimises ------------------------------------------------------------------------------------
def _landscape_task(S, row, names, us, ub_all):
    data = get_data(S)
    spec = spec_of(row)
    free = [TP.search_box(n) for n in names]
    out = []
    for ub in ub_all:
        th = decode(np.array([us, ub]), free)
        out.append(dict(u_1=us, u_2=ub, **{f"value_{k + 1}": th[n] for k, n in enumerate(names)},
                        cv_rmse=_score(data, spec, th, None, None)))
    return out


def landscape(data, row, names, n=31):
    """CV RMSE of one model (its settings fixed, all CV folds) over an n x n grid of two tick parameters
    spanning their search boxes (the swarm's unit coordinates)."""
    names = list(names)[:2]
    u = np.linspace(0, 1, n)
    res = pmap(_landscape_task, [(data.S, dict(row), names, ui, u) for ui in u], data.S, "CV landscape")
    t = pd.DataFrame([r for part in res for r in part])
    t.insert(0, "parameter_2", names[1])
    t.insert(0, "parameter_1", names[0])
    return t


def step_response(data, row, name, steps=(1e-4, 3e-4, 1e-3, 3e-3, 0.01, 0.03, 0.1, 0.3)):
    """One parameter multiplied by (1 + step), everything else at the published values: the CV RMSE of the
    model, how much the daily tick drivers it reads change (correlation with the published driver, largest
    absolute change in standard deviations, and the same for the monthly means), and in how many years of
    the record the moult day of the diapausing nymphs moved (ticks.moult_days)."""
    from .ticks import moult_days
    spec = spec_of(row)
    drivers = [d for d in data.S.drivers_of(spec.terms) if d in TICK_DRIVERS]
    base = {d: data.driver(d) for d in drivers}
    day = pd.to_datetime(data.daily["Date"])
    mon = day.dt.to_period("M")
    moult0 = moult_days(data.daily["Date"], data.daily["T"])
    out = []
    for st in (0.0,) + tuple(steps):
        th = {name: PUBLISHED[name]*(1 + st)}
        if name == "diapause_doy":
            th[name] = int(round(th[name]))
        dx = with_theta(data, th)
        moult = moult_days(data.daily["Date"], data.daily["T"], tick_params(th))
        rec = dict(parameter=name, step=st, value=th[name], cv_rmse=_score(data, spec, th, None, None),
                   years_moult_day_moved=int((moult != moult0).sum()), years=len(moult0))
        for d in drivers:
            x = dx.driver(d)
            xm, bm = pd.Series(x).groupby(mon.to_numpy()).mean(), pd.Series(base[d]).groupby(mon.to_numpy()).mean()
            rec.update({f"{d}_daily_corr": float(np.corrcoef(x, base[d])[0, 1]),
                        f"{d}_daily_max_change": float(np.max(np.abs(x - base[d]))),
                        f"{d}_monthly_corr": float(np.corrcoef(xm, bm)[0, 1]),
                        f"{d}_monthly_max_change": float(np.max(np.abs(xm - bm)))})
        out.append(rec)
    return pd.DataFrame(out)

def validation_table(data, candidates, thetas, n=10):
    """The validation forecasts of the n best candidates of a joint choice, each at its own tick estimates and
    settings: one-origin and rolling RMSE, RMSE by calendar year, and the stability gate.  Does the gain on the
    CV months carry over to months that played no part in the choice?"""
    rows = []
    for _, r in candidates.sort_values("cv_rmse", kind="stable").head(n).iterrows():
        theta = thetas.get(r["model"], {})
        fc = _forecasts(data, spec_of(r), theta)
        v = fc["validation"]
        year = pd.to_datetime(v["Date"]).dt.year
        rec = dict(model=r["model"], stage=r["stage"], cv_rmse=float(r["cv_rmse"]), cv_rmse_published=float(r["cv_rmse_published"]),
                   validation_rmse_one_origin=fc["validation_one"], validation_rmse_rolling=fc["validation_rolling"],
                   gate_peak_ratio=fc["gate_ratio"], gate_passes=bool(fc["gate_passes"]), estimates=theta_text(theta))
        for y in sorted(year.unique()):
            m = (year == y).to_numpy()
            rec[f"validation_rmse_{y}"] = rmse(v["observed"].to_numpy()[m], v["one_origin"].to_numpy()[m])
        rows.append(rec)
    return pd.DataFrame(rows)
