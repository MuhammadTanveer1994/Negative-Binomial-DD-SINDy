"""Tick-model parameters calibrated THROUGH DD-SINDy: chosen, estimated by particle swarm, and tested.

    theta_hat = argmin over the search box of  CV RMSE(theta)

For a candidate set of tick parameters theta the tick model is re-simulated, the nymph and adult
drivers are rebuilt, and a DD-SINDy model that reads them (the selected model, or the best ladder model
that reads a tick driver) is refitted at every CV origin and scored by its cross-validation RMSE; a
particle swarm (Settings.tick_particles x tick_iterations) searches the theta that minimises that
score.  This is point estimation by optimising a forecast score - no likelihood, no tick data, no
uncertainty - i.e. a calibration.  The model's own settings stay fixed, so the estimates are
conditional on that model.  The estimates are reported only: the main analysis keeps the published
parameters.

Which parameters (Settings.tick_select; the catalogue and the screen are in tick_parameters.py):
  "identifiable"  (default) among the 35 parameters of the Wu et al. (2013) model, the ones monthly
                  cases can pin down through the model: jointly identifiable in the local screen, at
                  most Settings.tick_max_free
  "listed"        the names in Settings.tick_free (default: m7, D3_a, D3_b, diapause_doy)
  a group name    every Wu et al. (2013) parameter of one biological group ("development",
                  "mortality", "feeding and host finding", "reproduction", "hosts") - for what-if runs
  "none"          no calibration

Three numbers judge a calibration.  (1) The CV RMSE it was tuned on (optimistic: the same folds
chose the model and the parameters).  (2) The one-origin validation RMSE with the calibrated
parameters (months not used for tuning).  (3) The nested check (Settings.tick_nested): in every
outer fold of the nested CV the whole procedure - screen, choice and particle swarm - is repeated on
that fold's training months and inner folds only, and the outer block is forecast with the published
and with the inner-calibrated parameters.  Only (2) and (3) say whether the calibration helps on
months it has not seen.
"""
import numpy as np
import pandas as pd

from . import tick_parameters as TP
from .compare import dm_test, rmse, skill_interval
from .data import m0_alpha
from .model import cv_rmse, fit, forecast
from .parallel import get_data, pmap
from .search import spec_of
from .ticks import WU_2013

PUBLISHED = TP.PUBLISHED                              # every parameter of the catalogue at its published value


def model_for_calibration(ladder, selected_row):
    """The selected model if it reads a tick driver; otherwise the best ladder model that does."""
    def has_ticks(r):
        return bool({"Nq", "Na"} & set(str(r["terms"]).split("+")))
    if has_ticks(selected_row):
        return selected_row
    tick_rows = ladder[ladder.apply(has_ticks, axis=1)]
    return tick_rows.sort_values("cv_rmse").iloc[0]


def decode(u, free):
    """Unit-cube coordinates -> parameter values."""
    out = {}
    for ui, (name, lo, hi, scale) in zip(np.clip(u, 0, 1), free):
        if scale == "log":
            out[name] = float(np.exp(np.log(lo) + ui*(np.log(hi) - np.log(lo))))
        elif scale == "integer":
            out[name] = int(round(lo + ui*(hi - lo)))
        else:
            out[name] = float(lo + ui*(hi - lo))
    return out


def encode(theta, free):
    u = []
    for name, lo, hi, scale in free:
        v = theta[name]
        u.append((np.log(v) - np.log(lo))/(np.log(hi) - np.log(lo)) if scale == "log" else (v - lo)/(hi - lo))
    return np.clip(np.array(u, float), 0, 1)


def tick_params(theta):
    """The tick-model parameter dictionary (as in ticks.WU_2013) for these values of catalogue names."""
    unknown = set(theta) - set(PUBLISHED)
    if unknown:
        raise KeyError(f"not a tick-model parameter: {sorted(unknown)} (see tick_parameters.CATALOGUE)")
    p = {}
    for name, v in theta.items():
        if name[:2] in ("D1", "D2", "D3", "D4") and name[2:] in ("_a", "_b"):
            law = name[:2]
            p[law] = (float(theta.get(f"{law}_a", PUBLISHED[f"{law}_a"])), float(theta.get(f"{law}_b", PUBLISHED[f"{law}_b"])))
        elif name in ("adult_T_lo", "adult_T_hi"):
            p["adult_T_range"] = (float(theta.get("adult_T_lo", WU_2013["adult_T_range"][0])),
                                  float(theta.get("adult_T_hi", WU_2013["adult_T_range"][1])))
        elif name == "diapause_doy":
            p[name] = int(round(v))
        else:
            p[name] = float(v)
    return p


def particle_swarm(f, dim, n_particles, n_iterations, seed, start):
    """Minimise over the unit cube; f(X) scores every particle (row of X) at once.  The first
    particle starts at `start`."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n_particles, dim))
    X[0] = start
    V = np.zeros_like(X)
    F = f(X)
    P, PF = X.copy(), F.copy()
    history = [float(PF.min())]
    for _ in range(n_iterations):
        g = P[np.argmin(PF)]
        r1, r2 = rng.uniform(size=(2, n_particles, dim))
        V = 0.72*V + 1.49*r1*(P - X) + 1.49*r2*(g - X)
        X = X + V
        X = np.where(X < 0, -X, X)                       # reflect at the faces
        X = np.clip(np.where(X > 1, 2 - X, X), 0, 1)
        F = f(X)
        better = F < PF
        P[better], PF[better] = X[better], F[better]
        history.append(float(PF.min()))
    return P[np.argmin(PF)], float(PF.min()), history


def _score(S, row, theta, fold_ids=None, alpha=None):
    """CV RMSE of the model of ladder row `row` with the tick model re-simulated under theta
    (on the folds fold_ids, all folds if None)."""
    data = get_data(S)
    folds = None if fold_ids is None else [data.folds[k] for k in fold_ids]
    try:
        return cv_rmse(data.with_tick_params(tick_params(theta)), spec_of(row), folds, alpha)
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return np.inf


def calibrate_ticks(data, row, free, fold_ids=None, alpha=None, seed=None):
    """Particle swarm over the parameters `free` [(name, lower, upper, scale)] through the model of
    ladder row `row`, scored on the CV folds fold_ids (all if None)."""
    S = data.S
    row = dict(row)
    free = [TP.search_box(e) for e in free]
    cache = {}

    def scores(U):                                       # the particles of one iteration, in parallel
        keys = [tuple(sorted(decode(u, free).items())) for u in U]
        new = [k for k in dict.fromkeys(keys) if k not in cache]
        for k, v in zip(new, pmap(_score, [(S, row, dict(k), fold_ids, alpha) for k in new], S, "tick calibration")):
            cache[k] = v
        return np.array([cache[k] for k in keys])

    start = encode(PUBLISHED, free)
    u, best, history = particle_swarm(scores, len(free), S.tick_particles, S.tick_iterations,
                                      S.seed if seed is None else seed, start)
    theta = decode(u, free)
    published_score = float(scores(start[None, :])[0])
    table = pd.DataFrame([dict(parameter=name, meaning=TP.CATALOGUE.loc[name, "meaning"] if name in TP.CATALOGUE.index else "",
                               source=TP.CATALOGUE.loc[name, "source"] if name in TP.CATALOGUE.index else "",
                               lower=lo, upper=hi, scale=scale, published=PUBLISHED[name], estimate=theta[name],
                               at_bound=bool(u[i] < 0.01 or u[i] > 0.99))
                          for i, (name, lo, hi, scale) in enumerate(free)])
    return dict(model=row["model"], table=table, cv_rmse_published=published_score, cv_rmse_estimate=best,
                improvement_pct=100*(published_score - best)/published_score, evaluations=len(cache),
                history=history, tick_params=tick_params(theta), theta=theta)


def validation_check(data, row, params):
    """One-origin validation RMSE with the published and with the calibrated tick parameters."""
    spec = spec_of(row)
    rows, val = data.fit_rows, data.validation_rows
    out = {}
    for lab, dx in (("published", data), ("calibrated", data.with_tick_params(params))):
        mu = forecast(dx, fit(dx, spec, rows), val, int(val[0] - 1))
        out[f"validation_rmse_{lab}"] = rmse(data.y[val], mu)
    out["validation_change_pct"] = 100*(out["validation_rmse_calibrated"]/out["validation_rmse_published"] - 1)
    return out


def _free_for(data, row, sens, rows, alpha):
    """The parameters to calibrate (and the screen table) with the model fitted to `rows`."""
    S = data.S
    if S.tick_select == "identifiable":
        table, Rm = TP.screen(data, row, sens, rows, alpha)
        names, table = TP.choose(table, Rm, S.tick_ident_threshold, S.tick_max_free)
        return [TP.search_box(n) for n in names], table
    return TP.tick_free(S), None


def nested_check(data, row, sens=None):
    """The whole procedure (screen, choice, particle swarm) repeated inside every outer fold of the nested
    CV on that fold's training months and inner folds; the outer block forecast with the published and
    the inner-calibrated parameters.  Returns (forecasts, per-fold table, summary)."""
    S, folds = data.S, data.folds
    spec = spec_of(row)
    preds, picks = [], []
    for k, fo in enumerate(folds):
        inner = [j for j, fi in enumerate(folds) if fi.test.max() <= fo.origin]
        if len(inner) < 2:
            continue
        a = m0_alpha(data, fo.train)
        free, _ = _free_for(data, row, sens, fo.train, a)
        mu_pub = forecast(data, fit(data, spec, fo.train, a), fo.test, fo.origin)
        if free:
            cal = calibrate_ticks(data, row, free, inner, a, seed=S.seed + 100 + k)
            dcal = data.with_tick_params(cal["tick_params"])
            mu_cal = forecast(dcal, fit(dcal, spec, fo.train, a), fo.test, fo.origin)
            est = "; ".join(f"{n} {v:.4g}" for n, v in cal["theta"].items())
            pin, pcal = cal["cv_rmse_published"], cal["cv_rmse_estimate"]
        else:
            mu_cal, est, pin, pcal = mu_pub, "(none chosen)", np.nan, np.nan
        preds.append(pd.DataFrame(dict(fold=k + 1, Date=data.months["Date"].iloc[fo.test].to_numpy(),
                                       y=data.y[fo.test], published=mu_pub, calibrated=mu_cal)))
        picks.append(dict(fold=k + 1, inner_folds=len(inner), parameters=", ".join(f[0] for f in free) or "(none)",
                          inner_cv_published=pin, inner_cv_calibrated=pcal, estimates=est,
                          outer_rmse_published=rmse(data.y[fo.test], mu_pub),
                          outer_rmse_calibrated=rmse(data.y[fo.test], mu_cal)))
    pred, picks = pd.concat(preds, ignore_index=True), pd.DataFrame(picks)
    y, p0, p1 = pred["y"].to_numpy(), pred["published"].to_numpy(), pred["calibrated"].to_numpy()
    if np.allclose(p0, p1):
        lo = hi = p = np.nan
    else:
        lo, hi = skill_interval(y, p1, p0, S.ci_block, S.n_boot_ci, S.seed)
        p = dm_test(y, p1, p0, S.horizon)
    summary = dict(months=len(pred), nested_rmse_published=rmse(y, p0), nested_rmse_calibrated=rmse(y, p1),
                   nested_skill_pct=100*(1 - rmse(y, p1)/rmse(y, p0)), skill_ci_low=lo, skill_ci_high=hi,
                   dm_p=p, folds_better=int((picks["outer_rmse_calibrated"] < picks["outer_rmse_published"]).sum()),
                   folds=len(picks))
    return pred, picks, summary


def tick_procedure(data, ladder, selected):
    """Screen, choose, calibrate and test the tick parameters (Settings.tick_select).  Returns a dict
    with the screen table, the calibration (table, history, scores), the validation check and the
    nested check; 'table' is empty when no parameter is chosen."""
    S = data.S
    row = dict(model_for_calibration(ladder, selected))
    sens = TP.sensitivities(data, row)
    table, Rm = TP.screen(data, row, sens)
    names, table = TP.choose(table, Rm, S.tick_ident_threshold, S.tick_max_free)
    free = [TP.search_box(n) for n in names] if S.tick_select == "identifiable" else TP.tick_free(S)
    table["calibrated"] = table["parameter"].isin([f[0] for f in free])
    out = dict(model=row["model"], select=S.tick_select, screen=table,
               parameters=", ".join(f[0] for f in free) or "(none)")
    if not free:
        out.update(table=pd.DataFrame(columns=["parameter", "lower", "upper", "scale", "published", "estimate",
                                               "at_bound"]), history=[], tick_params={})
        return out
    out.update(calibrate_ticks(data, row, free))
    out.update(validation_check(data, row, out["tick_params"]))
    if S.tick_nested:
        out["nested_forecasts"], out["nested_folds"], out["nested"] = nested_check(data, row, sens)
    return out
