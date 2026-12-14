"""Nested cross-validation: what choosing a model costs.

The ladder chose its model after seeing every fold, so that model's CV RMSE is optimistic.
Nested CV repeats the WHOLE choice inside each outer fold - every candidate with its grid
search, the stability gate and the NB dispersion - using only the folds that end before that
fold's origin (its inner folds), and then forecasts the outer fold with the model chosen there.
Outer folds with fewer than two inner folds are skipped: with origins Dec 2016 ... Dec 2021
the outer folds 3-11 remain, 54 months (Jan 2018 - Jun 2022).
"""
import numpy as np
import pandas as pd
from scipy import stats

from .data import m0_alpha
from .glm import nb_alpha_ml
from .model import Spec, cv, fit, forecast, rmse
from .parallel import pmap
from .search import _search_task, ladder_models, select, spec_of


def nb_interval(mu, alpha, level=0.95):
    """Central prediction interval of NegBin(mu, alpha)."""
    n = 1.0/alpha
    p = n/(n + np.asarray(mu, float))
    q = (1 - level)/2
    return stats.nbinom.ppf(q, n, p), stats.nbinom.ppf(1 - q, n, p)


def nested_cv(data):
    """Returns (forecasts of the outer months, the choice made in every outer fold)."""
    S, folds = data.S, data.folds
    outer = []
    for k, fo in enumerate(folds):
        inner = [j for j, fi in enumerate(folds) if fi.test.max() <= fo.origin]
        if len(inner) >= 2:
            outer.append((k, inner))
    alphas = {k: m0_alpha(data, folds[k].train) for k, _ in outer}
    models = ladder_models(S)
    tasks = [(S, terms, axis, inner, alphas[k]) for k, inner in outer for terms, axis in models]
    res = pmap(_search_task, tasks, S, "nested CV")
    dates = data.months["Date"]
    pred, picks = [], []
    for n, (k, inner) in enumerate(outer):
        fo, a = folds[k], alphas[k]
        ladder = pd.DataFrame(res[n*len(models):(n + 1)*len(models)])
        sel, _ = select(data, ladder, fo.train, a)
        spec = spec_of(sel)
        mu = forecast(data, fit(data, spec, fo.train, a), fo.test, fo.origin)
        mu0 = forecast(data, fit(data, Spec(), fo.train, a), fo.test, fo.origin)
        # prediction interval: the dispersion of the chosen model's own inner-fold forecast errors
        ip = cv(data, spec, [folds[j] for j in inner], a)
        a_int = nb_alpha_ml(ip["y"], ip["mu"])
        lo, hi = nb_interval(mu, a_int)
        y = data.y[fo.test]
        pred.append(pd.DataFrame(dict(Date=dates.iloc[fo.test].to_numpy(), row=fo.test, fold=k + 1,
                                      origin=dates.iloc[fo.origin], lead=np.arange(1, len(fo.test) + 1),
                                      observed=y, ddsindy=mu, m0=mu0, lower95=lo, upper95=hi,
                                      model=sel["model"])))
        picks.append(dict(fold=k + 1, block=f"{dates.iloc[fo.test[0]]:%b %Y} - {dates.iloc[fo.test[-1]]:%b %Y}",
                          inner_folds=len(inner), model=sel["model"], sigma=sel["sigma"], omega=sel["omega"],
                          t_base=sel["t_base"], lam=sel["lam"], inner_cv_rmse=sel["cv_rmse"], alpha=a,
                          interval_alpha=a_int, rmse_block=rmse(y, mu), rmse_block_m0=rmse(y, mu0)))
    return pd.concat(pred, ignore_index=True), pd.DataFrame(picks)


def coverage(pred, n_boot=2000, seed=0):
    """Share of outer months inside their 95% interval, with an interval from resampling whole
    outer folds (months in one fold are not independent)."""
    inside = ((pred["observed"] >= pred["lower95"]) & (pred["observed"] <= pred["upper95"])).to_numpy()
    folds = pred["fold"].to_numpy()
    ids = np.unique(folds)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        pick = rng.choice(ids, len(ids), replace=True)
        boot.append(np.mean(np.concatenate([inside[folds == f] for f in pick])))
    return dict(covered=int(inside.sum()), months=len(inside), coverage=float(inside.mean()),
                ci_low=float(np.percentile(boot, 2.5)), ci_high=float(np.percentile(boot, 97.5)))
