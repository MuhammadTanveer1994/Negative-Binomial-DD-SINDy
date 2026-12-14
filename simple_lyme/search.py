"""The model ladder and the selection rule.

Ladder     M0 (season only) and every combination of the mechanism groups (31 models), each on
           the calendar and the degree-day lag axis: 63 candidates.
Search     for each candidate, a grid over rho = (sigma, omega, t_base, lam); the setting with the
           lowest cross-validation RMSE is kept.  omega is searched only when the model has the
           activity driver A, t_base only on the degree-day axis or when it has degree-days Dc.
Selection  the candidate with the lowest CV RMSE that passes the stability gate (model.stability).
"""
import itertools

import numpy as np
import pandas as pd

from .model import Spec, cv_rmse, model_name, stability
from .parallel import get_data, pmap


def ladder_models(S):
    """(terms, axis) of every candidate."""
    names = [g for g, _ in S.groups]
    out = [((), "calendar")]
    for k in range(1, len(names) + 1):
        for comb in itertools.combinations(names, k):
            out += [(comb, axis) for axis in S.axes]
    return out


def grid(S, terms, axis):
    drivers = S.drivers_of(terms)
    sigmas = S.sigma_months if axis == "calendar" else S.sigma_warmth_years
    omegas = S.omega if "A" in drivers else (0.0,)
    t_bases = S.t_base if (axis == "degree-day" or "Dc" in drivers) else (0.0,)
    return list(itertools.product(sigmas, omegas, t_bases, S.lam))


def edge_settings(S, spec):
    """[(name, value, grid, side)] for every searched setting of a model that sits at an end of its
    grid.  lambda = 0 (no thresholding) is a natural end, not an edge; its upper end is one."""
    if not spec.terms:
        return []
    drivers = S.drivers_of(spec.terms)
    checks = [("sigma", spec.sigma, S.sigma_months if spec.axis == "calendar" else S.sigma_warmth_years)]
    if "A" in drivers:
        checks.append(("omega", spec.omega, S.omega))
    if spec.axis == "degree-day" or "Dc" in drivers:
        checks.append(("t_base", spec.t_base, S.t_base))
    out = [(n, v, tuple(g), "highest" if v == max(g) else "lowest")
           for n, v, g in checks if len(g) > 1 and v in (min(g), max(g))]
    if len(S.lam) > 1 and spec.lam == max(S.lam) > 0:
        out.append(("lam", spec.lam, tuple(S.lam), "highest"))
    return out


def grid_edge(S, spec):
    """Which of a model's searched settings sit at an end of their grid ("none" if none does):
    an optimum on the edge may lie outside the grid."""
    names = dict(sigma="sigma", omega="omega", t_base="T_b", lam="lambda")
    return "; ".join(f"{names[n]} = {v:g} ({side} grid value)" for n, v, _, side in edge_settings(S, spec)) or "none"


def search(data, terms, axis, folds=None, alpha=None):
    """Grid search of one candidate: its best settings and their CV RMSE."""
    terms = tuple(terms)
    best = (np.inf, Spec(terms, axis))
    points = grid(data.S, terms, axis) if terms else [(0.0, 0.0, 0.0, 0.0)]
    for sigma, omega, t_base, lam in points:
        spec = Spec(terms, axis if terms else "calendar", sigma, omega, t_base, lam)
        s = cv_rmse(data, spec, folds, alpha)
        if s < best[0]:
            best = (s, spec)
    s, spec = best
    return dict(model=model_name(spec.terms, spec.axis), terms="+".join(spec.terms), axis=spec.axis,
                n_mechanisms=len(spec.terms), cv_rmse=s, sigma=spec.sigma, omega=spec.omega,
                t_base=spec.t_base, lam=spec.lam, n_evaluated=len(points))


def _search_task(S, terms, axis, fold_ids, alpha):
    data = get_data(S)
    folds = None if fold_ids is None else [data.folds[k] for k in fold_ids]
    return search(data, terms, axis, folds, alpha)


def run_ladder(data, fold_ids=None, alpha=None):
    """Search every candidate (in parallel).  fold_ids: which CV folds to score on (all if None)."""
    S = data.S
    tasks = [(S, terms, axis, fold_ids, alpha) for terms, axis in ladder_models(S)]
    out = pd.DataFrame(pmap(_search_task, tasks, S, "ladder"))
    return out.sort_values("cv_rmse", kind="stable").reset_index(drop=True)


def spec_of(row):
    """The Spec of a ladder row."""
    terms = tuple(row["terms"].split("+")) if row["terms"] else ()
    return Spec(terms, row["axis"], float(row["sigma"]), float(row["omega"]), float(row["t_base"]),
                float(row["lam"]))


def select(data, ladder, rows=None, alpha=None):
    """Go down the ladder from the lowest CV RMSE; the first candidate that passes the stability
    gate is selected.  Returns (selected row, table of the gate checks)."""
    rows = data.fit_rows if rows is None else rows
    checks = []
    for _, r in ladder.sort_values("cv_rmse", kind="stable").iterrows():
        ok, ratio = stability(data, spec_of(r), rows, alpha)
        checks.append(dict(model=r["model"], cv_rmse=r["cv_rmse"], peak_ratio=ratio, passes=ok))
        if ok:
            return r, pd.DataFrame(checks)
    raise RuntimeError("no candidate passes the stability gate")
