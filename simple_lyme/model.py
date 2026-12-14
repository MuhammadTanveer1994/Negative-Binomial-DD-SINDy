"""The DD-SINDy model: one candidate, its fit, its forecasts and its cross-validation score.

    log mu(t) = log(N(t)/1e5) + b0 + sum_{k=1}^{H} [g_k sin(2 pi k phi) + d_k cos(2 pi k phi)]
                + sum over drivers l of  (memory term l)
    cases(t) ~ NegBin(mu(t), alpha)

    memory term, calendar lags     int_{d_l}^{sigma} K_l(a) x_l(t - a) da          (a in months)
    memory term, degree-day lags   int_0^{sigma_DD} K_l(a) x_l(s_l(t, a)) da       (a in 1000 DD)
                                   s_l(t, a) = C^-1( C(t - d_l) - 1000 a )

C is the degree-day clock, d_l = 30 days for the incidence memory c (it reads only earlier months)
and 0 for the other drivers; library.py says how the integrals are computed.  The baseline is the
population offset, an intercept and H = S.harmonics seasonal sine/cosine pairs (default 2) - nothing else
(no trend, COVID or pre-2016 terms).  S.trend = True adds a linear trend b_T x years to the baseline of every
model (the sensitivity analysis with the trend).  Each kernel K_l is quadratic in the lag.

M0 (season only), the candidate without memory terms, is the seasonal reference: offset +
intercept + S.reference_harmonics pairs (2), whatever S.harmonics is.  With the defaults every
memory model contains M0.

A candidate (Spec) is: which mechanism groups it reads, the lag axis, and four settings
rho = (sigma, omega, t_base, lam): memory window, temperature sensitivity of activity, base
temperature of the degree-day clock, sparsity threshold.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .glm import sparse_nb_fit
from .library import block


@dataclass(frozen=True)
class Spec:
    terms: tuple = ()                 # mechanism groups, e.g. ("c", "A", "Na"); () is M0
    axis: str = "calendar"            # "calendar" or "degree-day"
    sigma: float = 0.0                # months (calendar) or years of warmth (degree-day)
    omega: float = 0.0
    t_base: float = 0.0
    lam: float = 0.0

    @property
    def name(self):
        return model_name(self.terms, self.axis)

    def settings_text(self):
        if not self.terms:
            return "-"
        unit = "mo" if self.axis == "calendar" else "yr of warmth"
        return (f"sigma {self.sigma:g} {unit}, omega {self.omega:g}, T_b {self.t_base:g} C, "
                f"lambda {self.lam:g}")


def model_name(terms, axis):
    if not terms:
        return "M0 (season only)"
    return "+".join(terms) + (" | calendar" if axis == "calendar" else " | degree-day")


@dataclass
class Design:
    spec: Spec
    drivers: tuple
    theta: np.ndarray                 # the memory library, every month
    groups: np.ndarray                # the driver of every library column
    blocks: dict = field(default_factory=dict)


def design(data, spec):
    """The memory library of a candidate (built from cached blocks)."""
    drivers = data.S.drivers_of(spec.terms)
    blocks = {d: block(data, d, spec.axis, spec.sigma, spec.omega, spec.t_base) for d in drivers}
    n, R = len(data.months), data.S.n_basis
    theta = np.hstack([blocks[d]["theta"] for d in drivers]) if drivers else np.zeros((n, 0))
    groups = np.repeat(np.array(drivers, dtype=object), R) if drivers else np.zeros(0, dtype=object)
    return Design(spec, drivers, theta, groups, blocks)


def baseline(data, spec):
    """The baseline columns of a candidate: M0's seasonal reference, or the memory models' own."""
    return data.Z_season if not spec.terms else data.Z


def fit(data, spec, rows, alpha=None, des=None):
    """Fit a candidate to the given months (rows of data.months)."""
    des = des or design(data, spec)
    rows = np.asarray(rows, int)
    alpha = data.alpha if alpha is None else alpha
    f = sparse_nb_fit(data.y[rows], baseline(data, spec)[rows], des.theta[rows], des.groups,
                      data.offset[rows], alpha, spec.lam)
    f.update(spec=spec, rows=rows, alpha=alpha, drivers=des.drivers)
    return f


def _mean(data, f, theta_rows, rows):
    lin = data.offset[rows] + baseline(data, f["spec"])[rows] @ f["gamma"] + theta_rows @ f["xi"]
    return np.exp(np.clip(lin, -30, 30))


def in_sample(data, f, rows, des=None):
    """Fitted means with the observed incidence history (no forecasting)."""
    des = des or design(data, f["spec"])
    rows = np.asarray(rows, int)
    return _mean(data, f, des.theta[rows], rows)


def forecast(data, f, rows, origin, des=None, return_terms=False):
    """Forecast `rows` from the end of month `origin` (row index).

    The weather and tick drivers are read as observed (the weather is treated as known: the
    forecast is conditional on the weather that happened).  The incidence memory reads observed
    counts up to the origin and, after it, the model's own MEAN forecasts, month by month - never a
    later count.  This plug-in recursion is deterministic: a NegBin interval around mu describes
    one month's count given that path, not the uncertainty of the counts fed back in."""
    des = des or design(data, f["spec"])
    rows = np.asarray(rows, int)
    if not len(rows):
        return np.zeros(0)
    path = np.arange(origin + 1, rows.max() + 1)          # every month from the origin on
    theta = des.theta[path].copy()
    if "c" in des.drivers:
        R = data.S.n_basis
        j = des.drivers.index("c")
        W = des.blocks["c"]["W"]
        v = data.log_rate.copy()
        v[origin + 1:] = 0.0                              # unknown at the origin
        pop = np.exp(data.offset)
        for k, i in enumerate(path):
            assert not np.any(W[:, i, i:]), "the incidence memory may only read earlier months"
            theta[k, j*R:(j + 1)*R] = W[:, i, :] @ v
            mu_i = _mean(data, f, theta[k:k + 1], np.array([i]))[0]
            v[i] = np.log(max(mu_i/pop[i], 1e-3))          # the forecast becomes history
    mu = _mean(data, f, theta, path)
    pick = np.searchsorted(path, rows)
    if not return_terms:
        return mu[pick]
    R = data.S.n_basis
    terms = {"baseline": (baseline(data, f["spec"])[path] @ f["gamma"])[pick]}
    for j, d in enumerate(des.drivers):
        terms[d] = (theta[:, j*R:(j + 1)*R] @ f["xi"][j*R:(j + 1)*R])[pick]
    return mu[pick], pd.DataFrame(terms, index=rows)


def cv(data, spec, folds=None, alpha=None):
    """Rolling-origin cross-validation: refit at every origin, forecast the next months."""
    folds = data.folds if folds is None else folds
    des = design(data, spec)
    out = []
    for k, fo in enumerate(folds):
        f = fit(data, spec, fo.train, alpha, des)
        out.append(pd.DataFrame(dict(row=fo.test, fold=k, origin=fo.origin,
                                     y=data.y[fo.test], mu=forecast(data, f, fo.test, fo.origin, des))))
    return pd.concat(out, ignore_index=True)


def rmse(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return float(np.sqrt(np.mean((y - mu)**2)))


def cv_rmse(data, spec, folds=None, alpha=None):
    p = cv(data, spec, folds, alpha)
    s = rmse(p["y"], p["mu"])
    return s if np.isfinite(s) else np.inf


def stability(data, spec, rows, alpha=None):
    """The stability gate.  Fit on the first half of `rows`, forecast the second half ONCE (its
    own forecasts fed back as memory); the model fails if that forecast exceeds
    S.stability_factor x the largest count in `rows`.  Returns (passes, ratio)."""
    rows = np.sort(np.asarray(rows, int))
    if not spec.terms or len(rows) < 24:
        return True, np.nan
    dates = data.months["Date"].to_numpy()
    half = max(len(rows)//2, int(np.searchsorted(dates[rows], np.datetime64(pd.Timestamp(data.S.first_origin)))) + 1)
    if len(rows) - half < 6:
        return True, np.nan
    try:
        f = fit(data, spec, rows[:half], alpha)
        pred = forecast(data, f, rows[half:], rows[half - 1])
    except (np.linalg.LinAlgError, ValueError, FloatingPointError):
        return False, np.inf
    if not np.all(np.isfinite(pred)):
        return False, np.inf
    ratio = float(pred.max()/data.y[rows].max())
    return bool(ratio <= data.S.stability_factor), ratio


def kernels(data, f, des=None, n=200):
    """The fitted kernels of every driver: a table of (driver, lag, weight), the lag in the units
    of the printed equation (months, or thousands of degree-days)."""
    from .library import kernel_curve
    des = des or design(data, f["spec"])
    R = data.S.n_basis
    out = []
    for j, d in enumerate(des.drivers):
        b = des.blocks[d]
        a, k = kernel_curve(f["xi"][j*R:(j + 1)*R], b["lo"], b["hi"], n)
        scale, unit = (1.0, "months") if b["unit"] == "months" else (1000.0, "1000 degree-days")
        out.append(pd.DataFrame(dict(driver=d, lag=a/scale, weight=k, unit=unit,
                                     kept=d in f["kept"])))
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["driver", "lag", "weight"])


def equation_text(data, f):
    """The fitted equation written out.  Each kernel is a quadratic in the lag a: in months on the
    calendar axis, in thousands of degree-days on the degree-day axis."""
    from numpy.polynomial import legendre as L
    spec = f["spec"]
    des = design(data, spec)
    R = data.S.n_basis
    H = data.S.harmonics if spec.terms else data.S.reference_harmonics
    names = [""] + [f"{fn}({2*k} pi phi)" for k in range(1, H + 1) for fn in ("sin", "cos")]
    if data.S.trend:
        names.append("yr")
    if len(names) != len(f["gamma"]):
        raise ValueError(f"{len(f['gamma'])} baseline coefficients but {len(names)} baseline names")
    base = " ".join(f"{v:+.4g}" + (f" {nm}" if nm else "") for v, nm in zip(f["gamma"], names))
    lines = [f"log mu(t) = log(N(t)/1e5) {base}"]
    if H:
        lines.append("            (phi = fraction of the year at mid-month)")
    if data.S.trend:
        lines.append(f"            (yr = years since {pd.Timestamp(data.S.trend_zero):%d %b %Y} at mid-month: the "
                     f"linear trend; growth factor exp({f['gamma'][-1]:+.4g}) = {np.exp(f['gamma'][-1]):.3f} a year)")
    on_dd = spec.axis == "degree-day"
    for j, d in enumerate(des.drivers):
        xi = f["xi"][j*R:(j + 1)*R]
        b = des.blocks[d]
        if not np.any(xi):
            lines.append(f"   K_{d}: removed by the sparsity step")
            continue
        scale, unit = (1.0, "months") if b["unit"] == "months" else (1000.0, "1000 degree-days")
        lo, hi = b["lo"], b["hi"]
        # Legendre series in x = 2(a scale - lo)/(hi - lo) - 1  ->  ordinary polynomial in a
        coef = _compose(L.leg2poly(xi), -2*lo/(hi - lo) - 1, 2*scale/(hi - lo))
        poly = " ".join(f"{c:+.4g}" + ("" if p == 0 else (" a" if p == 1 else f" a^{p}")) for p, c in enumerate(coef))
        arg = "s(t, a)" if on_dd else "t - a"
        lines.append(f"   + int K_{d}(a) {d}({arg}) da,   K_{d}(a) = {poly}   "
                     f"(a in {unit}, {lo/scale:.4g} <= a <= {hi/scale:.4g})")
    lines.append(f"cases(t) ~ NegBin(mu(t), alpha = {f['alpha']:.4g})")
    if des.drivers:
        lines += ["where"] + [f"   {d:<3} = {_describe(data, spec, d)}" for d in des.drivers]
    if des.drivers and on_dd:
        lines += [f"   C   = the degree-day clock: cumulative degree-days above {spec.t_base:g} C, plus "
                  f"{data.S.clock_floor:g} a day (so it never stops)",
                  "   s(t, a) = C^-1( C(t - d) - 1000 a ): the day at which the clock stood 1000 a degree-days "
                  "below its reading at t - d; d = 0, and d = 30 days for c",
                  "   (each integral is a sum over days, each day weighted by its own degree-days: library.py)"]
    elif des.drivers:
        lines.append("   (each integral is a trapezoid sum over days; for c the lag starts one month back)")
    return "\n".join(lines)


def _describe(data, spec, d):
    """One line on what driver d is."""
    weather = ("departure from its day-of-year mean, standardised" if data.S.weather_anomaly
               else "standardised")
    return {"c": "log incidence rate per 100,000 (monthly values interpolated between month midpoints, "
                 "never past the previous month's midpoint: read only from months before t)",
            "A": f"exp({spec.omega:g} T), T the daily mean temperature (C); {weather}",
            "Dc": f"degree-days above {spec.t_base:g} C over the past 365 days; {weather}",
            "W": f"winter cold, max(0, -daily minimum temperature); {weather}",
            "Nq": "simulated infected questing nymphs (Wu et al. 2013 model), standardised",
            "Na": "simulated infected questing adults (Wu et al. 2013 model), standardised"}[d]


def _compose(poly, c0, s):
    """Coefficients in a of sum_p poly[p] (s a + c0)^p."""
    out = np.zeros(len(poly))
    for p, cp in enumerate(poly):
        term = np.array([1.0])
        for _ in range(p):
            term = np.convolve(term, [c0, s])
        out[:len(term)] += cp*term
    return out
