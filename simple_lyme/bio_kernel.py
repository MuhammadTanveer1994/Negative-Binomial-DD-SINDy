"""The biological kernel: a comparator whose few parameters have a biological meaning.

Cases follow bites by infected questing ticks, weighted by how much people are outdoors, and
delayed from the bite to the report:

    mu(t) = N(t)/1e5 x exp(b0) x H(t) x cbar(t)^kappa
    H(t)  = sum over a = 0 ... 365 days of  g(a) [J_N(t-a) + r J_A(t-a)] E(t-a)
    E(s)  = exp(omega (T(s) - 20 C))            people outdoors, rising with temperature
    g(a)  = gamma density with mean m days and shape k (bite -> rash -> care -> report)

J_N, J_A  simulated active infected questing nymphs and adults (the adults scaled to the nymphs'
          mean level, so r is the weight of an adult relative to a nymph at those levels)
cbar(t)   mean incidence rate 7-18 months before t: last season's infection cycle and the size
          of the endemic area, which no denominator measures; known at a 6-month origin

Four parameters (m, k, omega, r) are fitted by negative-binomial maximum likelihood
(Nelder-Mead), b0 and kappa by NB regression inside every evaluation.  There is no seasonal
term: the season has to come from the ticks, the temperature and the delay.  The control
"no ticks" replaces J_N + r J_A by 1; the ticks earn their place only if the full model beats
the control on the same folds.  The model is a comparator: it never enters the selection.
"""
import numpy as np
import pandas as pd
from scipy import optimize, stats

from .data import m0_alpha
from .glm import nb_fit, nb_loglik
from .parallel import get_data, pmap

BOUNDS = dict(m=(3.0, 120.0), k=(1.0, 20.0), omega=(0.0, 0.15), log_r=(-8.0, 4.0))
STARTS = ((18.0, 6.0, 0.04, -2.3), (31.5, 3.3, 0.018, 0.0), (10.0, 10.5, 0.007, -4.6))


def _sig(x):
    return 1/(1 + np.exp(-np.clip(x, -40, 40)))


def unpack(u, ticks=True):
    m = BOUNDS["m"][0] + (BOUNDS["m"][1] - BOUNDS["m"][0])*_sig(u[0])
    k = BOUNDS["k"][0] + (BOUNDS["k"][1] - BOUNDS["k"][0])*_sig(u[1])
    omega = BOUNDS["omega"][1]*_sig(u[2])
    log_r = float(np.clip(u[3], *BOUNDS["log_r"])) if ticks else -np.inf
    return dict(m=m, k=k, omega=omega, log_r=log_r)


def pack(p, ticks=True):
    def logit(x, lo, hi):
        z = min(max((x - lo)/(hi - lo), 1e-6), 1 - 1e-6)
        return np.log(z/(1 - z))
    u = [logit(p["m"], *BOUNDS["m"]), logit(p["k"], *BOUNDS["k"]), logit(p["omega"], *BOUNDS["omega"])]
    return np.array(u + ([p["log_r"]] if ticks else []), float)


def delay(m, k, a_max=365):
    """The bite-to-report delay g(a), a = 0 ... a_max days, summing to 1."""
    a = np.arange(a_max + 1, dtype=float)
    g = stats.gamma.pdf(a, k, scale=m/k)
    return g/g.sum()


def hazard(data, p, ticks=True):
    """H(t) at every month midpoint."""
    T = data.daily["T"].to_numpy(float)
    E = np.exp(p["omega"]*(np.clip(T, -40, 45) - 20.0))
    if ticks:
        jn = data.ticks["active_infected_nymphs"].to_numpy(float)
        ja = data.ticks["active_infected_adults"].to_numpy(float)
        ref = data.ref_days
        ja = ja*jn[ref].mean()/max(ja[ref].mean(), 1e-300)            # adults on the nymphs' scale
        X = (jn + np.exp(p["log_r"])*ja)*E
    else:
        X = E
    Hd = np.convolve(X, delay(p["m"], p["k"]))[:len(X)]               # Hd[d] = sum_a g(a) X(d - a)
    return Hd[data.months["day"].to_numpy()]


def cbar(rate, i):
    """Mean incidence rate of months i-18 ... i-7."""
    return float(np.mean(rate[max(i - 18, 0):i - 6]))


def _design(data, rows, H, rate):
    cb = np.array([cbar(rate, i) for i in rows])
    Zb = np.column_stack([np.ones(len(rows)), np.log(np.maximum(cb, 1e-3))])
    return Zb, data.offset[rows] + np.log(np.maximum(H[rows], 1e-300))


def fit_bio(data, rows, alpha, ticks=True):
    """Maximum-likelihood fit to the given months."""
    rows = np.asarray(rows, int)
    y, rate = data.y[rows], data.months["rate"].to_numpy(float)

    def nll(u):
        p = unpack(u if ticks else np.r_[u, 0.0], ticks)
        H = hazard(data, p, ticks)
        if not np.all(np.isfinite(H[rows])) or np.any(H[rows] <= 0):
            return 1e12
        Zb, off = _design(data, rows, H, rate)
        _, mu = nb_fit(y, Zb, off, alpha)
        v = -float(np.sum(nb_loglik(y, mu, alpha)))
        return v if np.isfinite(v) else 1e12

    best = None
    for st in STARTS[:data.S.bio_starts]:
        u0 = pack(dict(zip(("m", "k", "omega", "log_r"), st)), ticks)
        r = optimize.minimize(nll, u0, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-4, fatol=1e-6))
        if best is None or r.fun < best.fun:
            best = r
    p = unpack(best.x if ticks else np.r_[best.x, 0.0], ticks)
    H = hazard(data, p, ticks)
    Zb, off = _design(data, rows, H, rate)
    beta, _ = nb_fit(y, Zb, off, alpha)
    return dict(p=p, b0=float(beta[0]), kappa=float(beta[1]), ticks=ticks, nll=float(best.fun),
                converged=bool(best.success), H=H)


def forecast_bio(data, model, rows, origin):
    """Forecast `rows` from month `origin`; after the origin cbar reads the model's own forecasts."""
    rows = np.asarray(rows, int)
    rate = data.months["rate"].to_numpy(float).copy()
    pop = np.exp(data.offset)
    out = {}
    for i in range(origin + 1, rows.max() + 1):
        mu = np.exp(data.offset[i] + np.log(model["H"][i]) + model["b0"]
                    + model["kappa"]*np.log(max(cbar(rate, i), 1e-3)))
        out[i] = mu
        rate[i] = mu/pop[i]                                             # the forecast becomes history
    return np.array([out[i] for i in rows])


def _bio_fold(S, k, ticks):
    data = get_data(S)
    fo = data.folds[k]
    m = fit_bio(data, fo.train, m0_alpha(data, fo.train), ticks)
    return pd.DataFrame(dict(row=fo.test, fold=k, y=data.y[fo.test], mu=forecast_bio(data, m, fo.test, fo.origin)))


def bio_cv(data, ticks=True):
    """Rolling-origin CV (folds in parallel); every fold uses a dispersion estimated from its own
    training months."""
    parts = pmap(_bio_fold, [(data.S, k, ticks) for k in range(len(data.folds))], data.S, "bio CV")
    return pd.concat(parts, ignore_index=True)


def bio_validation(data, model):
    """One forecast from the end of training, and rolling 6-month origins (parameters fixed)."""
    val = data.validation_rows
    origin = int(val[0] - 1)
    one = forecast_bio(data, model, val, origin)
    roll = np.concatenate([forecast_bio(data, model, val[s:s + data.S.horizon], int(val[s] - 1))
                           for s in range(0, len(val), data.S.horizon)])
    return pd.DataFrame(dict(Date=data.months["Date"].iloc[val].to_numpy(), observed=data.y[val],
                             one_origin=one, rolling=roll))


def parameter_table(model):
    """The fitted parameters; at_bound marks a nonlinear parameter that ended on (within 0.1% of
    the range of) one of its BOUNDS."""
    p = model["p"]

    def at_bound(name, v):
        lo, hi = BOUNDS[name]
        return bool(min(v - lo, hi - v) <= 1e-3*(hi - lo))
    rows = [("delay mean m (days)", p["m"], at_bound("m", p["m"])),
            ("delay shape k", p["k"], at_bound("k", p["k"])),
            ("mode of the delay (days)", max(p["m"]*(p["k"] - 1)/p["k"], 0.0), False),
            ("outdoor sensitivity omega (per C)", p["omega"], at_bound("omega", p["omega"])),
            ("elasticity on last season's incidence kappa", model["kappa"], False),
            ("intercept b0", model["b0"], False)]
    if model["ticks"]:
        rows.insert(4, ("adult weight r (adults on the nymphs' scale)", float(np.exp(p["log_r"])),
                        at_bound("log_r", p["log_r"])))
    return pd.DataFrame(rows, columns=["quantity", "value", "at_bound"])
