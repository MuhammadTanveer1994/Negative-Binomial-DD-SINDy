"""The memory library of DD-SINDy: one block of columns per driver.

A kernel is quadratic in the lag, K(a) = sum_r xi_r P_r(a), written with the Legendre polynomials
P_r (degree 0, 1, 2) rescaled to the kernel's window.  Each memory term is the integral of the
kernel against the driver's past; the library holds that integral for each P_r, so the model is
linear in xi and fitting xi by regression fits the kernel.

Calendar axis      int_{d}^{sigma} K(a) x(t - a) da,  a in months, d = 0 (for c: one month,
                   30 days).  Computed with the trapezoid rule on daily nodes: the days t - d,
                   ..., t - sigma, each weighted 1/30.44 month, the two end days half that.
Degree-day axis    int_0^{sigma_DD} K(a) x(s(t, a)) da,  a in thousands of degree-days, where
                   s(t, a) is the day at which the degree-day clock C stood 1000 a below
                   C(t - d):  s(t, a) = C^-1(C(t - d) - 1000 a).  C adds max(T - T_b, 0) + 0.5
                   every day (data.clock), sigma_DD = sigma x one year of warmth.  Computed as a
                   sum over the days back from t - d: day s enters with weight = its own
                   degree-days / 1000 (the stretch of the a-axis it covers) and with the kernel
                   read at the near end of that stretch, a(s) = (C(t - d) - C(s))/1000.  Every
                   day with a(s) <= sigma_DD is counted whole, so the sum over-integrates the
                   window by up to one day's degree-days at its far end (at most about 0.3% here;
                   checks.quadrature_check measures it).
Incidence c        read only from months BEFORE t: d = 30 days, and the monthly log rates are
                   interpolated between month midpoints but never past the previous month's
                   midpoint.  The block is linear in the monthly log rates (weights W), so a
                   forecast can feed its own predictions back in (model.forecast).

Settings.quadrature = "exact" replaces the daily sums by the exact integral of each P_r over
each day's own stretch of the lag axis (the driver held constant within a day), cut at the
window's ends.  checks.quadrature_check refits the selected model that way: if the scores and the
kernels barely move, the daily sum is a faithful stand-in for the continuous integral.
"""
import numpy as np
from numpy.polynomial import legendre as L

from .data import DPM


def legendre(a, lo, hi, R):
    """Legendre polynomials P_0 .. P_{R-1} of the lag, rescaled from [lo, hi] to [-1, 1]."""
    x = 2*(np.asarray(a, float) - lo)/max(hi - lo, 1e-12) - 1
    return np.stack([L.legval(x, [0]*r + [1]) for r in range(R)], axis=-1)


def nodes(data, axis, sigma, t_base, incidence):
    """The days every month's kernel reads.

    Returns days (n x K, may lie before the record), lag (K on the calendar axis, n x K on the
    degree-day axis; in degree-days there), weight (n x K; zero outside the window), the window
    [lo, hi] and a mask of the months whose whole window lies inside the record."""
    t = data.months["day"].to_numpy()
    first_mid = t[0] if incidence else 0                 # earliest day the driver exists
    shift = int(round(DPM)) if incidence else 0          # the incidence memory starts a month back
    if axis == "calendar":
        j = np.arange(shift, int(round(sigma*DPM)) + 1)
        days = t[:, None] - j[None, :]
        w = np.full(len(j), 1/DPM)
        w[0] = w[-1] = 0.5/DPM                           # trapezoid rule
        complete = days[:, -1] >= first_mid
        return days, j/DPM, np.broadcast_to(w, days.shape), j[0]/DPM, j[-1]/DPM, complete
    DD, rate, year = data.clock(t_base)
    sigma_dd = sigma*year
    t0 = t - shift
    t0c = np.clip(t0, 0, len(DD) - 1)
    need = DD[t0c] - sigma_dd                            # the clock reading where the window ends
    first = np.searchsorted(DD, need, side="left")      # earliest day inside the window
    K = int(np.max(t0 - first)) + 2
    days = t0[:, None] - np.arange(K)[None, :]
    dc = np.clip(days, 0, len(DD) - 1)
    lag = DD[t0c][:, None] - DD[dc]                      # degree-days between day s and the clock start
    inside = (lag <= sigma_dd) & (days >= 0)
    weight = np.where(inside, rate[dc]/1000.0, 0.0)     # da in thousands of degree-days
    complete = (need >= DD[0]) & (first >= first_mid) & (t0 >= 0)
    return days, lag, weight, 0.0, sigma_dd, complete


def quadrature_weights(axis, lag, weight, lo, hi, R, exact=False):
    """WB[..., r]: the weight of each day in column r (n x K x R, or 1 x K x R on the calendar
    axis).  exact=False: the daily sums of the module docstring; exact=True: each P_r integrated
    exactly over the day's own stretch of the lag axis, cut at the window's ends."""
    weight = np.asarray(weight, float)
    lag = np.asarray(lag, float)
    if not exact:
        B = legendre(lag, lo, hi, R)
        return weight[..., None]*(B if B.ndim == 3 else B[None, :, :])
    if axis == "calendar":                              # day j stands for lags (j -/+ 0.5) days
        a1, a2, unit = lag - 0.5/DPM, lag + 0.5/DPM, 1.0
        a1, a2 = a1[None, :], a2[None, :]
    else:                                               # day s covers [a(s), a(s) + its degree-days]
        a1, a2, unit = lag, lag + weight*1000.0, 1000.0
    a1, a2 = np.clip(a1, lo, hi), np.clip(a2, lo, hi)
    x1, x2 = (2*(v - lo)/max(hi - lo, 1e-12) - 1 for v in (a1, a2))
    out = []
    for r in range(R):
        Q = L.legint([0]*r + [1])                       # antiderivative of P_r
        out.append((L.legval(x2, Q) - L.legval(x1, Q))*(hi - lo)/2/unit)
    WB = np.stack(out, axis=-1)
    return np.where((weight > 0)[..., None] if weight.ndim == WB.ndim - 1 else 1.0, WB, 0.0)


def incidence_weights(data, days, WB):
    """W[r, i, m]: the weight of month m's log rate in column r of month i."""
    mid = data.months["day"].to_numpy()
    n, K = days.shape
    R = WB.shape[-1]
    WB = np.broadcast_to(WB, (n, K, R))
    prev = np.r_[mid[0] - 1, mid[:-1]]                  # midpoint of the month before each month
    s = np.minimum(days, prev[:, None])                  # never later than the previous month
    m = np.searchsorted(mid, s, side="right") - 1        # month whose midpoint is at or before s
    ok = (m >= 0) & np.any(WB != 0, axis=-1)
    m = np.clip(m, 0, n - 1)
    m1 = np.minimum(m + 1, n - 1)
    gap = np.maximum(mid[m1] - mid[m], 1)
    theta = np.where(m1 > m, (s - mid[m])/gap, 0.0)     # linear interpolation between midpoints
    rows = np.repeat(np.arange(n), K).reshape(n, K)
    W = np.zeros((R, n*n))
    for r in range(R):
        wb = np.where(ok, WB[..., r], 0.0)
        np.add.at(W[r], (rows*n + m).ravel(), (wb*(1 - theta)).ravel())
        np.add.at(W[r], (rows*n + m1).ravel(), (wb*theta).ravel())
    return W.reshape(R, n, n)


def block(data, driver, axis, sigma, omega=0.0, t_base=0.0):
    """The library block of one driver (cached in data.cache)."""
    exact = data.S.quadrature == "exact"
    key = ("block", driver, axis, float(sigma), float(omega) if driver == "A" else 0.0,
           float(t_base) if (axis == "degree-day" or driver == "Dc") else 0.0) + (("exact",) if exact else ())
    if key in data.cache:
        return data.cache[key]
    R = data.S.n_basis
    days, lag, weight, lo, hi, complete = nodes(data, axis, sigma, t_base, driver == "c")
    WB = quadrature_weights(axis, lag, weight, lo, hi, R, exact)
    W = None
    if driver == "c":
        W = incidence_weights(data, days, WB)
        theta = np.einsum("rim,m->ir", W, data.log_rate)
    else:
        x = data.driver(driver, omega, t_base)
        X = x[np.clip(days, 0, len(x) - 1)]
        theta = np.einsum("ikr,ik->ir", np.broadcast_to(WB, X.shape + (R,)), X)
    out = dict(theta=theta, W=W, lo=lo, hi=hi, complete=complete,
               unit="months" if axis == "calendar" else "degree-days")
    data.cache[key] = out
    return out


def window_coverage(data, axis, sigma, t_base, incidence=False):
    """Sum of the daily weights of every month's window divided by the window's length: 1 for an
    exact rule; above 1 where the degree-day sum counts its last day whole."""
    days, lag, weight, lo, hi, complete = nodes(data, axis, sigma, t_base, incidence)
    total = np.asarray(np.broadcast_to(weight, days.shape)).sum(1)
    length = (hi - lo)/(1.0 if axis == "calendar" else 1000.0)
    return total/length, complete


def history_complete(data):
    """Months whose windows lie inside the record for the WIDEST window searched, on every axis
    and base temperature: one common set of fitted months for every model."""
    S = data.S
    ok = np.ones(len(data.months), bool)
    ok[0] = False                                        # the first month has no past incidence
    for axis in S.axes:
        sigma = max(S.sigma_months) if axis == "calendar" else max(S.sigma_warmth_years)
        for tb in (S.t_base if axis == "degree-day" else S.t_base[:1]):
            for inc in (True, False):
                ok &= nodes(data, axis, sigma, tb, inc)[-1]
    return ok


def kernel_curve(xi, lo, hi, n=200):
    """K(a) = sum_r xi_r P_r(a) on its window."""
    a = np.linspace(lo, hi, n)
    return a, legendre(a, lo, hi, len(xi)) @ np.asarray(xi, float)
