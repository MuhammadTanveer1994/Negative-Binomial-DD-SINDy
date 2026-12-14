"""The distributed-lag benchmark and the simple comparators.

The module, files and figures call the benchmark "DLNM" (dlnm_*).  Strictly it is a
DLM: a distributed-lag model LINEAR in the exposure, with a natural-spline lag structure - the
special case of a DLNM whose exposure-response is a straight line.

    log mu(t) = log(N(t)/1e5) + b0 + sum_{k=1}^{2} [g_k sin(2 pi k phi) + d_k cos(2 pi k phi)]
                + sum_{l=0}^{12} w(l) x(t - l)
    w(l) = sum_j theta_j B_j(l)      natural cubic spline in the lag, 4 basis functions

x is ONE pre-declared monthly exposure (Settings.dlnm_exposure; by default the monthly maximum
of the daily maximum temperature, chosen by a screen of 14 candidate exposures in an earlier version
of this analysis, so it is pre-declared here), as a departure from its
month-of-year mean over the reference years.  The baseline is M0's: offset, intercept and
S.reference_harmonics (2) seasonal pairs, whatever baseline the DD-SINDy memory models use.  The
DLM has a memory of the exposure (lags 0-12) but none of past incidence.  With Settings.trend = False (the
default, the pre-declared DLM) its baseline has no trend; with trend = True M0's baseline - and so the DLM's -
has the linear trend (the sensitivity analysis).  Nothing is
chosen from the data, and each CV fold estimates its own NB dispersion from its training months,
so the cross-validation of this model is already free of selection: it needs no nested loop.

Comparators: M0 (season only - model.Spec()), the seasonal naive forecast (the count 12 months
earlier: it reads past counts) and SARIMAX(1,0,0)(1,1,0)_12 on log(1 + cases) with the exposure
as a regressor (statsmodels; skipped if it is not installed).

The optional arguments (another exposure, lag window or spline size, a replacement exposure
series) are used only by the sensitivity checks behind the figures (extras.py).
"""
import warnings

import numpy as np
import pandas as pd

from .data import m0_alpha
from .glm import nb_fit

MAX_MISSING_DAYS = 3                # days a month may miss and still give a monthly exposure

EXPOSURES = {                       # name: (daily column, monthly summary, label)
    "max_of_daily_max": ("Tmax", "max", "monthly max of the daily max temperature (C)"),
    "mean_of_daily_max": ("Tmax", "mean", "monthly mean of the daily max temperature (C)"),
    "mean_temp": ("T", "mean", "monthly mean temperature (C)"),
    "mean_of_daily_min": ("Tmin", "mean", "monthly mean of the daily min temperature (C)"),
    "degree_days_4C": ("dd4", "sum", "degree-days above 4 C in the month"),
    "cold_days": ("cold", "sum", "days with a minimum below 0 C"),
}


# ---- the exposure -------------------------------------------------------------------------------
def monthly_exposure(data, how=None):
    """The monthly exposure: raw values and the departure from the month-of-year mean."""
    d = data.daily.copy()
    d["month"] = d["Date"].dt.to_period("M").dt.to_timestamp()
    d["dd4"] = np.maximum(d["T"] - 4.0, 0.0)
    d["cold"] = (d["Tmin"] < 0).astype(float)
    col, agg, _ = EXPOSURES[how or data.S.dlnm_exposure]
    g = d.groupby("month")
    raw = g[col].agg(agg)
    n_days = g.size()
    in_month = g["Date"].first().dt.days_in_month
    # A month counts when it misses at most MAX_MISSING_DAYS days (the last month of the record can end a
    # day or two early, e.g. weather to 30 Aug 2026); a monthly sum is scaled up to the whole month.
    full = n_days >= in_month - MAX_MISSING_DAYS
    if agg == "sum":
        raw = raw*in_month/n_days
    m = pd.DataFrame({"Date": raw.index, "raw": raw.to_numpy()})[full.to_numpy()].reset_index(drop=True)
    ref = m["Date"] <= pd.Timestamp(data.S.reference_end)
    clim = m[ref].groupby(m["Date"].dt.month)["raw"].mean()
    m["anomaly"] = m["raw"] - m["Date"].dt.month.map(clim).to_numpy()
    return m


def natural_spline_basis(x, knots):
    """Natural cubic spline basis with an intercept (Hastie, Tibshirani & Friedman, eq. 5.4-5.5):
    len(knots) functions; linear beyond the boundary knots."""
    x = np.asarray(x, float)
    k = np.asarray(knots, float)
    K = len(k)

    def d(j):
        return (np.maximum(x - k[j], 0)**3 - np.maximum(x - k[K - 1], 0)**3)/(k[K - 1] - k[j])
    cols = [np.ones_like(x), x] + [d(j) - d(K - 2) for j in range(K - 2)]
    return np.column_stack(cols)


def lag_basis(S, max_lag=None, df=None):
    max_lag = S.dlnm_max_lag if max_lag is None else max_lag
    df = S.dlnm_lag_df if df is None else df
    lags = np.arange(max_lag + 1, dtype=float)
    knots = np.linspace(0, max_lag, df)                              # 0, 4, 8, 12 for df = 4
    return lags, natural_spline_basis(lags, knots)


def crossbasis(data, exposure=None, max_lag=None, df=None, x=None):
    """For every case month: sum_l x(t - l) B_j(l), j = 1..df (n_months x df).  x: a monthly
    anomaly series indexed by month (default: the exposure's own anomaly)."""
    if x is None:
        m = monthly_exposure(data, exposure)
        x = pd.Series(m["anomaly"].to_numpy(), index=m["Date"])
    lags, B = lag_basis(data.S, max_lag, df)
    dates = data.months["Date"]
    L = np.column_stack([x.reindex(dates - pd.DateOffset(months=int(l))).to_numpy() for l in lags])
    return L @ B                                                        # NaN where a lag is missing


# ---- the DLM ----------------------------------------------------------------------------------------
def fit_dlnm(data, rows, alpha=None, cb=None, y=None, max_lag=None, df=None):
    cb = crossbasis(data, max_lag=max_lag, df=df) if cb is None else cb
    rows = np.asarray(rows, int)
    alpha = data.alpha if alpha is None else alpha
    y = data.y if y is None else np.asarray(y, float)
    mean, sd = cb[rows].mean(0), cb[rows].std(0)                        # standardised on these rows
    X = np.hstack([data.Z_season[rows], (cb[rows] - mean)/sd])
    beta, mu, cov = nb_fit(y[rows], X, data.offset[rows], alpha, return_cov=True)
    lags, B = lag_basis(data.S, max_lag, df)
    return dict(beta=beta, cov=cov, mean=mean, sd=sd, nz=data.Z_season.shape[1], cb=cb, lags=lags, B=B,
                alpha=alpha, rows=rows)


def predict_dlnm(data, f, rows, cb=None):
    rows = np.asarray(rows, int)
    cb = f["cb"] if cb is None else cb
    X = np.hstack([data.Z_season[rows], (cb[rows] - f["mean"])/f["sd"]])
    return np.exp(np.clip(data.offset[rows] + X @ f["beta"], -30, 30))


def dlnm_cv(data, cb=None):
    """Rolling-origin CV; every fold uses a dispersion estimated from its own training months."""
    cb = crossbasis(data) if cb is None else cb
    out = []
    for k, fo in enumerate(data.folds):
        a = m0_alpha(data, fo.train)
        f = fit_dlnm(data, fo.train, a, cb=cb)
        out.append(pd.DataFrame(dict(row=fo.test, fold=k, y=data.y[fo.test], mu=predict_dlnm(data, f, fo.test),
                                     alpha=a)))
    return pd.concat(out, ignore_index=True)


def lag_response(data, f, cov=None):
    """w(l) per unit of the exposure anomaly (log rate ratio per degree), its 95% interval and the
    cumulative effect.  cov: another covariance of the coefficients (e.g. HAC)."""
    lags, B = f["lags"], f["B"]
    nz = f["nz"]
    theta = f["beta"][nz:]/f["sd"]                                     # back to exposure units
    C = (f["cov"] if cov is None else cov)[nz:, nz:]/np.outer(f["sd"], f["sd"])
    w = B @ theta
    se = np.sqrt(np.einsum("lj,jk,lk->l", B, C, B))
    Bc = np.cumsum(B, axis=0)
    cum = Bc @ theta
    se_cum = np.sqrt(np.einsum("lj,jk,lk->l", Bc, C, Bc))
    return pd.DataFrame(dict(lag=lags, w=w, low95=w - 1.96*se, high95=w + 1.96*se,
                             cumulative=cum, cum_low95=cum - 1.96*se_cum, cum_high95=cum + 1.96*se_cum))


# ---- the simple comparators -------------------------------------------------------------------------
def seasonal_naive(data, rows, origin):
    """The count 12 months earlier; after the origin a month more than 12 months ahead reads the
    naive forecast itself (one-origin); with origin = row - 1 it is the updated naive forecast."""
    y = data.y.copy()
    y[origin + 1:] = np.nan
    for i in range(origin + 1, int(np.max(rows)) + 1):
        y[i] = y[i - 12]
    return y[np.asarray(rows, int)]


def sarimax_forecast(data, rows, origin, exposure=None):
    """SARIMAX(1,0,0)(1,1,0)_12 with a constant on log(1 + cases), the raw monthly exposure as a
    regressor (treated as known), fitted to every month up to the origin, back-transformed with
    the smearing estimator.  None if statsmodels is not installed."""
    try:
        from statsmodels.tsa.statespace.sarimax import SARIMAX
    except ImportError:
        return None
    exposure = monthly_exposure(data) if exposure is None else exposure
    x = pd.Series(exposure["raw"].to_numpy(), index=exposure["Date"]).reindex(data.months["Date"]).to_numpy()
    rows = np.asarray(rows, int)
    tr = np.arange(0, origin + 1)
    te = np.arange(origin + 1, rows.max() + 1)
    ly = np.log1p(data.y[tr])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = SARIMAX(ly, exog=x[tr, None], order=(1, 0, 0), seasonal_order=(1, 1, 0, 12), trend="c",
                      enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        fc = np.asarray(res.forecast(steps=len(te), exog=x[te, None]), float)
    resid = np.asarray(res.resid, float)
    resid = resid[np.isfinite(resid)][-len(ly)//2:]
    pred = np.array([np.mean(np.expm1(f + resid)) for f in fc])          # smearing
    pred = np.clip(pred, 0, 20*max(data.y[tr].max(), 1))
    return pred[np.searchsorted(te, rows)]
