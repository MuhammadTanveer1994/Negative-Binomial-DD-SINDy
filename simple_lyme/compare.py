"""Comparing forecasts on the same months.

skill(model vs reference) = 100 (1 - RMSE_model / RMSE_reference)   (positive: the model is better)
95% interval: circular moving-block bootstrap of the monthly errors (12-month blocks).
p-value: Diebold-Mariano test of the squared errors (Harvey-Leybourne-Newbold correction,
Bartlett long-run variance up to the forecast horizon h = 6).
"A demonstrated advantage" needs the whole interval above zero AND p < 0.05.

The DM test assumes errors of forecasts h or fewer months ahead.  On the rolling-origin months
(CV, nested CV, rolling validation) that holds.  The one-origin validation forecasts run 1 to 42
months ahead from one origin, so there the p-value is descriptive only (column "DM p
(descriptive)") and no advantage is declared.  A p close to 0.05 (e.g. 0.054) is not a clear
result either way.
"""
import numpy as np
import pandas as pd
from scipy import stats


def rmse(y, mu):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(mu, float))**2)))


def mae(y, mu):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(mu, float))))


def skill_interval(y, mu, mu_ref, block=12, n_boot=2000, seed=0):
    y, mu, mu_ref = (np.asarray(v, float) for v in (y, mu, mu_ref))
    e, e0 = (y - mu)**2, (y - mu_ref)**2
    n = len(y)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        starts = rng.integers(0, n, int(np.ceil(n/block)))
        idx = np.concatenate([np.arange(s, s + block) % n for s in starts])[:n]
        out.append(100*(1 - np.sqrt(e[idx].mean())/np.sqrt(e0[idx].mean())))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def dm_test(y, mu, mu_ref, h=6):
    """Diebold-Mariano p-value (two-sided) for equal squared-error loss."""
    y, mu, mu_ref = (np.asarray(v, float) for v in (y, mu, mu_ref))
    d = (y - mu)**2 - (y - mu_ref)**2
    n = len(d)
    dbar = d.mean()
    g = [np.sum((d[k:] - dbar)*(d[:n - k] - dbar))/n for k in range(min(h, n - 1))]
    var = (g[0] + 2*sum((1 - k/h)*g[k] for k in range(1, len(g))))/n
    if var <= 0:
        return np.nan
    stat = dbar/np.sqrt(var)*np.sqrt((n + 1 - 2*h + h*(h - 1)/n)/n)
    return float(2*stats.t.sf(abs(stat), n - 1))


def comparison_table(y, forecasts, focus, block=12, n_boot=2000, h=6, seed=0, dm_valid=True):
    """One row per forecast: RMSE, MAE, and the skill of `focus` against it with interval and p.
    dm_valid=False (one-origin forecasts of many leads): the p-value is labelled descriptive and
    no advantage is declared."""
    rows = []
    pcol = "DM p" if dm_valid else "DM p (descriptive)"
    for name, mu in forecasts.items():
        r = dict(forecast=name, rmse=rmse(y, mu), mae=mae(y, mu))
        if name != focus:
            lo, hi = skill_interval(y, forecasts[focus], mu, block, n_boot, seed)
            r.update({f"skill of {focus} (%)": 100*(1 - rmse(y, forecasts[focus])/rmse(y, mu)),
                      "95% low": lo, "95% high": hi, pcol: dm_test(y, forecasts[focus], mu, h)})
            r["advantage demonstrated"] = bool(lo > 0 and r[pcol] < 0.05) if dm_valid else None
        rows.append(r)
    return pd.DataFrame(rows)


def error_shares(dates, y, mu, top=5):
    """The months that carry most of the squared error of a forecast: share of the total, largest
    first, with the running total."""
    e = (np.asarray(y, float) - np.asarray(mu, float))**2
    t = pd.DataFrame(dict(Date=pd.to_datetime(np.asarray(dates)), observed=np.asarray(y, float),
                          mu=np.asarray(mu, float), squared_error=e, share=e/e.sum()))
    t = t.sort_values("share", ascending=False).head(top).reset_index(drop=True)
    t["cumulative_share"] = t["share"].cumsum()
    return t
