"""The extra analyses behind the figures.  None of them feeds back into the main
analysis: they describe the models it chose.  figure_data.py runs them and writes the results.

DD-SINDy
  all_candidates        every ladder candidate fitted to all training months: in-sample fit,
                        CV forecasts, validation forecasts (one origin and rolling), feedback gain
  free_running          the selected model as ONE recursion from its first fitted month to the
                        end of the record (its own forecasts are the incidence memory throughout)
  weather_unknown       forecasts with the weather after the origin replaced by its climatology
                        or by earlier years (analogs); the tick model is re-run on that weather
  recovery_check        counts simulated from the fitted selected model and refitted: are its
                        kernels recovered?
  planted_kernel        a kernel of known shape and size planted on the activity driver: how
                        often is it detected, and how well are its shape and mean lag recovered?
  more_nulls            phase-randomised drivers; year-shuffled drivers with the lag axis and the
                        settings re-selected on the shuffled data
  tick_identifiability  which tick-model parameters the monthly cases can inform through the model
  bio_profiles          the biological kernel's delays and its hazard by stage and month
DLM
  dlnm_bands            the lag response with model-based, HAC and block-bootstrap intervals
  dlnm_exposures        the same DLM with each candidate exposure (a sensitivity, not a screen)
  dlnm_lag_sensitivity  lag window and spline size
  dlnm_learning_curve   score on a fixed holdout against the number of training months
  dlnm_nulls            year-permuted and phase-randomised exposure
  dlnm_planted          a lag response of known shape and size planted in simulated counts
  dlnm_weather_unknown  forecasts with the exposure after the origin replaced
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import bio_kernel as bio
from . import dlnm
from .checks import year_shuffle
from .compare import rmse
from .data import Data, anomaly, m0_alpha
from .glm import nb_fit, nb_loglik, sparse_nb_fit
from .library import kernel_curve, nodes
from .model import Spec, baseline, cv, cv_rmse, design, fit, forecast, in_sample
from .parallel import get_data, n_workers, pmap
from .search import search, spec_of
from .ticks import simulate_ticks


def nb_interval(mu, alpha, level=0.95):
    """Central prediction interval of NegBin(mu, alpha)."""
    n = 1.0/np.maximum(np.asarray(alpha, float), 1e-9)
    p = n/(n + np.asarray(mu, float))
    q = (1 - level)/2
    return stats.nbinom.ppf(q, n, p), stats.nbinom.ppf(1 - q, n, p)


def _nb_draw(rng, mu, alpha):
    r = 1.0/max(alpha, 1e-9)
    mu = np.asarray(mu, float)
    return np.asarray(rng.negative_binomial(r, r/(r + mu)), float)


# =========================================================================================== DD-SINDy
def feedback_gain(data, f, des, rows):
    """G(t): the change in log mu(t) when every past log incidence rate rises by one unit (the sum of
    the incidence kernel's weights on the past months).  0 for a model without incidence memory."""
    rows = np.asarray(rows, int)
    if "c" not in des.drivers:
        return np.zeros(len(rows))
    R = data.S.n_basis
    j = des.drivers.index("c")
    W = des.blocks["c"]["W"]
    return np.einsum("rim,r->i", W[:, rows, :], f["xi"][j*R:(j + 1)*R])


def _candidate_task(S, row):
    data = get_data(S)
    spec = spec_of(row)
    des = design(data, spec)
    rows, val, H = data.fit_rows, data.validation_rows, S.horizon
    f = fit(data, spec, rows, des=des)
    one = forecast(data, f, val, int(val[0] - 1), des)
    roll = np.concatenate([forecast(data, f, val[s:s + H], int(val[s] - 1), des) for s in range(0, len(val), H)])
    cvp = cv(data, spec)
    return dict(model=row["model"], fit=in_sample(data, f, rows, des), cv_rows=cvp["row"].to_numpy(),
                cv=cvp["mu"].to_numpy(), val_one=one, val_rolling=roll, kept=", ".join(f["kept"]) or "none",
                gain=float(np.median(feedback_gain(data, f, des, rows))), n_coef=int(np.sum(f["xi"] != 0)))


def all_candidates(data, ladder):
    """Every ladder candidate at its best settings: trajectories (long table) and one row per model."""
    tasks = [(data.S, dict(r)) for _, r in ladder.iterrows()]
    res = pmap(_candidate_task, tasks, data.S, "all candidates")
    dates, y = data.months["Date"], data.y
    rows, val = data.fit_rows, data.validation_rows
    traj, table = [], []
    for r in res:
        for kind, idx, mu in (("fit", rows, r["fit"]), ("cv", r["cv_rows"], r["cv"]),
                              ("val_one", val, r["val_one"]), ("val_rolling", val, r["val_rolling"])):
            traj.append(pd.DataFrame(dict(model=r["model"], kind=kind, row=idx, Date=dates.iloc[idx].to_numpy(),
                                          y=y[idx], mu=mu)))
        table.append(dict(model=r["model"], kept=r["kept"], coefficients_kept=r["n_coef"], feedback_gain=r["gain"],
                          fit_rmse=rmse(y[rows], r["fit"]), cv_rmse=rmse(y[r["cv_rows"]], r["cv"]),
                          val_one_rmse=rmse(y[val], r["val_one"]), val_rolling_rmse=rmse(y[val], r["val_rolling"])))
    return pd.concat(traj, ignore_index=True), pd.DataFrame(table)


def free_running(data, spec, f=None, des=None):
    """One recursion from the first fitted month to the end of the record."""
    des = des or design(data, spec)
    f = f or fit(data, spec, data.fit_rows, des=des)
    start = int(data.fit_rows[0])
    rows = np.arange(start, len(data.months))
    return rows, forecast(data, f, rows, start - 1, des)


# ---- weather unknown ----------------------------------------------------------------------------------
def weather_after(daily, end_day, mode, k=0, last_day=None):
    """The daily weather with the days end_day+1 ... last_day (default: the end) replaced:
    "climatology" = the day-of-year mean of the days up to end_day; "analog" = the same calendar
    day k years earlier.  Days after last_day are never read by the forecast and stay as they are."""
    d = daily.copy()
    cols = ["T", "Tmin", "Tmax"]
    last_day = len(d) - 1 if last_day is None else min(int(last_day), len(d) - 1)
    idx = np.arange(end_day + 1, last_day + 1)
    if not len(idx):
        return d
    dates = d["Date"]
    vals = np.array(d[cols].to_numpy(float), copy=True)
    if mode == "climatology":
        doy = np.minimum(dates.dt.dayofyear.to_numpy(), 365)
        clim = pd.DataFrame(vals[:end_day + 1], columns=cols).groupby(doy[:end_day + 1]).mean()
        vals[idx] = clim.reindex(doy[idx]).to_numpy()
    else:
        src = ((dates.iloc[idx] - pd.DateOffset(years=int(k))) - dates.iloc[0]).dt.days.to_numpy()
        if np.any(src > end_day):
            raise ValueError("an analog year must lie before the origin")
        vals[idx] = vals[src]
    d[cols] = vals
    return d


def _with_weather(data, daily):
    """The same months with other daily weather: drivers, clocks and ticks rebuilt."""
    ticks = simulate_ticks(daily["Date"], daily["T"], params=data.tick_params or None)
    return Data(data.S, data.months, daily, ticks, dict(data.tick_params))


def _weather_task(S, row, protocol, origin, rows):
    data = get_data(S)
    spec = spec_of(row)
    rows = np.asarray(rows, int)
    train = data.fit_rows[data.fit_rows <= origin] if protocol == "cv" else data.fit_rows
    f = fit(data, spec, train)
    dd = data.daily["Date"]
    end_day = int(np.flatnonzero(dd <= data.months["Date"].iloc[origin] + pd.offsets.MonthEnd(0))[-1])
    last_day = int(np.flatnonzero(dd <= data.months["Date"].iloc[rows.max()] + pd.offsets.MonthEnd(0))[-1])
    kmin = max(1, int(np.ceil(len(rows)/12)))
    out = [dict(weather="known", k=0, mu=forecast(data, f, rows, origin))]
    variants = [("climatology", 0)] + [("analog", kmin + i) for i in range(S.n_analog_years)]
    for mode, k in variants:
        dv = _with_weather(data, weather_after(data.daily, end_day, mode, k, last_day))
        out.append(dict(weather=mode, k=k, mu=forecast(dv, f, rows, origin, design(dv, spec))))
    dates = data.months["Date"].iloc[rows].to_numpy()
    return pd.concat([pd.DataFrame(dict(protocol=protocol, origin=origin, weather=o["weather"], k=o["k"], row=rows,
                                        Date=dates, y=data.y[rows], mu=o["mu"])) for o in out], ignore_index=True)


def weather_unknown(data, row):
    """The selected model's CV and validation forecasts with the weather after each origin known,
    replaced by its climatology, or replaced by each of S.n_analog_years earlier years."""
    S = data.S
    val, H = data.validation_rows, S.horizon
    tasks = [(S, dict(row), "cv", fo.origin, fo.test) for fo in data.folds]
    tasks += [(S, dict(row), "val_one", int(val[0] - 1), val)]
    tasks += [(S, dict(row), "val_rolling", int(val[s] - 1), val[s:s + H]) for s in range(0, len(val), H)]
    long = pd.concat(pmap(_weather_task, tasks, S, "weather unknown"), ignore_index=True)
    analog = (long[long["weather"] == "analog"].groupby(["protocol", "origin", "row", "Date", "y"], as_index=False)["mu"]
              .mean().assign(weather="analog (mean of years)", k=-1))
    return pd.concat([long, analog], ignore_index=True)


# ---- simulated data ----------------------------------------------------------------------------------
def simulate_counts(data, f, des, start, rng):
    """Counts drawn month by month from a fitted model from row `start` on; its incidence memory
    reads the simulated counts (the observed counts before `start`).  Returns (y, log rate, mu)."""
    R = data.S.n_basis
    y, v = data.y.copy(), data.log_rate.copy()
    pop = np.exp(data.offset)
    theta = des.theta.copy()
    j = des.drivers.index("c") if "c" in des.drivers else None
    W = des.blocks["c"]["W"] if j is not None else None
    mus = np.full(len(y), np.nan)
    Zb = baseline(data, des.spec)
    for i in range(start, len(y)):
        if j is not None:
            theta[i, j*R:(j + 1)*R] = W[:, i, :] @ v
        mus[i] = float(np.exp(np.clip(data.offset[i] + Zb[i] @ f["gamma"] + theta[i] @ f["xi"], -30, 30)))
        y[i] = _nb_draw(rng, mus[i], f["alpha"])
        v[i] = np.log(max(y[i]/pop[i], 1e-3))
    return y, v, mus


def _synthetic_data(data, y, log_rate):
    """The data object with simulated counts (cached weather and tick blocks kept)."""
    m = data.months.copy()
    pop = np.exp(data.offset)
    m["cases"], m["log_rate"] = y, log_rate
    m["rate"] = y/pop
    d = Data(data.S, m, data.daily, data.ticks, dict(data.tick_params))
    for k, v in data.cache.items():
        if not (isinstance(k, tuple) and k[0] == "block" and k[1] == "c") and k != "alpha":
            d.cache[k] = v
    d.cache["alpha"] = data.alpha
    return d


def recovery_check(data, row):
    """Counts simulated from the fitted selected model (S.n_synthetic series), the model refitted with
    the same settings: kernels and standardised coefficients against the truth, and one series."""
    S = data.S
    spec = spec_of(row)
    des = design(data, spec)
    rows, val = data.fit_rows, data.validation_rows
    f = fit(data, spec, rows, des=des)
    rng = np.random.default_rng(S.seed + 11)
    R = S.n_basis
    sd = des.theta[rows].std(0)
    coef, curves, example = [], [], None
    for b in range(S.n_synthetic):
        y, v, mus = simulate_counts(data, f, des, int(rows[0]), rng)
        ds = _synthetic_data(data, y, v)
        dss = design(ds, spec)
        fb = fit(ds, spec, rows, des=dss)
        coef.append(fb["xi"]*dss.theta[rows].std(0))
        for jd, d in enumerate(des.drivers):
            b_ = des.blocks[d]
            a, k_hat = kernel_curve(fb["xi"][jd*R:(jd + 1)*R], b_["lo"], b_["hi"], 100)
            curves.append(pd.DataFrame(dict(replicate=b, driver=d, lag=a, weight=k_hat)))
        if b == 0:
            example = pd.DataFrame(dict(row=np.arange(len(y)), Date=data.months["Date"].to_numpy(), simulated=y,
                                        true_mu=mus, fitted=np.nan, forecast=np.nan))
            example.loc[rows, "fitted"] = in_sample(ds, fb, rows, dss)
            example.loc[val, "forecast"] = forecast(ds, fb, val, int(val[0] - 1), dss)
    coef = np.array(coef)
    names = [f"{d}{r}" for d in des.drivers for r in range(R)]
    ctab = pd.DataFrame(dict(coefficient=names, true=f["xi"]*sd, median=np.median(coef, 0),
                             low95=np.percentile(coef, 2.5, 0), high95=np.percentile(coef, 97.5, 0)))
    cur = pd.concat(curves, ignore_index=True)
    true = []
    for jd, d in enumerate(des.drivers):
        b_ = des.blocks[d]
        a, k = kernel_curve(f["xi"][jd*R:(jd + 1)*R], b_["lo"], b_["hi"], 100)
        q = cur[cur["driver"] == d].pivot(index="lag", columns="replicate", values="weight").to_numpy()
        scale, unit = (1.0, "months") if b_["unit"] == "months" else (1000.0, "1000 degree-days")
        true.append(pd.DataFrame(dict(driver=d, lag=a/scale, unit=unit, true=k, median=np.median(q, 1),
                                      low95=np.percentile(q, 2.5, 1), high95=np.percentile(q, 97.5, 1),
                                      corr=float(np.corrcoef(k, np.median(q, 1))[0, 1]) if np.std(k) > 0 else np.nan)))
    return dict(example=example, coefficients=ctab, kernels=pd.concat(true, ignore_index=True))


PLANT = dict(driver="A", axis="calendar", sigma=24.0, omega=0.10, peak=10.0, width=3.0, lam=0.05)


def planted_kernel(data, observed_row=None):
    """A smooth kernel (peak at 10 months, sd 3) planted on the activity driver A on top of the
    season-only mean, at several sizes (S.synthetic_amplitudes: the SD of the planted term in log mu),
    S.n_synthetic counts each.  The candidate A | calendar (sigma 24, omega 0.1) is refitted:
      detected  its likelihood-ratio statistic against M0 exceeds the 95th percentile of the same
                statistic on separate null series (amplitude 0): a calibrated test
      kept      the sparsity step (lambda 0.05) keeps the kernel
      corr      correlation of the recovered kernel (lambda 0) with the planted shape
      mean_lag  the recovered kernel's mean lag (if its mass is positive)"""
    S, P = data.S, PLANT
    rng = np.random.default_rng(S.seed + 13)
    rows = data.fit_rows
    days, lag, weight, lo, hi, _ = nodes(data, P["axis"], P["sigma"], 0.0, False)
    x = data.driver(P["driver"], P["omega"])
    shape = np.exp(-0.5*((lag - P["peak"])/P["width"])**2)
    p = (np.asarray(weight)*shape[None, :]*x[np.clip(days, 0, len(x) - 1)]).sum(1)[rows]
    p = (p - p.mean())/p.std()
    Z, off, alpha = data.Z[rows], data.offset[rows], data.alpha
    _, mu0 = nb_fit(data.y[rows], Z, off, alpha)
    spec = Spec((P["driver"],), P["axis"], P["sigma"], P["omega"], 0.0, 0.0)
    des = design(data, spec)
    Th, grp = des.theta[rows], des.groups
    grid = np.linspace(lo, hi, 100)
    true_shape = np.exp(-0.5*((grid - P["peak"])/P["width"])**2)

    def one(amp):
        y = _nb_draw(rng, mu0*np.exp(amp*p), alpha)
        _, m0 = nb_fit(y, Z, off, alpha)
        f1 = sparse_nb_fit(y, Z, Th, grp, off, alpha, 0.0)
        f2 = sparse_nb_fit(y, Z, Th, grp, off, alpha, P["lam"])
        stat = 2*(np.sum(nb_loglik(y, f1["mu"], alpha)) - np.sum(nb_loglik(y, m0, alpha)))
        _, k = kernel_curve(f1["xi"], lo, hi, 100)
        mass = k.sum()
        return dict(stat=stat, kept=bool(f2["kept"]), corr=float(np.corrcoef(k, true_shape)[0, 1]),
                    mean_lag=float((grid*k).sum()/mass) if mass > 0 else np.nan, curve=k)

    null = np.array([one(0.0)["stat"] for _ in range(S.n_synthetic)])
    thr = float(np.percentile(null, 95))
    rows_out, curves = [], []
    for amp in S.synthetic_amplitudes:
        for b in range(S.n_synthetic):
            r = one(float(amp))
            rows_out.append(dict(amplitude=amp, replicate=b, statistic=r["stat"], detected=r["stat"] > thr,
                                 kept=r["kept"], corr=r["corr"], mean_lag=r["mean_lag"]))
            if b < 3:
                curves.append(pd.DataFrame(dict(amplitude=amp, replicate=b, lag=grid, weight=r["curve"],
                                                planted=true_shape)))
    tab = pd.DataFrame(rows_out)
    summ = tab.groupby("amplitude").agg(power=("detected", "mean"), kept=("kept", "mean"),
                                        median_corr=("corr", "median"), median_mean_lag=("mean_lag", "median")).reset_index()
    summ["threshold"] = thr
    summ["true_mean_lag"] = float((grid*true_shape).sum()/true_shape.sum())
    observed = np.nan
    if observed_row is not None and "A" in spec_of(observed_row).terms:        # size of the selected model's A term
        sp = spec_of(observed_row)
        ds = design(data, sp)
        fo = fit(data, sp, rows, des=ds)
        R = S.n_basis
        j = ds.drivers.index("A")
        observed = float(np.std(ds.theta[rows, j*R:(j + 1)*R] @ fo["xi"][j*R:(j + 1)*R]))
    summ["observed_A_term_sd"] = observed
    return dict(replicates=tab, summary=summ, curves=pd.concat(curves, ignore_index=True))


# ---- the order of the kernels ---------------------------------------------------------------------------
def kernel_order(data, row):
    """The selected mechanisms with LINEAR kernels (Legendre degree 0-1) instead of quadratic ones: at the
    selected settings, and with the settings searched again on the same grid.  CV RMSE and kernels of each,
    against the production (quadratic) fit."""
    from .model import kernels
    spec = spec_of(row)
    rows = data.fit_rows
    d2 = Data(data.S.with_changes(n_basis=2), data.months, data.daily, data.ticks, dict(data.tick_params))
    r2 = search(d2, spec.terms, spec.axis)
    variants = [("quadratic (production)", data, spec, float(row["cv_rmse"])),
                ("linear, same settings", d2, spec, cv_rmse(d2, spec)),
                ("linear, settings re-searched", d2, spec_of(r2), float(r2["cv_rmse"]))]
    summ, curves = [], []
    for name, dx, sp, score in variants:
        k = kernels(dx, fit(dx, sp, rows))
        curves.append(k.assign(variant=name))
        summ.append(dict(variant=name, cv_rmse=score, sigma=sp.sigma, omega=sp.omega, t_base=sp.t_base, lam=sp.lam,
                         change_pct=100*(score/float(row["cv_rmse"]) - 1)))
    return pd.DataFrame(summ), pd.concat(curves, ignore_index=True)


# ---- more negative controls ----------------------------------------------------------------------------
def phase_surrogate(x, dates, ref, phases):
    """The same day-of-year cycle and spectrum with random phases (one set of phases for every
    driver keeps their cross-correlation)."""
    x = np.asarray(x, float)
    a = anomaly(x, dates, ref)
    F = np.fft.rfft(a - a.mean())
    G = np.abs(F)*np.exp(1j*(np.angle(F) + phases[:len(F)]))
    G[0] = F[0]
    if len(a) % 2 == 0:
        G[-1] = F[-1]
    return (x - a) + a.mean() + np.fft.irfft(G, n=len(a))


def _exo(S, spec):
    return [d for d in S.drivers_of(spec.terms) if d != "c"]


def _phase_task(S, row, seeds):
    data = get_data(S)
    spec = spec_of(row)
    base = {d: data.driver(d, spec.omega, spec.t_base) for d in _exo(S, spec)}
    dates, ref = data.daily["Date"], data.ref_days
    out = []
    for s in seeds:
        ph = np.random.default_rng(s).uniform(0, 2*np.pi, len(dates)//2 + 1)
        out.append(cv_rmse(data.with_drivers({d: phase_surrogate(x, dates, ref, ph) for d, x in base.items()}), spec))
    return out


def _reselect_task(S, row, seeds):
    """Year-shuffled drivers for every omega and base temperature of the grid, then the grid search
    of the selected mechanisms on both lag axes: the best CV RMSE the shuffled data allow."""
    data = get_data(S)
    spec = spec_of(row)
    exo = _exo(S, spec)
    dates = data.daily["Date"]
    counts = dates.dt.year.value_counts()
    years = np.array(sorted(y for y, n in counts.items() if n >= 365))
    out = []
    for s in seeds:
        perm = np.random.default_rng(s).permutation(years)
        d = data._copy(tuple(exo))
        for name in exo:
            for om in (S.omega if name == "A" else (0.0,)):
                for tb in (S.t_base if name == "Dc" else (0.0,)):
                    key = ("driver", name, float(om) if name == "A" else 0.0, float(tb) if name == "Dc" else 0.0)
                    d.cache[key] = year_shuffle(data.driver(name, om, tb), dates, perm, years)
        out.append(min(search(d, spec.terms, axis)["cv_rmse"] for axis in S.axes))
    return out


def more_nulls(data, row):
    """N2: phase-randomised weather and tick drivers (S.n_null); N3: year-shuffled drivers with the
    lag axis and the settings re-selected (S.n_null_reselect).  CV RMSE of every replicate."""
    S = data.S
    spec = spec_of(row)
    if not _exo(S, spec):
        return pd.DataFrame(columns=["null", "replicate", "cv_rmse"])
    out = []
    for name, task, n, off in (("N2 phase surrogate", _phase_task, S.n_null, 5000),
                               ("N3 axis and settings re-selected", _reselect_task, S.n_null_reselect, 9000)):
        if n <= 0:
            continue
        seeds = [S.seed + off + b for b in range(n)]
        k = max(1, min(n, 4*n_workers(S)))
        chunks = [seeds[i::k] for i in range(k)]
        vals = np.concatenate([np.asarray(r, float) for r in pmap(task, [(S, dict(row), c) for c in chunks], S, name)])
        out.append(pd.DataFrame(dict(null=name, replicate=np.arange(len(vals)), cv_rmse=vals)))
    return pd.concat(out, ignore_index=True)


# ---- tick identifiability -----------------------------------------------------------------------------------
def tick_identifiability(data, row, calibrated=()):
    """Local identifiability of every tick-model parameter through the model of ladder row `row`
    (the catalogue and the method are in tick_parameters.py).  One row per parameter."""
    from . import tick_parameters as TP
    spec = spec_of(row)
    if not any(d in ("Nq", "Na") for d in data.S.drivers_of(spec.terms)):
        return None
    table, _ = TP.screen(data, row, TP.sensitivities(data, row), calibrated=calibrated)
    return table.sort_values("half_width_natural_steps").reset_index(drop=True)


# ---- the biological kernel ------------------------------------------------------------------------------------------
def bio_profiles(data, fits):
    """fits: {arm: dict(m, k, omega, log_r)}.  The delay of every arm, and for the ticks arm the
    hazard of nymphs and adults (delayed, times time outdoors) by calendar month over the training
    years, as shares of the peak month's total."""
    a = np.arange(366)
    delays = pd.concat([pd.DataFrame(dict(arm=arm, day=a, density=bio.delay(p["m"], p["k"]), mean=p["m"], shape=p["k"]))
                        for arm, p in fits.items()], ignore_index=True)
    p = fits.get("ticks")
    if p is None:
        return delays, None
    T = data.daily["T"].to_numpy(float)
    E = np.exp(p["omega"]*(np.clip(T, -40, 45) - 20.0))
    jn = data.ticks["active_infected_nymphs"].to_numpy(float)
    ja = data.ticks["active_infected_adults"].to_numpy(float)
    ref = data.ref_days
    ja = ja*jn[ref].mean()/max(ja[ref].mean(), 1e-300)
    g = bio.delay(p["m"], p["k"])
    hn = np.convolve(jn*E, g)[:len(T)][data.months["day"].to_numpy()]
    ha = np.convolve(np.exp(p["log_r"])*ja*E, g)[:len(T)][data.months["day"].to_numpy()]
    tr = data.fit_rows
    mon = data.months["Date"].dt.month.to_numpy()[tr]
    t = pd.DataFrame(dict(month=mon, nymphs=hn[tr], adults=ha[tr])).groupby("month").mean()
    peak = (t["nymphs"] + t["adults"]).max()
    return delays, (t/peak).reset_index()


# =============================================================================================== DLM
def m0_cv_per_fold(data):
    """M0's rolling-origin CV with the dispersion of each fold's own training months (as the DLM's)."""
    out = []
    for k, fo in enumerate(data.folds):
        a = m0_alpha(data, fo.train)
        f = fit(data, Spec(), fo.train, a)
        out.append(pd.DataFrame(dict(row=fo.test, fold=k, y=data.y[fo.test], mu=forecast(data, f, fo.test, fo.origin))))
    return pd.concat(out, ignore_index=True)


def dlnm_hac_cov(data, f, L=None):
    """Newey-West (HAC) covariance of the DLM coefficients: Bartlett weights up to lag L months."""
    L = data.S.horizon if L is None else L
    rows = f["rows"]
    X = np.hstack([data.Z_season[rows], (f["cb"][rows] - f["mean"])/f["sd"]])
    mu = dlnm.predict_dlnm(data, f, rows)
    y, a = data.y[rows], f["alpha"]
    B = X.T @ (X*(mu/(1 + a*mu))[:, None])
    u = X*((y - mu)/(1 + a*mu))[:, None]
    M = u.T @ u
    for l in range(1, L + 1):
        G = u[l:].T @ u[:-l]
        M += (1 - l/(L + 1))*(G + G.T)
    Bi = np.linalg.pinv(B)
    return Bi @ M @ Bi


def dlnm_bands(data):
    """The lag response of the DLM fitted to all training months with three intervals: model-based
    (NB Fisher information), HAC (Newey-West), and a 12-month moving-block bootstrap (S.n_boot refits)."""
    S = data.S
    rows = data.fit_rows
    f = dlnm.fit_dlnm(data, rows)
    out = [dlnm.lag_response(data, f).assign(estimator="model-based"),
           dlnm.lag_response(data, f, cov=dlnm_hac_cov(data, f)).assign(estimator="HAC")]
    rng = np.random.default_rng(S.seed + 17)
    n, blk = len(rows), S.boot_block
    W, C = [], []
    for _ in range(S.n_boot):
        starts = rng.integers(0, n, int(np.ceil(n/blk)))
        idx = np.concatenate([np.arange(s, s + blk) % n for s in starts])[:n]
        lr = dlnm.lag_response(data, dlnm.fit_dlnm(data, rows[idx], cb=f["cb"]))
        W.append(lr["w"].to_numpy())
        C.append(lr["cumulative"].to_numpy())
    W, C = np.array(W), np.array(C)
    base = out[0]
    out.append(pd.DataFrame(dict(lag=base["lag"], w=base["w"], low95=np.percentile(W, 2.5, 0),
                                 high95=np.percentile(W, 97.5, 0), median=np.median(W, 0),
                                 cumulative=base["cumulative"], cum_low95=np.percentile(C, 2.5, 0),
                                 cum_high95=np.percentile(C, 97.5, 0), estimator="block bootstrap")))
    return pd.concat(out, ignore_index=True)


def dlnm_exposures(data):
    """The DLM with each exposure of dlnm.EXPOSURES (the pre-declared one included): CV RMSE, skill
    against M0 with a block-bootstrap interval, the share of folds where it beats M0, and its
    validation forecast.  A sensitivity check: the analysis keeps the pre-declared exposure."""
    from .compare import skill_interval
    S = data.S
    m0 = m0_cv_per_fold(data)
    y = m0["y"].to_numpy()
    m0_fold = np.array([rmse(g["y"], g["mu"]) for _, g in m0.groupby("fold")])
    tab, traj = [], []
    val = data.validation_rows
    for name, (_, _, label) in dlnm.EXPOSURES.items():
        cb = dlnm.crossbasis(data, name)
        cvp = dlnm.dlnm_cv(data, cb)
        fold = np.array([rmse(g["y"], g["mu"]) for _, g in cvp.groupby("fold")])
        lo, hi = skill_interval(y, cvp["mu"], m0["mu"], S.ci_block, S.n_boot_ci, S.seed)
        f = dlnm.fit_dlnm(data, data.fit_rows, cb=cb)
        v = dlnm.predict_dlnm(data, f, val)
        tab.append(dict(exposure=name, label=label, predeclared=name == S.dlnm_exposure,
                        cv_rmse=rmse(y, cvp["mu"]), cv_rmse_m0=rmse(y, m0["mu"]),
                        skill_vs_m0=100*(1 - rmse(y, cvp["mu"])/rmse(y, m0["mu"])), ci_low=lo, ci_high=hi,
                        share_folds_beating_m0=float(np.mean(fold < m0_fold)),
                        validation_rmse=rmse(data.y[val], v)))
        traj += [pd.DataFrame(dict(exposure=name, kind="cv", row=cvp["row"], y=cvp["y"], mu=cvp["mu"])),
                 pd.DataFrame(dict(exposure=name, kind="val_one", row=val, y=data.y[val], mu=v))]
    return pd.DataFrame(tab), pd.concat(traj, ignore_index=True)


def dlnm_lag_sensitivity(data, dfs=(3, 4, 5, 6), max_lags=(6, 12, 18)):
    """CV RMSE of the DLM for every lag window and spline size, and each one's lag response."""
    tab, curves = [], []
    for ml in max_lags:
        for df in dfs:
            if df > ml + 1:
                continue
            cb = dlnm.crossbasis(data, max_lag=ml, df=df)
            cvp = dlnm.dlnm_cv(data, cb)
            f = dlnm.fit_dlnm(data, data.fit_rows, cb=cb, max_lag=ml, df=df)
            tab.append(dict(max_lag=ml, lag_df=df, cv_rmse=rmse(cvp["y"], cvp["mu"]),
                            predeclared=(ml == data.S.dlnm_max_lag and df == data.S.dlnm_lag_df)))
            curves.append(dlnm.lag_response(data, f).assign(max_lag=ml, lag_df=df))
    return pd.DataFrame(tab), pd.concat(curves, ignore_index=True)


def dlnm_learning_curve(data, holdout=24, sizes=(24, 36, 48, 60, 72, 84, 96, 108)):
    """NB log score (mean negative log likelihood per month) and RMSE on a fixed holdout (the last
    `holdout` training months) for M0 and the DLM fitted to the n months just before it."""
    rows = data.fit_rows
    hold, before = rows[-holdout:], rows[:-holdout]
    cb = dlnm.crossbasis(data)
    yh = data.y[hold]
    out = []
    for n in sizes:
        if n > len(before):
            continue
        tr = before[-n:]
        a = m0_alpha(data, tr)
        b0, _ = nb_fit(data.y[tr], data.Z_season[tr], data.offset[tr], a)
        mu0 = np.exp(data.offset[hold] + data.Z_season[hold] @ b0)
        mu1 = dlnm.predict_dlnm(data, dlnm.fit_dlnm(data, tr, a, cb=cb), hold)
        for name, mu in (("M0 (season only)", mu0), ("DLM", mu1)):
            out.append(dict(train_months=n, model=name, log_score=float(-np.mean(nb_loglik(yh, mu, a))),
                            rmse=rmse(yh, mu)))
    return pd.DataFrame(out)


def _monthly_anomaly(data):
    m = dlnm.monthly_exposure(data)
    return pd.Series(m["anomaly"].to_numpy(), index=pd.DatetimeIndex(m["Date"]))


def dlnm_nulls(data):
    """P1: whole calendar years of the monthly exposure permuted; P2: phase-randomised exposure
    (same spectrum).  The DLM's CV skill against M0 for each of S.n_null replicates."""
    S = data.S
    x = _monthly_anomaly(data)
    m0 = m0_cv_per_fold(data)
    y = m0["y"].to_numpy()
    r0 = rmse(y, m0["mu"])
    years = np.array(sorted(yr for yr, n in x.index.year.value_counts().items() if n == 12))
    out = []
    for name, off in (("P1 year permutation", 100), ("P2 phase surrogate", 200)):
        for b in range(S.n_null):
            rng = np.random.default_rng(S.seed + off*1000 + b)
            if name.startswith("P1"):
                perm = rng.permutation(years)
                v = x.copy()
                for dst, src in zip(years, perm):
                    v[v.index.year == dst] = x[x.index.year == src].to_numpy()
            else:
                ph = rng.uniform(0, 2*np.pi, len(x)//2 + 1)
                a = x.to_numpy(float)
                F = np.fft.rfft(a - a.mean())
                G = np.abs(F)*np.exp(1j*(np.angle(F) + ph[:len(F)]))
                G[0] = F[0]
                if len(a) % 2 == 0:
                    G[-1] = F[-1]
                v = pd.Series(a.mean() + np.fft.irfft(G, n=len(a)), index=x.index)
            cvp = dlnm.dlnm_cv(data, dlnm.crossbasis(data, x=v))
            out.append(dict(null=name, replicate=b, cv_rmse=rmse(y, cvp["mu"]),
                            skill_vs_m0=100*(1 - rmse(y, cvp["mu"])/r0)))
    cvp = dlnm.dlnm_cv(data)
    obs = 100*(1 - rmse(y, cvp["mu"])/r0)
    return pd.DataFrame(out).assign(observed_skill_vs_m0=obs)


def dlnm_planted(data, peak=3.0, width=2.0):
    """A lag response of known shape (a bump at lag 3 months, sd 2) planted in counts simulated from
    the season-only fit, at sizes S.synthetic_amplitudes (log rate ratio of a 1-SD anomaly held over
    every lag), S.n_synthetic series each; the pre-declared DLM refitted:
      detected  Wald test of the lag coefficients, p < 0.05
      corr      correlation of the recovered lag response with the planted one
      coverage  share of lags whose 95% interval contains the planted value"""
    S = data.S
    rng = np.random.default_rng(S.seed + 19)
    rows = data.fit_rows
    x = _monthly_anomaly(data)
    lags, _ = dlnm.lag_basis(S)
    dates = data.months["Date"]
    L = np.column_stack([x.reindex(dates - pd.DateOffset(months=int(l))).to_numpy() for l in lags])[rows]
    sdx = float(np.nanstd(x[x.index <= dates.iloc[rows[-1]]]))
    s = np.exp(-0.5*((lags - peak)/width)**2)
    s = s/s.sum()
    cb = dlnm.crossbasis(data)
    alpha = data.alpha
    _, mu0 = nb_fit(data.y[rows], data.Z_season[rows], data.offset[rows], alpha)
    out = []
    for amp in S.synthetic_amplitudes:
        w_true = amp*s/sdx
        p = L @ w_true
        for b in range(S.n_synthetic):
            ysim = np.full(len(data.y), np.nan)
            ysim[rows] = _nb_draw(rng, mu0*np.exp(p - p.mean()), alpha)
            f = dlnm.fit_dlnm(data, rows, alpha, cb=cb, y=ysim)
            th, C = f["beta"][f["nz"]:], f["cov"][f["nz"]:, f["nz"]:]
            wald = float(th @ np.linalg.pinv(C) @ th)
            lr = dlnm.lag_response(data, f)
            cover = float(np.mean((lr["low95"] <= w_true) & (w_true <= lr["high95"])))
            corr = float(np.corrcoef(lr["w"], w_true)[0, 1]) if amp > 0 else np.nan
            out.append(dict(amplitude=amp, replicate=b, wald_p=float(stats.chi2.sf(wald, len(th))),
                            detected=bool(stats.chi2.sf(wald, len(th)) < 0.05), corr=corr, coverage=cover))
    tab = pd.DataFrame(out)
    f = dlnm.fit_dlnm(data, rows, cb=cb)
    observed = float(abs(dlnm.lag_response(data, f)["cumulative"].iloc[-1])*sdx)
    summ = tab.groupby("amplitude").agg(detection=("detected", "mean"), median_corr=("corr", "median"),
                                        coverage=("coverage", "mean")).reset_index()
    summ["observed_effect"] = observed
    return dict(replicates=tab, summary=summ)


def dlnm_weather_unknown(data):
    """The DLM's CV forecasts with the exposure after each origin known, replaced by its month-of-year
    mean up to the origin (climatology), or by the same month k years earlier (analog, mean of
    S.n_analog_years years)."""
    S = data.S
    x = _monthly_anomaly(data)
    dates = data.months["Date"]
    out = []
    for k_, fo in enumerate(data.folds):
        a = m0_alpha(data, fo.train)
        cb = dlnm.crossbasis(data, x=x)
        f = dlnm.fit_dlnm(data, fo.train, a, cb=cb)
        o_date = dates.iloc[fo.origin]
        after = x.index > o_date
        base = dict(fold=k_, row=fo.test, Date=dates.iloc[fo.test].to_numpy(), y=data.y[fo.test])
        out.append(pd.DataFrame(dict(**base, weather="known", mu=dlnm.predict_dlnm(data, f, fo.test))))
        clim = x[~after].groupby(x.index[~after].month).mean()
        v = x.copy()
        v[after] = clim.reindex(x.index[after].month).to_numpy()
        out.append(pd.DataFrame(dict(**base, weather="climatology",
                                     mu=dlnm.predict_dlnm(data, f, fo.test, dlnm.crossbasis(data, x=v)))))
        kmin = max(1, int(np.ceil(len(fo.test)/12)))
        mus = []
        for k in range(kmin, kmin + S.n_analog_years):
            v = x.copy()
            src = x.index[after] - pd.DateOffset(years=k)
            v[after] = x.reindex(src).to_numpy()
            mus.append(dlnm.predict_dlnm(data, f, fo.test, dlnm.crossbasis(data, x=v)))
        out.append(pd.DataFrame(dict(**base, weather="analog (mean of years)", mu=np.mean(mus, 0))))
    return pd.concat(out, ignore_index=True)
