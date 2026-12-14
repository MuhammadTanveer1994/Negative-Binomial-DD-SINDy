"""The tick model: Wu et al. (2013) with Lou & Wu (2014) transmission, driven by daily temperature.

It implements the Wu et al. (2013) model only (no alternative models or switches).  It turns a daily mean-temperature series into daily series of

    active_infected_nymphs   infected questing nymphs x their questing activity  (driver Nq)
    active_infected_adults   infected questing adults x their questing activity  (driver Na)

and a few other stage summaries.  Settings:
  * the published values of Wu et al. (2013), Table 1 (feeding mortality as printed);
  * 32 exponential-splitting steps per day;
  * causal larva-to-nymph development (today's rate plus the day-of-year climatology up to
    2015, so no future weather is read);
  * questing activity is a logistic function of temperature (not given in the paper);
  * infection: Lou & Wu (2014) per-bite probabilities and a placeholder mouse turnover.
A 30-year spin-up repeats the first year's weather.  Use the series as an INDEX: only their
shape and timing matter, because the models standardise them.
"""
import math

import numpy as np
import pandas as pd

try:                                  # numba compiles the daily loop (about 25x faster)
    import numba as _numba
    _njit = _numba.njit(cache=True)
    HAVE_NUMBA = True
except Exception:                     # without numba the same code runs as plain Python (slow)
    HAVE_NUMBA = False

    def _njit(f):
        return f


# ---- parameters (per day) -------------------------------------------------------------------
WU_2013 = {"R": 200.0, "D": 20.0, "p": 3000.0,
           "m1": 1.0, "m2": 0.002, "m3": 0.006, "m4": 0.006, "m5_base": 0.65, "m6": 0.003,
           "m7": 0.006, "m8_base": 0.55, "m9": 0.002, "m10": 0.006, "m11_base": 0.5,
           "m12": 0.0001, "dd_coef": 0.049,
           "d3": 1/21, "d5": 1/3, "d8": 1/5, "d11": 1/10,
           "D1": (1300.0, -1.42), "D2": (34234.0, -2.27), "D3": (101181.0, -2.55),
           "D4": (1596.0, -1.21), "diapause_doy": 166,
           "b_M": 0.3, "b_L": 0.6, "b_N": 0.6, "mouse_turnover": 1/200,   # turnover: placeholder
           "hf_imm_coef": 0.0013, "hf_adult_coef": 0.086, "hf_exponent": 0.515,
           "fec_c0": 0.01, "fec_c1": 0.04, "sex_fraction": 0.5, "dd_log_offset": 1.01,
           "active_half_T": 10.0,           # immatures: 50% questing activity at 10 C (placeholder)
           "adult_T_range": (4.0, 25.0),    # adults quest between 4 and 25 C (placeholder)
           "climatology_end": "2015-12-31", "substeps_per_day": 32}
OUTPUT_COLUMNS = ["questing_nymphs", "infected_nymphs", "nymph_infection", "active_infected_nymphs",
                  "infected_mice", "questing_adults", "infected_adults", "adult_infection",
                  "active_adults", "active_infected_adults"]


def _dev(T, ab):
    a, b = ab
    return np.where(T > 0, 1.0/(a*np.maximum(T, 1e-9)**b), 0.0)


def _doy_climatology(T, dates, end=None):
    """Day-of-year mean of T (days 1..365) over dates up to `end` (all if None/too few)."""
    dates = pd.DatetimeIndex(dates)
    m = np.ones(len(T), bool) if end is None else np.asarray(dates <= pd.Timestamp(end))
    if m.sum() < 365:
        m = np.ones(len(T), bool)
    d = np.minimum(dates.dayofyear.to_numpy(), 365)
    s = pd.Series(np.asarray(T, float)[m]).groupby(d[m]).mean()
    return s.reindex(np.arange(1, 366)).interpolate(limit_direction="both").to_numpy()


def _forward_rate_clim(g, g_clim):
    """Causal larva-to-nymph development: n = days until today's proportion g_i plus the CLIMATOLOGICAL
    proportions of the following days accumulate to 1.  No realized future weather."""
    C = np.concatenate([[0.0], np.cumsum(g_clim)])
    j = np.searchsorted(C, C[1:] + 1.0 - g)
    n = j - np.arange(len(g))
    return np.where(j <= len(g), 1.0/np.maximum(n, 1), g)


@_njit
def _leave2(v, a, b):
    tot = a + b
    if tot <= 0.0 or v <= 0.0:
        return 0.0, 0.0
    out = v*(1.0 - math.exp(-tot))
    return out*a/tot, out*b/tot


@_njit
def _feed_mort(base, dd_coef, dd_off, x, H, form):
    """Feeding-stage mortality (per day): form 0 = Wu et al. (2013) Table 1 as printed,
    a + c ln((off + x)/H); form 1 = the alternative reading a + c ln(off + x/H).  Floored at 0."""
    if form == 0:
        v = base + dd_coef*math.log((dd_off + x)/H)
    else:
        v = base + dd_coef*math.log(dd_off + x/H)
    return v if v > 0.0 else 0.0


@_njit
def _wu_kernel(d2, d6, d9, d12, yI, yA, doy, year_id, molt, n0, x0,
               lam_i, lam_a, R, D, m1, m2, m3, m4, m5_base, m6, m7, m8_base, m9, m10,
               m11_base, m12, d3, d5, d8, d11, dd_coef, dd_off, fec_c0, fec_c1, p_eggs,
               sex_fraction, b_L, b_M, turnover, diapause_doy, lay_mode, n_years,
               n_sub, mort_form, acq_N):
    n = d2.shape[0]
    nT = n - n0
    rec = np.zeros((nT, 10))
    st = np.zeros((nT, 18))
    x = x0.copy()
    x6I = 0.0
    x7I = 0.0
    x8I = 0.0
    x9I = 0.0
    x10I = 0.0
    dia = np.zeros(n_years + 2)
    diaI = np.zeros(n_years + 2)
    has = np.zeros(n_years + 2, dtype=np.bool_)
    RI = 0.2*R
    h = 1.0/n_sub
    for t in range(n):
        d4 = lam_i*yI[t]
        d7 = lam_i*yI[t]
        d10 = lam_a*yA[t]
        yr = year_id[t]
        dia_day = doy[t] >= diapause_doy
        for _sub in range(n_sub):
            m5 = _feed_mort(m5_base, dd_coef, dd_off, x[5], R, mort_form)
            m8 = _feed_mort(m8_base, dd_coef, dd_off, x[8], R, mort_form)
            m11 = _feed_mort(m11_base, dd_coef, dd_off, x[11], D, mort_form)
            fec = 1.0 - (fec_c0 + fec_c1*math.log(dd_off + x[11]/D))
            if fec < 0.0:
                fec = 0.0
            if m1 <= 0.0 or x[1] <= 0.0:
                o1 = 0.0
            else:
                o1 = x[1]*(1.0 - math.exp(-m1*h))
            o2a, o2b = _leave2(x[2], d2[t]*h, m2*h)
            o3a, o3b = _leave2(x[3], d3*h, m3*h)
            o4a, o4b = _leave2(x[4], d4*h, m4*h)
            o5a, o5b = _leave2(x[5], d5*h, m5*h)
            o6a, o6b = _leave2(x[6], d6[t]*h, m6*h)
            o7a, o7b = _leave2(x[7], d7*h, m7*h)
            o8a, o8b = _leave2(x[8], d8*h, m8*h)
            o9a, o9b = _leave2(x[9], d9[t]*h, m9*h)
            o10a, o10b = _leave2(x[10], d10*h, m10*h)
            o11a, o11b = _leave2(x[11], d11*h, m11*h)
            o12a, o12b = _leave2(x[12], d12[t]*h, m12*h)
            s6 = x6I/x[6] if x[6] > 0 else 0.0
            s7 = x7I/x[7] if x[7] > 0 else 0.0
            s8 = x8I/x[8] if x[8] > 0 else 0.0
            s9 = x9I/x[9] if x[9] > 0 else 0.0
            s10 = x10I/x[10] if x[10] > 0 else 0.0
            inf_L = b_L*RI/R
            inf_N = acq_N*RI/R
            bites = o7a*s7/R
            RI += (R - RI)*(1.0 - math.exp(-b_M*bites)) - turnover*h*RI
            RI = min(max(RI, 0.0), R)
            new_EN = o8a
            new_ENI = o8a*s8 + o8a*(1.0 - s8)*inf_N
            if dia_day:
                dia[yr + 1] = dia[yr + 1] + new_EN
                diaI[yr + 1] = diaI[yr + 1] + new_ENI
                has[yr + 1] = True
                new_EN = 0.0
                new_ENI = 0.0
            x1s = x[1]
            x[1] = x[1] + (o12a - o1)
            if lay_mode == 0:
                lay = x1s*(-math.expm1(-m1*h)/m1 if m1 > 0 else h)
            elif lay_mode == 1:
                lay = x[1]*(1.0 - math.exp(-m1*h))/m1
            else:
                lay = x[1]*h
            x[2] = x[2] + (p_eggs*fec*lay - (o2a + o2b))
            x[3] = x[3] + (o2a - (o3a + o3b))
            x[4] = x[4] + (o3a - (o4a + o4b))
            x[5] = x[5] + (o4a - (o5a + o5b))
            x[6] = x[6] + (o5a - (o6a + o6b))
            x6I = x6I + (o5a*inf_L - (o6a + o6b)*s6)
            x[7] = x[7] + (o6a - (o7a + o7b))
            x7I = x7I + (o6a*s6 - (o7a + o7b)*s7)
            x[8] = x[8] + (o7a - (o8a + o8b))
            x8I = x8I + (o7a*s7 - (o8a + o8b)*s8)
            x[9] = x[9] + (new_EN - (o9a + o9b))
            x9I = x9I + (new_ENI - (o9a + o9b)*s9)
            x[10] = x[10] + (o9a - (o10a + o10b))
            x10I = x10I + (o9a*s9 - (o10a + o10b)*s10)
            x[11] = x[11] + (sex_fraction*o10a - (o11a + o11b))
            x[12] = x[12] + (o11a - (o12a + o12b))
            for k in range(13):
                if x[k] < 0.0:
                    x[k] = 0.0
            x6I = min(max(x6I, 0.0), x[6])
            x7I = min(max(x7I, 0.0), x[7])
            x8I = min(max(x8I, 0.0), x[8])
            x9I = min(max(x9I, 0.0), x[9])
            x10I = min(max(x10I, 0.0), x[10])
        # moult of the diapausing nymphs: a daily event at the END of the moult day
        if molt[t] and has[yr]:
            x[10] = x[10] + dia[yr]*math.exp(-m9*365)
            x10I = min(x10I + diaI[yr]*math.exp(-m9*365), x[10])
            dia[yr] = 0.0
            diaI[yr] = 0.0
            has[yr] = False
        if t >= n0:
            i = t - n0
            rec[i, 0] = x[7]
            rec[i, 1] = x7I
            rec[i, 2] = x7I/x[7] if x[7] > 0 else np.nan
            rec[i, 3] = x7I*yI[t]
            rec[i, 4] = RI/R
            rec[i, 5] = x[10]
            rec[i, 6] = x10I
            rec[i, 7] = x10I/x[10] if x[10] > 0 else np.nan
            rec[i, 8] = x[10]*yA[t]
            rec[i, 9] = x10I*yA[t]
            for k in range(12):
                st[i, k] = x[k + 1]
            st[i, 12] = x6I
            st[i, 13] = x7I
            st[i, 14] = x8I
            st[i, 15] = x9I
            tot = 0.0
            for yy in range(n_years + 2):
                if has[yy]:
                    tot += dia[yy]
            st[i, 16] = tot
            st[i, 17] = x10I
    return rec, st


def _temperature(dates, temperature):
    """The daily temperature the model reads: gaps inside the record interpolated, others filled."""
    dates = pd.DatetimeIndex(pd.to_datetime(dates))
    T = pd.Series(np.asarray(temperature, float), index=dates).interpolate(limit_area="inside")
    if T.isna().any():
        T = T.fillna(T.groupby(T.index.dayofyear).transform("mean")).fillna(float(np.nanmean(T)))
    return dates, T.to_numpy(float)


def _moult_flags(d9, year_id):
    """The day the diapausing nymphs moult, in every year: the first day on which the year's accumulated
    nymph -> adult development (the D4 law) reaches 1.  The moult is a daily event, so the day is a whole
    day: a small change of D4 moves it by one day in some years, and the whole diapausing cohort with it."""
    molt = np.zeros(len(d9), dtype=np.bool_)
    for y in np.unique(year_id):
        idx = np.where(year_id == y)[0]
        k = np.searchsorted(np.cumsum(d9[idx]), 1.0)
        molt[idx[min(k, len(idx) - 1)]] = True
    return molt


def moult_days(dates, temperature, params=None):
    """Day of year on which the diapausing nymphs moult into adults, for every calendar year of the record
    (the rule of simulate_ticks)."""
    p = {**WU_2013, **(params or {})}
    dates, T = _temperature(dates, temperature)
    year = dates.year.to_numpy()
    molt = _moult_flags(_dev(T, p["D4"]), year - year.min())
    return pd.Series(dates.dayofyear.to_numpy()[molt], index=year[molt], name="moult_day")


def simulate_ticks(dates, temperature, params=None, spinup_years=30):
    """Daily tick-model output (OUTPUT_COLUMNS) for a daily mean-temperature series.
    `params` overrides entries of WU_2013, e.g. {"m7": 0.004, "D3": (150000.0, -2.6)}."""
    p = {**WU_2013, **(params or {})}
    dates, T = _temperature(dates, temperature)
    first = T[:365] if len(T) >= 365 else np.resize(T, 365)
    drive = np.concatenate([np.tile(first, int(spinup_years)), T])          # spin-up + record
    n0 = len(drive) - len(T)
    doy = np.concatenate([np.tile(np.arange(1, 366), int(spinup_years)),
                          np.minimum(dates.dayofyear.to_numpy(), 365)]).astype(np.int64)
    year_id = np.concatenate([np.repeat(np.arange(int(spinup_years)), 365),
                              int(spinup_years) + (dates.year - dates.year[0]).to_numpy()]).astype(np.int64)
    # development rates (Ogden et al. 2004): pre-oviposition, eggs, larva -> nymph, nymph -> adult
    d12, d2 = _dev(drive, p["D1"]), _dev(drive, p["D2"])
    _tc = _doy_climatology(T, dates, p.get("climatology_end"))
    d6 = _forward_rate_clim(_dev(drive, p["D3"]), _dev(_tc[doy - 1], p["D3"]))   # causal
    d9 = _dev(drive, p["D4"])
    molt = _moult_flags(d9, year_id)                     # the day the diapausing nymphs moult
    yI = 1.0/(1.0 + np.exp(-((drive - p["active_half_T"])/1.5)))            # questing activity
    lo, hi = p["adult_T_range"]
    yA = (1.0/(1.0 + np.exp(-((drive - lo)/1.5))))*(1.0/(1.0 + np.exp(-((hi - drive)/2.0))))
    x0 = np.zeros(13)
    x0[10] = 100.0                                       # start: 100 questing adults
    f = lambda a: np.ascontiguousarray(a, dtype=np.float64)
    rec, _ = _wu_kernel(f(d2), f(d6), f(d9), f(d12), f(yI), f(yA), doy, year_id, molt, int(n0), x0,
                        float(p["hf_imm_coef"]*p["R"]**p["hf_exponent"]),
                        float(p["hf_adult_coef"]*p["D"]**p["hf_exponent"]), float(p["R"]), float(p["D"]),
                        float(p["m1"]), float(p["m2"]), float(p["m3"]), float(p["m4"]), float(p["m5_base"]),
                        float(p["m6"]), float(p["m7"]), float(p["m8_base"]), float(p["m9"]), float(p["m10"]),
                        float(p["m11_base"]), float(p["m12"]), float(p["d3"]), float(p["d5"]), float(p["d8"]),
                        float(p["d11"]), float(p["dd_coef"]), float(p["dd_log_offset"]), float(p["fec_c0"]),
                        float(p["fec_c1"]), float(p["p"]), float(p["sex_fraction"]), float(p["b_L"]),
                        float(p["b_M"]), float(p["mouse_turnover"]), float(p["diapause_doy"]),
                        0,                                   # egg laying by exposure
                        int(year_id.max()) + 1, int(p["substeps_per_day"]),
                        0,                                   # feeding mortality: Table 1 as printed
                        float(p["b_N"]))                     # nymphs infected on infected mice
    out = pd.DataFrame(rec, index=dates, columns=OUTPUT_COLUMNS)
    out.index.name = "Date"
    return out
