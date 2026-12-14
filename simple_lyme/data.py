"""Load the two workbooks and build every series the models read.

load_data(S) returns a Data object:

    months    one row per month with a count (Jan 2009 to the last month with a count): cases, population, the
              offset log(population/1e5), provenance (reconstructed / observed / provisional),
              the month-midpoint day, training or validation, the seasonal terms, and the log
              incidence rate that the incidence memory reads
    daily     one row per day of weather (Jan 2009 - Aug 2026)
    ticks     the simulated daily tick series (Wu et al. 2013, published parameters)
    folds     the rolling-origin cross-validation folds
    fit_rows  the training months every regression model is fitted to
    alpha     the negative-binomial dispersion: maximum likelihood on M0 (season only), training
              months
    Z, Z_season   the baseline of the memory models (S.harmonics sine/cosine pairs) and of M0, the
              seasonal reference (S.reference_harmonics pairs); the same when both are 2.  With
              S.trend both also carry the linear trend (last column)

Weather and tick drivers, degree-day clocks and kernel libraries are built when first asked
for and kept in data.cache.
"""
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .settings import Settings
from .ticks import simulate_ticks

DPM = 365.25/12                  # days per month


# ---- cases ---------------------------------------------------------------------------------
def largest_remainder(total, shares):
    """Integers that sum to `total`, proportional to `shares` (largest remainders get +1)."""
    raw = total*np.asarray(shares, float)
    out = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - out))[:int(round(total - out.sum()))]:
        out[i] += 1
    return out


def read_cases(S):
    """Monthly counts with provenance, rebuilt 2009-2015 months and a population for every month.

    A cell that is not a number (empty, or text such as "—" for a month not yet reported) counts as
    missing; the months with a count must be consecutive."""
    c = pd.read_excel(S.cases_file)
    c.columns = [str(x).strip().lower() for x in c.columns]
    c = c.rename(columns={"date": "Date"})
    c["Date"] = pd.to_datetime(c["Date"]).dt.to_period("M").dt.to_timestamp()
    pcol = str(S.population_column).strip().lower()
    if pcol != "population" and pcol not in c:
        raise ValueError(f"{S.cases_file} has no column {S.population_column!r} (Settings.population_column)")
    for col in dict.fromkeys(("cases", "population", pcol)):
        c[col] = pd.to_numeric(c[col], errors="coerce") if col in c else np.nan
    c = c.loc[c["cases"].notna(), list(dict.fromkeys(["Date", "cases", "population", pcol]))].sort_values("Date")
    c = c.reset_index(drop=True)
    if pcol != "population":
        # another denominator (e.g. the population living in risk areas): used as given, never filled in
        bad = c[pcol].isna() | (c[pcol] <= 0)
        if bad.any():
            raise ValueError(f"{S.cases_file}: {S.population_column!r} is missing or not positive for "
                             + ", ".join(f"{d:%b %Y}" for d in c.loc[bad, "Date"][:12])
                             + (" ..." if bad.sum() > 12 else "") + " (it must be given for every month with a count)")
        c["population"] = c[pcol].astype(float)
        c = c.drop(columns=[pcol])
    expected = pd.date_range(c["Date"].iloc[0], c["Date"].iloc[-1], freq="MS")
    if len(expected) != len(c) or (c["Date"].to_numpy() != expected.to_numpy()).any():
        gaps = expected.difference(pd.DatetimeIndex(c["Date"]))
        raise ValueError(f"{S.cases_file}: the months with a count must be consecutive, one row each "
                         f"(missing: {', '.join(f'{d:%b %Y}' for d in gaps[:12]) or 'none'})")
    year = c["Date"].dt.year
    y0, y1 = S.reconstructed_years
    last_year = int(year.max())
    c["provenance"] = np.where(year.between(y0, y1), "reconstructed",
                               np.where((year == last_year) & ((year == last_year).sum() < 12),
                                        "provisional", "observed"))
    # The 2009-2015 months were rebuilt from annual totals.  Split each annual total again with
    # the monthly shares of the first observed year (2016), so that no month before a forecast
    # origin carries information from after it.
    template = c.loc[year == y1 + 1, "cases"].to_numpy(float)
    shares = template/template.sum()
    for y in range(y0, y1 + 1):
        m = (year == y).to_numpy()
        if m.sum() == 12:
            c.loc[m, "cases"] = largest_remainder(int(round(c.loc[m, "cases"].sum())), shares)
    # population: known for 2016-2025; other months from a log-linear trend fitted to those years
    known = c["population"].notna().to_numpy()
    t = (c["Date"] - c["Date"].iloc[0]).dt.days.to_numpy()/365.25
    b = np.polyfit(t[known], np.log(c.loc[known, "population"].to_numpy(float)), 1)
    c.loc[~known, "population"] = np.exp(np.polyval(b, t[~known]))
    return c


# ---- weather -------------------------------------------------------------------------------
def read_climate(S):
    """Daily mean, minimum and maximum temperature up to the last observed day."""
    k = pd.read_excel(S.climate_file)
    k.columns = [str(x).strip().lower() for x in k.columns]
    k = k.rename(columns={"date": "Date", "mean_temp_c": "T", "min_temp_c": "Tmin",
                          "max_temp_c": "Tmax"})
    k["Date"] = pd.to_datetime(k["Date"])
    k = k.loc[k["Date"] <= k.loc[k["T"].notna(), "Date"].max(), ["Date", "T", "Tmin", "Tmax"]]
    k = (k.sort_values("Date").set_index("Date").asfreq("D")
         .interpolate(limit_area="inside").reset_index())
    # three days have their minimum above the mean or the mean above the maximum: sort them
    v = k[["Tmin", "T", "Tmax"]].to_numpy(float)
    bad = (v[:, 0] > v[:, 1]) | (v[:, 1] > v[:, 2])
    k.loc[bad, "Tmin"] = v[bad].min(axis=1)
    k.loc[bad, "Tmax"] = v[bad].max(axis=1)
    return k


def doy_harmonics(dates, K=3):
    doy = pd.DatetimeIndex(dates).dayofyear.to_numpy(float)
    cols = [np.ones(len(doy))]
    for k in range(1, K + 1):
        cols += [np.sin(2*np.pi*k*doy/365.25), np.cos(2*np.pi*k*doy/365.25)]
    return np.column_stack(cols)


def standardise(x, ref):
    x = np.asarray(x, float)
    return (x - x[ref].mean())/max(x[ref].std(), 1e-12)


def anomaly(x, dates, ref):
    """x minus its day-of-year mean (three annual harmonics fitted on the reference days)."""
    H = doy_harmonics(dates)
    b = np.linalg.lstsq(H[ref], np.asarray(x, float)[ref], rcond=None)[0]
    return np.asarray(x, float) - H @ b


# ---- the data object -------------------------------------------------------------------------
@dataclass
class Fold:
    origin: int           # row of the last month the forecast may read (the origin)
    train: np.ndarray     # rows the model is fitted to
    test: np.ndarray      # rows forecast: the `horizon` months after the origin


@dataclass
class Data:
    S: Settings
    months: pd.DataFrame
    daily: pd.DataFrame
    ticks: pd.DataFrame
    tick_params: dict = field(default_factory=dict)
    overrides: dict = field(default_factory=dict)     # driver name -> replacement daily series
    cache: dict = field(default_factory=dict)

    # ---- simple views ----
    @property
    def y(self):
        return self.months["cases"].to_numpy(float)

    @property
    def offset(self):
        return self.months["offset"].to_numpy(float)

    @property
    def log_rate(self):
        return self.months["log_rate"].to_numpy(float)

    def seasonal_design(self, harmonics):
        """Intercept and `harmonics` seasonal sine/cosine pairs, every month; with S.trend also the linear
        trend (years since S.trend_zero at mid-month), as the LAST column (the intercept stays first)."""
        cols = ["const"] + [f"{f}{k}" for k in range(1, harmonics + 1) for f in ("sin", "cos")]
        if self.S.trend:
            cols.append("trend")
        return self.months[cols].to_numpy(float)

    @property
    def Z(self):
        """The baseline of the models with memory terms: intercept and S.harmonics pairs (built once;
        copies of the data share it)."""
        if "Z" not in self.cache:
            self.cache["Z"] = self.seasonal_design(self.S.harmonics)
        return self.cache["Z"]

    @property
    def Z_season(self):
        """The baseline of M0 (season only), the seasonal reference: S.reference_harmonics pairs."""
        if "Z_season" not in self.cache:
            self.cache["Z_season"] = self.seasonal_design(self.S.reference_harmonics)
        return self.cache["Z_season"]

    @property
    def ref_days(self):
        return (self.daily["Date"] <= pd.Timestamp(self.S.reference_end)).to_numpy()

    def rows_between(self, start, end):
        d = self.months["Date"]
        return np.flatnonzero(((d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))).to_numpy())

    @property
    def train_rows(self):
        return np.flatnonzero((self.months["split"] == "training").to_numpy())

    @property
    def validation_rows(self):
        return np.flatnonzero((self.months["split"] == "validation").to_numpy())

    # ---- drivers ----
    def driver(self, name, omega=0.0, t_base=0.0):
        """Daily driver series.  Weather drivers are departures from their day-of-year mean
        (S.weather_anomaly), standardised on the reference days; tick drivers are standardised."""
        if name in self.overrides:
            return self.overrides[name]
        key = ("driver", name, float(omega) if name == "A" else 0.0, float(t_base) if name == "Dc" else 0.0)
        if key in self.cache:
            return self.cache[key]
        ref = self.ref_days
        if name in ("Nq", "Na"):
            col = "active_infected_nymphs" if name == "Nq" else "active_infected_adults"
            x = standardise(self.ticks[col].to_numpy(float), ref)
        else:
            T = self.daily["T"].to_numpy(float)
            if name == "A":                           # temperature activity
                raw = np.exp(omega*np.clip(T, -40, 45))
            elif name == "Dc":                        # degree-days above t_base over the past year
                raw = (pd.Series(np.maximum(T - t_base, 0.0)).rolling(365, min_periods=30).sum()
                       .bfill().to_numpy())
            elif name == "W":                         # winter cold: degrees below zero of the minimum
                raw = -np.minimum(self.daily["Tmin"].to_numpy(float), 0.0)
            else:
                raise KeyError(f"unknown driver {name!r}")
            x = standardise(anomaly(raw, self.daily["Date"], ref) if self.S.weather_anomaly else raw, ref)
        self.cache[key] = x
        return x

    def clock(self, t_base):
        """The degree-day clock: (cumulative degree-days by day, daily increment, one year of warmth).
        Every day adds max(T - t_base, 0) plus S.clock_floor, so the clock never stops."""
        key = ("clock", float(t_base))
        if key not in self.cache:
            rate = np.maximum(self.daily["T"].to_numpy(float) - t_base, 0.0) + self.S.clock_floor
            ref = self.ref_days
            year = float(rate[ref].sum()/(ref.sum()/365.25))
            self.cache[key] = (np.cumsum(rate), rate, year)
        return self.cache[key]

    def _copy(self, changed, ticks=None, tick_params=None, overrides=None):
        """A copy that keeps every cached item not built from the drivers in `changed`."""
        d = Data(self.S, self.months, self.daily, self.ticks if ticks is None else ticks,
                 dict(self.tick_params if tick_params is None else tick_params),
                 {**self.overrides, **(overrides or {})})
        for k, v in self.cache.items():
            if not (isinstance(k, tuple) and k[0] in ("driver", "block") and k[1] in changed):
                d.cache[k] = v
        return d

    def with_tick_params(self, params):
        """The same data with the tick model re-simulated under other parameters."""
        self.folds, self.Z, self.Z_season                 # built once here, so that every copy shares them
        ticks = simulate_ticks(self.daily["Date"], self.daily["T"], params=params)
        return self._copy(("Nq", "Na"), ticks=ticks, tick_params=params)

    def with_drivers(self, replacements):
        """The same data with some daily drivers replaced (e.g. shuffled years) whatever omega and
        t_base are: used by the negative controls."""
        return self._copy(tuple(replacements), overrides={k: np.asarray(v, float)
                                                          for k, v in replacements.items()})

    # ---- the design of the study ----
    @property
    def valid(self):
        """Months whose memory history is complete for the widest window of the search, and for the
        DLM's lags (the exposure of the current and the dlnm_max_lag previous months): one common set
        of fitted months for every model.  With windows up to 30 months the DD-SINDy windows decide;
        with short windows (e.g. 6 months) the DLM's 12 lags do."""
        if "valid" not in self.cache:
            from .dlnm import crossbasis
            from .library import history_complete
            self.cache["valid"] = history_complete(self) & np.isfinite(crossbasis(self)).all(1)
        return self.cache["valid"]

    @property
    def fit_rows(self):
        """Training months with a complete history: every regression model is fitted to these."""
        if "fit_rows" not in self.cache:
            m = self.valid & (self.months["split"] == "training").to_numpy()
            if not self.S.fit_reconstructed:
                m &= (self.months["provenance"] != "reconstructed").to_numpy()
            if self.S.first_fitted:                    # a later start than the windows need (Settings)
                m &= (self.months["Date"] >= pd.Timestamp(self.S.first_fitted)).to_numpy()
            self.cache["fit_rows"] = np.flatnonzero(m)
        return self.cache["fit_rows"]

    @property
    def folds(self):
        """Rolling origins every `horizon` months from S.first_origin; each fold is fitted to the
        training months up to its origin and forecasts the next `horizon` months."""
        if "folds" not in self.cache:
            S = self.S
            dates = self.months["Date"]
            last_train = dates[self.train_rows].max()
            fit = self.fit_rows
            folds, origin = [], pd.Timestamp(S.first_origin)
            while origin + pd.DateOffset(months=S.horizon) <= last_train:
                train = fit[dates.to_numpy()[fit] <= origin]
                test = self.rows_between(origin + pd.DateOffset(months=1),
                                         origin + pd.DateOffset(months=S.horizon))
                if len(train) >= S.min_train_months and len(test) == S.horizon:
                    folds.append(Fold(int(np.flatnonzero(dates.to_numpy() == origin)[0]), train, test))
                origin = origin + pd.DateOffset(months=S.horizon)
            self.cache["folds"] = folds
        return self.cache["folds"]

    @property
    def alpha(self):
        """NB dispersion: maximum likelihood on M0 (season only), fitted to the training months.
        Always the seasonal reference: with no harmonics in the memory models, an intercept-only
        fit would count the whole seasonal cycle as overdispersion."""
        if "alpha" not in self.cache:
            self.cache["alpha"] = m0_alpha(self, self.fit_rows)
        return self.cache["alpha"]

    def describe(self):
        m = self.months
        lines = [f"months with a count: {len(m)} ({m['Date'].min():%b %Y} - {m['Date'].max():%b %Y}): "
                 + ", ".join(f"{k} {v}" for k, v in m["provenance"].value_counts().items()),
                 f"training: {len(self.train_rows)} months ({m['Date'].iloc[self.train_rows[0]]:%b %Y} - "
                 f"{m['Date'].iloc[self.train_rows[-1]]:%b %Y}); validation: {len(self.validation_rows)} months "
                 f"({m['Date'].iloc[self.validation_rows[0]]:%b %Y} - {m['Date'].iloc[self.validation_rows[-1]]:%b %Y})",
                 f"fitted months (complete memory history): {len(self.fit_rows)} "
                 f"({m['Date'].iloc[self.fit_rows[0]]:%b %Y} - {m['Date'].iloc[self.fit_rows[-1]]:%b %Y})",
                 f"CV folds: {len(self.folds)} origins ({m['Date'].iloc[self.folds[0].origin]:%b %Y} - "
                 f"{m['Date'].iloc[self.folds[-1].origin]:%b %Y}), {sum(len(f.test) for f in self.folds)} "
                 "forecast months",
                 f"daily weather: {self.daily['Date'].min():%d %b %Y} - {self.daily['Date'].max():%d %b %Y}",
                 f"NB dispersion alpha = {self.alpha:.4f} "
                 + ("(FIXED by the setting alpha_fixed, in every fit and fold)" if self.S.alpha_fixed is not None
                    else "(M0 season only, training months)"),
                 "baseline of the memory models: offset + intercept"
                 + (f" + {self.S.harmonics} seasonal sine/cosine pairs" if self.S.harmonics else " (no seasonal terms)")
                 + (" + linear trend" if self.S.trend else "")
                 + f"; M0 and the DLM: offset + intercept + {self.S.reference_harmonics} pairs"
                 + (" + linear trend" if self.S.trend else "")]
        if str(self.S.population_column).strip().lower() != "population":
            lines.append(f"DENOMINATOR: the offset and the incidence rate use the column {self.S.population_column!r} "
                         f"of the cases workbook instead of Ontario's population")
        if self.S.trend:
            lines.append(f"WITH THE TREND (sensitivity analysis): every regression model (M0, DD-SINDy, DLM) has a linear "
                         f"trend in time in its baseline (years since {pd.Timestamp(self.S.trend_zero):%d %b %Y}); "
                         f"M0 keeps its name 'M0 (season only)' in the tables but is season + trend here")
        if self.S.harmonics == 0 and self.S.weather_anomaly:
            lines.append("NOTE: no seasonal terms, but the weather drivers are departures from their seasonal "
                         "mean (weather_anomaly=True): only the tick drivers and the incidence memory can "
                         "make the seasonal cycle")
        return "\n".join(lines)


def m0_alpha(data, rows):
    """NB dispersion by maximum likelihood around M0 (season only) fitted to `rows`, or the value of the
    setting alpha_fixed when it is given."""
    from .glm import nb_alpha_ml, nb_fit
    if getattr(data.S, "alpha_fixed", None) is not None:
        return float(data.S.alpha_fixed)
    _, mu = nb_fit(data.y[rows], data.Z_season[rows], data.offset[rows], 0.1)
    return nb_alpha_ml(data.y[rows], mu)


def month_columns(months, first_day, S):
    """The columns every model reads, for a table of months (Date, cases, population): the offset,
    the incidence rate and its log, the month's midpoint day (counted from first_day, the first day of
    the daily weather) and the seasonal terms.  A month without a count (a month to forecast) gets no
    rate; the forecast fills its memory with its own values."""
    m = months.copy()
    m["offset"] = np.log(m["population"]/1e5)
    m["rate"] = m["cases"]/m["population"]*1e5
    m["log_rate"] = np.log(np.maximum(m["rate"], 1e-3))
    mid = m["Date"] + pd.to_timedelta(m["Date"].dt.days_in_month//2, unit="D")
    m["day"] = (mid - pd.Timestamp(first_day)).dt.days                 # the month's midpoint day
    phase = 2*np.pi*(mid.dt.dayofyear - 1)/np.where(mid.dt.is_leap_year, 366.0, 365.0)
    m["const"] = 1.0
    for k in range(1, max(S.harmonics, S.reference_harmonics) + 1):
        m[f"sin{k}"] = np.sin(k*phase)
        m[f"cos{k}"] = np.cos(k*phase)
    # the linear trend (read only when S.trend): years from S.trend_zero to the month's midpoint.  A known
    # function of the date, so a month to forecast gets its value exactly like a past month.
    m["trend"] = (mid - pd.Timestamp(S.trend_zero)).dt.days.to_numpy(float)/365.25
    return m


def load_data(S=None):
    """Read the workbooks and build the Data object."""
    S = S or Settings()
    cases = read_cases(S)
    daily = read_climate(S)
    n = len(cases)
    n_val = int(round(n*S.validation_fraction))
    cases["split"] = np.where(np.arange(n) < n - n_val, "training", "validation")
    cases = month_columns(cases, daily["Date"].iloc[0], S)
    ticks = simulate_ticks(daily["Date"], daily["T"])
    return Data(S, cases, daily, ticks)
