"""Every setting of the analysis, in one place.

Make one Settings object and hand it to every function:

    S = Settings()                     # the full analysis
    S = Settings.quick_test()          # tiny grids, for checking that everything runs
    S = Settings(n_null=100)           # change any setting by name

The object cannot be changed after it is made (a frozen dataclass), so parallel workers
always see exactly the settings of the run.
"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    # ---- input and output files ------------------------------------------------------------
    cases_file: str = str(PROJECT_DIR / "data" / "human_cases_lyme_Ontario.xlsx")
    climate_file: str = str(PROJECT_DIR / "data" / "climate_daily_Ontario.xlsx")
    results_dir: str = str(PROJECT_DIR / "results")

    # ---- study design ---------------------------------------------------------------------
    validation_fraction: float = 0.20   # the last 20% of the months with a count are held out
    horizon: int = 6                    # months forecast from each rolling origin
    first_origin: str = "2016-12"       # first CV origin; the 2009-2015 months are split with
    #                                     2016's monthly shares, so no fold may end before 2016
    reconstructed_years: tuple = (2009, 2015)   # years whose months were rebuilt from annual totals
    reference_end: str = "2015-12-31"   # weather climatologies and standardisation use days up to here
    fit_reconstructed: bool = True      # False: 2009-2015 months are memory history, never fitted
    min_train_months: int = 24          # a fold needs at least this many fitted months
    first_fitted: str = ""              # "": fit from the first month whose WIDEST searched memory window
    #                                     (and the DLM's lags) lies inside the record: Sep 2011 with windows
    #                                     up to 30 months / 2.5 years of warmth, Jan 2010 (the DLM's 12 lags)
    #                                     with windows up to 6 months / 0.5 years of warmth; the earlier
    #                                     months are memory history only.
    #                                     "2011-09": fit from this month on - e.g. to keep the fitted months
    #                                     of the main analysis when only short windows are searched

    # ---- DD-SINDy: the memory terms ----------------------------------------------------------
    # Five mechanism groups.  The ladder fits every combination of them (31 models), each on both
    # lag axes, plus M0 (season only: offset + intercept + reference_harmonics sine/cosine pairs).
    groups: tuple = (("c", ("c",)),                # past incidence (log rate, months before t)
                     ("A", ("A",)),                # temperature activity exp(omega T)
                     ("climate", ("Dc", "W")),     # degree-days of the past year, winter cold
                     ("Nq", ("Nq",)),              # simulated infected questing nymphs
                     ("Na", ("Na",)))              # simulated infected questing adults
    axes: tuple = ("calendar", "degree-day")
    sigma_months: tuple = (12, 18, 24, 30)              # memory window, calendar axis
    sigma_warmth_years: tuple = (1.0, 1.5, 2.0, 2.5)    # memory window, degree-day axis
    omega: tuple = (0.05, 0.10, 0.15, 0.20)             # per degree C (A = exp(omega T), T in C); only with A
    t_base: tuple = (0.0, 4.0, 8.0)                     # only on the degree-day axis or with Dc
    lam: tuple = (0.001, 0.02, 0.05, 0.10, 0.20)          # sparsity threshold (0: no thresholding)
    n_basis: int = 3                    # Legendre polynomials of degree 0, 1, 2: quadratic kernels
    harmonics: int = 2                  # seasonal sine/cosine pairs in the baseline of the models
    #                                     with memory terms.  0 = no seasonal terms: the season must
    #                                     then come from the drivers, so set weather_anomaly=False
    #                                     too (anomalies have no seasonal cycle of their own)
    reference_harmonics: int = 2        # pairs in M0 (season only), the reference of every skill
    #                                     score, the source of the NB dispersion, and the DLM's
    #                                     seasonal control: fixed, whatever `harmonics` is
    alpha_fixed: float = None           # NB dispersion of every regression fit (M0, DD-SINDy, the DLM), in every
    #                                     fold and in the final fits.  None (default) = estimated by maximum
    #                                     likelihood around M0 on the months being fitted.  A number, e.g. 0.1,
    #                                     holds it fixed instead (a sensitivity check of the IRLS weights
    #                                     mu/(1 + alpha mu)).  The prediction intervals keep their own dispersion,
    #                                     estimated from each model's forecast errors.
    trend: bool = False                 # False (default, the main analysis): no trend term.  True: a linear trend in
    #                                     time (log scale) in the baseline of EVERY regression model - M0, the
    #                                     memory models and the DLM - so each baseline is offset + intercept +
    #                                     harmonics + b_T x (years since trend_zero).  The trend stands for the
    #                                     slow growth that the weather cannot explain (the spread of the risk
    #                                     area, awareness, testing); exp(b_T) is the yearly growth factor.  It is
    #                                     a known function of the date: refitted at every origin, never
    #                                     thresholded, and carried into every forecast.  True = the sensitivity
    #                                     analysis with the trend (results_trend)
    trend_zero: str = "2016-01-01"      # the date at which the trend term is zero (years counted from it)
    population_column: str = "population"   # the column of the cases workbook behind the offset log(N/1e5) and the
    #                                     incidence rate the memory reads.  "population" (default): Ontario's
    #                                     population, missing years filled by a log-linear trend.  Any
    #                                     other column, e.g. "population_at_risk" (people living in estimated
    #                                     Lyme disease risk areas, from Public Health Ontario's yearly maps), makes
    #                                     the model one of incidence among the population at risk; that column
    #                                     must be given for every month with a count (nothing is filled in), and
    #                                     months to forecast continue its log-linear growth of the last ten years (future.py)
    weather_anomaly: bool = True        # weather drivers as departures from their day-of-year mean
    clock_floor: float = 0.5            # degree-days added every day, so the clock never stops
    quadrature: str = "daily"           # "daily": the kernel integral as a sum over days (library.py);
    #                                     "exact": each day's stretch of the lag axis integrated
    #                                     exactly (used by the quadrature check)
    stability_factor: float = 2.0       # gate: a free forecast may not exceed 2x the largest month

    # ---- DD-SINDy: the extra analyses ---------------------------------------------------------
    run_nested: bool = True             # nested CV of the whole selection procedure
    n_null: int = 200                   # year-shuffled weather replicates
    n_boot: int = 200                   # moving-block bootstrap refits for the kernel bands
    boot_block: int = 12                # months per bootstrap block
    # tick parameters calibrated through DD-SINDy (tick_calibration.py; the parameters and the screen
    # that chooses them are in tick_parameters.py):
    #   "identifiable"  among the 35 parameters of the Wu et al. (2013) model, the ones monthly cases can
    #                   pin down through the model (jointly identifiable in the local screen)
    #   "listed"        exactly the names in tick_free (search ranges from tick_parameters.CATALOGUE,
    #                   or give (name, lower, upper, scale) tuples); "listed" + the default tick_free
    #                   gives the four-parameter calibration
    #   a group         every Wu et al. (2013) parameter of one group: "development", "mortality",
    #                   "feeding and host finding", "reproduction", "hosts" (what-if runs)
    #   "none"          no calibration
    tick_select: str = "identifiable"
    tick_free: tuple = ("m7", "D3_a", "D3_b", "diapause_doy")   # nymph mortality, D3(T) = a T^b, diapause
    tick_max_free: int = 4              # "identifiable": at most this many parameters
    tick_ident_threshold: float = 1.0   # "identifiable": joint 95% half-width < this x half the search range
    tick_nested: bool = True            # repeat screen + choice + swarm inside every nested outer fold
    tick_particles: int = 10
    tick_iterations: int = 200
    # tick parameters estimated JOINTLY with the choice of the model (joint.py, run_joint.py; the main
    # analysis does not use them): every candidate that reads a tick driver gets the screen, the swarm
    # (tick_particles x tick_iterations) and then the grid over its settings with the estimates fixed;
    # joint_rounds = 2 runs the swarm again where the grid moved the settings.  joint_keep = k > 0 is a
    # cheaper variant: a short swarm (joint_short_particles x joint_short_iterations) for every
    # candidate and the full one for the k best only
    joint_keep: int = 0
    joint_rounds: int = 1
    joint_short_particles: int = 5
    joint_short_iterations: int = 4
    bio_starts: int = 2                 # Nelder-Mead starts of the biological kernel

    # ---- the extra checks behind the figures (extras.py; they never change the analysis) ---------
    run_figures: bool = True            # run_all.py: the extra checks, the figure data and every figure
    n_null_reselect: int = 40           # year-shuffled replicates with the axis and settings re-selected
    n_synthetic: int = 30               # simulated count series per size of a planted effect
    synthetic_amplitudes: tuple = (0.0, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6)   # sizes of the planted effects
    n_analog_years: int = 5             # earlier years used as the "weather unknown" analogs

    # ---- the memory-window check (checks.window_check): the selected mechanisms with the window fixed
    # at each of these lengths (the other settings re-searched), on the same fitted and CV months; windows
    # longer than the longest of the grid are skipped (they would need a longer history)
    window_check: bool = True
    window_months: tuple = (3, 6, 9, 12, 18, 24, 30)                     # calendar axis
    window_warmth_years: tuple = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5)   # degree-day axis

    # ---- the DLM benchmark (called "DLNM" in names: dlnm_*) -----------------------------------
    # A distributed-lag model, linear in one exposure, with a natural spline over the lags.
    # "max_of_daily_max": the monthly MAXIMUM of the daily maximum temperature - the exposure the
    # screen of 14 candidate exposures selected in an earlier version of this analysis ("MaxTemp");
    # "mean_of_daily_max" and
    # "mean_temp" are the alternatives.
    dlnm_exposure: str = "max_of_daily_max"
    dlnm_max_lag: int = 12
    dlnm_lag_df: int = 4                # natural cubic spline in the lag, 4 basis functions

    # ---- comparison ---------------------------------------------------------------------------
    n_boot_ci: int = 2000               # circular block bootstrap for skill intervals
    ci_block: int = 12

    # ---- computing ----------------------------------------------------------------------------
    n_jobs: int = 0                     # 0: all CPUs but one; 1: no parallel workers
    seed: int = 20261029

    @classmethod
    def quick_test(cls, **changes):
        """Tiny grids and few replicates: checks that every step runs.  Its numbers mean nothing."""
        small = dict(sigma_months=(18, 30), sigma_warmth_years=(1.5, 2.5), omega=(0.1,),
                     t_base=(4.0,), lam=(0.0, 0.05), n_null=9, n_boot=10, n_boot_ci=200,
                     tick_particles=3, tick_iterations=2, bio_starts=1,
                     joint_keep=2, joint_short_particles=2, joint_short_iterations=1,
                     n_null_reselect=2, n_synthetic=3, synthetic_amplitudes=(0.0, 0.4, 1.6), n_analog_years=2,
                     window_months=(6, 30), window_warmth_years=(0.5, 2.5),
                     results_dir=str(PROJECT_DIR / "results_quick_test"))
        small.update(changes)
        return cls(**small)

    @classmethod
    def of_run(cls, results_dir, **changes):
        """The settings a finished run was made with (its settings.json), with the input files of this
        folder and results_dir = that run's folder; settings added after the run keep their defaults,
        and `changes` override (a settings.json without a 'trend' entry comes from a run made before the
        trend option existed, which had no trend).  Without a settings.json: the defaults (+ changes)."""
        import json
        from dataclasses import fields
        p = Path(results_dir)/"settings.json"
        saved = json.loads(p.read_text()) if p.exists() else {}

        def tuples(v):
            return tuple(tuples(x) for x in v) if isinstance(v, list) else v

        keep = {f.name for f in fields(cls)} - {"cases_file", "climate_file", "results_dir", "n_jobs"}
        base = {k: tuples(v) for k, v in saved.items() if k in keep}
        if saved and "trend" not in saved:      # a run made before the trend option existed had no trend
            base["trend"] = False
        base.update(results_dir=str(results_dir), **changes)
        return cls(**base)

    def with_changes(self, **changes):
        return replace(self, **changes)

    def as_dict(self):
        return asdict(self)

    # ---- small helpers --------------------------------------------------------------------------
    def drivers_of(self, terms):
        """The drivers of a model given by its group names, e.g. ("c", "climate") -> c, Dc, W."""
        g = dict(self.groups)
        return tuple(d for t in terms for d in g[t])
