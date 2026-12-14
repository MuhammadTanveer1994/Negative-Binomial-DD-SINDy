# Methods in the code

This page describes what the code computes and where. The paper gives the full methods and the reasoning
behind them; every setting named here is in [`simple_lyme/settings.py`](../simple_lyme/settings.py), one
commented line each.

## In plain words

Each month's expected number of cases is the population times a seasonal baseline, scaled up or down by a
few memory terms. A memory term looks back over a window (σ months, or σ years' worth of warmth) at one
driver: past incidence, temperature-driven activity, recent degree-days and winter cold, or the simulated
numbers of infected questing nymphs and adults. It weights every past day by a smooth curve, the kernel,
fitted from the data. Kernels that add little are removed. The window and the other settings are chosen by
forecasting six months ahead from eleven past origins, and the chosen model must not blow up when it
forecasts the second half of the training period on its own.

## The DD-SINDy model

$$\log\mu(t)=\log\frac{N(t)}{10^5}+\beta_0+\sum_{k=1}^{H}\big[\gamma_k\sin 2\pi k\varphi+\delta_k\cos 2\pi k\varphi\big]
+\sum_{\ell}M_\ell(t),\qquad Y(t)\sim\mathrm{NegBin}(\mu(t),\alpha)$$

with one memory term per driver,

$$M_\ell(t)=\int_{d_\ell}^{\sigma}K_\ell(a)\,x_\ell(t-a)\,da\quad\text{(calendar lags, $a$ in months)},\qquad
M_\ell(t)=\int_{0}^{\sigma_{DD}}K_\ell(a)\,x_\ell\big(s_\ell(t,a)\big)\,da\quad\text{(degree-day lags, $a$ in 1000 DD)},$$

$$s_\ell(t,a)=C^{-1}\big(C(t-d_\ell)-1000\,a\big):$$

the day at which the degree-day clock $C$ (cumulative $\max(T-T_b,0)+0.5$ per day) stood $1000a$
degree-days below its reading at $t-d_\ell$. $d_\ell=30$ days for the incidence memory $c$ (it reads only
earlier months) and 0 for every other driver.

* **Baseline**: the population offset, an intercept and $H$ seasonal harmonics (`harmonics`, default 2).
  Nothing else: no trend (`trend`, default `False`; a linear trend is the sensitivity analysis below), no COVID
  or pre-2016 indicator.
* **M0 (season only)**: offset, intercept and two harmonics (`reference_harmonics`); season + trend with
  `trend=True`, where it keeps the name "M0 (season only)" in tables and file names. It is the rung of the
  ladder without memory terms, the reference of every skill score, the source of the negative-binomial
  dispersion and the seasonal control of the DLM, whatever $H$ is. With $H = 2$ every memory model
  contains M0.
* **Memory**: five mechanism groups, each a daily (or monthly) driver read through a kernel:

  | group | drivers | |
  |---|---|---|
  | `c` | past incidence | log rate per 100,000, monthly values interpolated between month midpoints, never past the previous month's midpoint |
  | `A` | temperature activity | $e^{\omega T}$, $T$ the daily mean temperature in °C (so $\omega$ is per °C); the anomaly is taken after the exponential |
  | `climate` | `Dc`, `W` | degree-days above $T_b$ over the past year; winter cold ($\max(0,-T_{min})$) |
  | `Nq` | simulated nymphs | infected questing nymphs, Wu et al. (2013) model, published parameters |
  | `Na` | simulated adults | infected questing adults, same simulation |

  Weather drivers are departures from their day-of-year mean (`weather_anomaly=True`), standardised on
  2009-2015; tick drivers are standardised (they keep their seasonal cycle).
* **Kernels**: $K_\ell(a)=\sum_{r=0}^{2}\xi_{\ell r}P_r(a)$, quadratic in the lag (Legendre polynomials on
  the window), so the model is linear in $\xi$ and is fitted by negative-binomial regression. Drivers whose
  standardised coefficients are small (RMS below $\lambda$) are removed whole and the model is refitted
  (sequential thresholding; $\lambda=0$ removes nothing).
* **The integrals** (`library.py`). Calendar axis: the trapezoid rule on daily nodes. Degree-day axis: a sum
  over the days back from $t-d_\ell$; each day enters with its own degree-days (/1000) as its weight, with
  the kernel read at the near end of that day's stretch of the lag axis. Every day that starts inside the
  window counts whole, so the sum over-integrates the window by up to one day's degree-days (at most 0.41%
  for the selected model). A check refits the model with every day integrated exactly over its own stretch
  (`quadrature="exact"`).
* **Settings** $\rho=(\sigma,\omega,T_b,\lambda)$: memory window, temperature sensitivity of activity, base
  temperature and sparsity threshold, searched on a grid.
* **Dispersion** $\alpha$: maximum likelihood around M0 on the training months, then fixed. Where a score has
  to be free of later data (the nested cross-validation, and the cross-validation of the DLM and of the
  biological kernel) every fold estimates its own $\alpha$ from its training months. The setting `alpha_fixed`
  holds $\alpha$ at a given value in every fit and fold instead (a check of the IRLS weights
  $\mu/(1+\alpha\mu)$); the prediction intervals keep their own dispersion, estimated from forecast errors.
* **Forecasts** are plug-in recursions: the weather and tick drivers are read as observed (the forecast is
  conditional on the weather that happened), and after the origin the incidence memory reads the model's own
  mean forecasts. A negative-binomial interval around such a forecast covers one month's count given that
  path; it leaves out the uncertainty of the counts fed back in. The recursion is a plug-in solution, not the
  mean of the stochastic process: the kernels are fitted to noisy observed log rates, but the forecast feeds
  back the logarithm of smooth means ($\mathrm{E}\log Y\approx\log\mu-(\alpha+1/\mu)/2$ for a
  negative-binomial count). `run_future.py` instead simulates counts and feeds them back.
* **Floor of the incidence memory**: $c=\log(\max(\text{rate},10^{-3}))$ per 100,000. No month of the data
  has zero cases (the smallest count is 1, in a reconstructed month; 3 among the observed months), and no
  forecast mean falls below 2 cases, so the floor never binds.

## What is computed

| step | function | what it does |
|---|---|---|
| data | `data.load_data` | 209 months (Jan 2009 - May 2026): 84 reconstructed (2009-2015, annual totals split with 2016's monthly shares), 120 observed, 5 provisional; the last 42 months (20%) are the validation months; daily weather; simulated ticks |
| folds | `Data.folds` | 11 rolling origins, Dec 2016 - Dec 2021, each forecasting 6 months (66 months, Jan 2017 - Jun 2022) |
| ladder | `search.run_ladder` | M0 and all 31 combinations of the groups, on both lag axes: 63 candidates, each at its best grid point |
| selection | `search.select` | lowest CV RMSE that passes the **stability gate** (fit the first half of the training months, forecast the second half once; reject if the forecast exceeds 2x the largest month) |
| validation | `pipeline.ddsindy_final` | fit on all training months; forecast Dec 2022 - May 2026 once from Nov 2022 and with rolling 6-month origins; the contribution of every term |
| nested CV | `nested.nested_cv` | the whole choice (63 candidates, grids, gate, dispersion) repeated inside each outer fold from its earlier folds only; outer folds 3-11 = 54 months; 95% interval coverage. **The principal comparison.** |
| physiological time | `checks.axis_comparison` | the selected mechanisms on calendar against degree-day lags, paired on the CV months |
| negative control | `checks.null_test` | the selected model with its weather and tick drivers year-shuffled (200 shuffles), one-sided p |
| kernel bands | `checks.kernel_bands` | 200 moving-block bootstrap refits: 95% bands, share of refits keeping each driver, share of the lag range where the band includes 0, split-half correlation |
| quadrature | `checks.quadrature_check` | how much the daily sums over-integrate each window; the model refitted with exact integration |
| observed targets | `checks.observed_targets` | the selected model, same settings, fitted only to observed months (2009-2015 kept as memory, never fitted) |
| grid edge | `checks.edge_check` | CV RMSE with the settings on the edge of the grid moved one and two steps beyond it (descriptive) |
| memory window | `checks.window_check` | the selected mechanisms with the window fixed at 3 ... 30 months (calendar) or 0.25 ... 2.5 years of warmth (degree-day), the other settings re-searched, on the same fitted and CV months |
| tick parameters | `tick_parameters`, `tick_calibration.tick_procedure` | which of the 35 Wu et al. (2013) parameters monthly cases can inform (local identifiability screen through the selected model); those parameters estimated by particle swarm through DD-SINDy; the calibration judged on the validation months and in a nested check |
| biological kernel | `bio_kernel` | cases = infected nymphs and adults x time outdoors, delayed by a gamma bite-to-report delay, x last season's incidence; a no-ticks control |
| DLM | `dlnm` | negative-binomial distributed-lag model, linear in one pre-declared exposure, natural spline in lags 0-12, M0's seasonal baseline; nothing is chosen from the data, so no nested loop |
| comparators | `dlnm` | M0, seasonal naive (updated and recursive), SARIMAX(1,0,0)(1,1,0)$_{12}$ (order fixed in advance, not tuned) |
| comparison | `compare`, `pipeline.comparison` | RMSE, MAE, skill with a 12-month block-bootstrap interval and a Diebold-Mariano p, on the nested, CV and validation months |

Every regression model is fitted to the same training months and scored on the same months.

**Reading the p-values.** The Diebold-Mariano test (h = 6) assumes forecasts at most six months ahead, which
holds on the rolling-origin months (CV, nested CV, rolling validation). The one-origin validation forecasts
run 1-42 months ahead from one origin, so their p-values are descriptive only (column `DM p (descriptive)`)
and no advantage is declared there. An advantage is declared only when the skill interval lies above 0 and
p < 0.05.

## The distributed-lag benchmark (DLM)

A distributed-lag model that is linear in one exposure, with a natural cubic spline (4 basis functions) over
lags 0-12 months: the special case of a DLNM whose exposure-response is a straight line. The paper calls it
the DLM; the files keep the name `dlnm` (`dlnm.py`, `02_DLNM.ipynb`, `dlnm_results.xlsx`, `figures/dlnm/`).
The exposure (`dlnm_exposure`) is the monthly maximum of the daily maximum temperature (the month's hottest
day), as a departure from its month-of-year mean over 2009-2015. It was chosen by a screen of 14 candidate
exposures in an earlier version of this analysis and is pre-declared here; `fig02` shows the other
exposures as a sensitivity check only.

## The extra analyses

* **Memory window** (`checks.window_check`, run by `run_all.py`; `run_window.py` on a finished run): how the
  forecasts and kernels change when the window is shorter or longer. The whole selection can also be redone
  with short windows only (see "Reproducing the paper" in the README).
* **Tick parameters through DD-SINDy** (`tick_calibration.py`, `tick_parameters.py`; `run_ticks.py`): for
  candidate values θ the tick model is re-simulated, the drivers rebuilt, the model refitted at every CV
  origin, and a particle swarm looks for the θ with the lowest CV RMSE. This is a calibration by a forecast
  score (no tick data, no likelihood). `tick_select` chooses the parameters: `"identifiable"` (default; a
  local identifiability screen, Brun et al. 2001), `"listed"` (the names in `tick_free`), a group of
  Wu et al. (2013) parameters, or `"none"`. The calibration is judged on unseen months: the one-origin
  validation forecast and a nested check that repeats the screen, the choice and the swarm inside every outer
  fold. It never feeds the main analysis.
* **Tick parameters estimated jointly with the model** (`joint.py`; `run_joint.py`): the swarm runs inside the
  outer loop for every candidate that reads a tick driver, and the model, its settings and the tick
  parameters are chosen together; compared with the sequential choice on the development months and in a
  nested comparison. Every part is saved as it finishes (`results/joint_ticks_parts/`), so an interrupted
  run continues where it stopped.
* **Without the seasonal harmonics** (`harmonics=0`): the season must then come from the drivers; with
  `weather_anomaly=False` the weather drivers keep their seasonal cycle.

## The analysis with a linear trend (sensitivity analysis)

Province-wide counts mix two processes with mostly different drivers and timescales: year-to-year changes
within areas where the tick is already established, and the growth of those areas together with changes in
awareness and testing. The main analysis has no trend term (`trend=False`, the default): only the memory terms
can follow the growth. With `trend=True` (the sensitivity analysis of the paper) a linear trend in time
(log scale) enters the baseline of **every** regression model (M0 becomes season + trend, every DD-SINDy candidate
gets it, and so does the DLM):

$$\log\mu(t)=\log\frac{N(t)}{10^5}+\beta_0+\sum_{k=1}^{2}\big[\gamma_k\sin 2\pi k\varphi+\delta_k\cos 2\pi k\varphi\big]
+\beta_T\,\tau(t)+\sum_{\ell}M_\ell(t),$$

with $\tau(t)$ the years from 1 January 2016 (`trend_zero`) to the middle of month $t$, so $e^{\beta_T}$ is the
yearly growth factor. The trend is fitted with the other baseline terms, never thresholded, refitted at every
forecast origin and carried into every forecast. The dispersion is then estimated around season + trend.
SARIMAX and the seasonal naive forecast have no trend term in either case. In tables and file names M0 keeps
its name "M0 (season only)"; in a trend run every summary and figure says "season + trend".
`--set trend=True --set results_dir=results_trend` makes this run; `compare_trend.py` puts it beside the main
analysis on the same months. A run folder made before the trend option existed has no `trend` entry in its
`settings.json` and was made without the trend.

**Another denominator** (`population_column`). The offset and the incidence rate can use another column of
the cases workbook, for example the population living in estimated risk areas. The column must be given for
every month with a count (nothing is filled in); months to forecast continue its log-linear growth of the
last ten years. This
option has been tested with a synthetic column only (`tests/test_population_column.py`).

## Forecasting ahead with unknown weather (`run_future.py`, `future.py`)

The model selected in a finished run keeps its form and settings, and its coefficients are refitted to every
month up to the forecast origin. The months to forecast are added without counts. Their weather is not known,
so each earlier year of the record supplies one scenario (the same calendar days, "analog years"; for two
years ahead, two consecutive earlier years), and the tick model is re-run on each. The forecast runs month by
month and feeds its own values back as incidence memory. For the intervals, 400 paths per scenario draw each
month's count from the negative binomial and feed the drawn count back (a drawn zero as half a case), with the
dispersion of the model's own forecasts from earlier origins: one for leads of 1-12 months and one for 13-24
months (never smaller than the one before). Each calendar year
gets a total: the months of that year reported before the forecast starts, plus the forecast months. When
months after the origin have been reported since (a backtest), the forecast is scored on them: RMSE, the
recursive seasonal naive forecast from the same origin, the coverage of the intervals, and the same forecast
with the weather that happened. The intervals leave out the uncertainty of the coefficients and of the model
choice.

Months are written YYYY-MM. `--start` is the first month to forecast; the forecast is made from the month
before it with the data up to that month only, so the months reported since show how it is doing. `--end` is
the last month to forecast. `--data data/updated` uses the updated records (cases to August 2026), while the
model and its settings still come from `--results`.

## Things to know when reading the results

* The validation months were inspected during development, so validation is retrospective, not a blind
  test; the selection metric (RMSE) was chosen after they had been seen.
* The CV score is rugged in the memory window: neighbouring windows can score very differently, so a finer
  grid can find narrow minima. The nested cross-validation shows what such minima are worth.
* Without the trend, the score keeps improving towards long memory windows (the grid-edge check): the long
  incidence memory partly stands in for the growth of the endemic area. With the trend, the selected window is
  the shortest of the grid on calendar lags, and the window check shows that shorter windows score worse.
* A linear trend extrapolates a constant growth rate: forecasts with it overshoot when the growth slows
  (2023-2025 in this record).
* The tick calibration, the joint estimation and the biological kernel are conditional and descriptive:
  they never feed the main analysis.
