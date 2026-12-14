# Distributed-delay sparse identification (DD-SINDy) for Lyme disease in Ontario

Code and data for the paper *Distributed-Delay Sparse Identification for Lyme Disease in Ontario: a Retrospective
Comparison with a Distributed-Lag Model* ([Author names], [year]).

The code learns a delay model of monthly reported Lyme disease cases in Ontario, Canada, from past incidence,
daily temperature and infected ticks simulated by a stage-structured tick model. Each driver enters through a
memory term whose kernel is estimated from the data, on calendar lags or on degree-day (physiological-time)
lags, and the model is fitted with a **negative-binomial likelihood** and sequential thresholding. Candidate
models are chosen by rolling-origin cross-validation and compared on unseen months with a distributed-lag model
(DLM), a season-only model (M0), SARIMAX and a seasonal naive forecast, including a nested cross-validation that
repeats the whole selection inside every fold. The baseline of the regression models has an intercept and
seasonal terms and **no trend term** (`Settings.trend = False`, the default). As a sensitivity analysis, the whole
analysis is repeated with a **linear trend in time** in the baseline of every regression model
(`--set trend=True`).

## Contents

```
run_all.py             the whole analysis: DD-SINDy, the DLM, the comparators, the comparison, every figure
run_future.py          forecasts beyond the data with unknown weather (analog-year scenarios)
run_window.py          the memory-window check on a finished run
run_ticks.py           tick-model parameters calibrated through DD-SINDy, on a finished run
run_joint.py           tick-model parameters estimated jointly with the choice of the model
compare_runs.py        finished runs side by side (e.g. the main run against short memory windows)
compare_trend.py       the main analysis (no trend) and the analysis with a linear trend, side by side
compare_vintages.py    the two versions of the records (data/ and data/updated/) compared, month by month
compare_sensitivity.py the main analysis against a fixed base temperature and a fixed dispersion (optional)
reproduce_paper.sh     every run behind the paper, in order (reproduce_paper.bat on Windows)
simple_lyme/           the package: settings, data, tick model, kernel library, fitting, selection,
                       nested CV, checks, DLM and comparators, comparison, forecasting, figures
notebooks/             the same analysis one step at a time (01 DD-SINDy, 02 DLM, 03 comparison, 04 figures)
matlab/                MATLAB / GNU Octave scripts that redraw the figures from the saved figure data
data/                  the input workbooks (data/README.md: sources, columns and the two versions)
docs/methods.md        what the code computes and where
tests/                 pytest checks
```

## Installation

Download or clone this repository, then, in its folder:

```
pip install -r requirements.txt
```

Tested with Python 3.13 (package versions in `requirements.txt`). `numba` is optional but makes the tick model
about 25 times faster; `statsmodels` is needed only for the SARIMAX comparator; `joblib` runs the folds on
several CPUs.

## Quick start

```
python run_all.py --quick      # every step on tiny grids, 2-3 minutes: checks that everything runs
python run_all.py              # the main analysis, about an hour on 2 CPUs (--jobs N for N workers)
```

The run writes `results/`:

| file | contents |
|---|---|
| `summary.txt` | the selected model, its equation, every score and check in words |
| `equation.txt` | the fitted equation of the selected model |
| `ddsindy_results.xlsx` | the ladder of candidates, selection, final fit, validation, nested CV, checks, tick parameters, biological kernel |
| `dlnm_results.xlsx` | the DLM (cross-validation, validation, lag response) and the comparators |
| `comparison.xlsx` | every forecast against DD-SINDy on the same nested, CV and validation months (RMSE, MAE, skill with block-bootstrap interval, Diebold-Mariano p) |
| `forecasts_*.csv` | every forecast in one long table |
| `figure_data/*.csv` | the numbers behind every figure (also read by the MATLAB scripts) |
| `figures/<group>/` | every figure as PNG, PDF and SVG, with the plotted numbers as a workbook |
| `settings.json` | the settings of the run |

`--no-nested` skips the nested cross-validation (the slowest step) and `--no-figures` the extra checks and
figures (about a third of the time).

## Reproducing the paper

`bash reproduce_paper.sh` (or `reproduce_paper.bat` on Windows) runs every step below in order;
`bash reproduce_paper.sh main trend` runs only some of them. Each step writes its own folder.

| step | what | command | results |
|---|---|---|---|
| `main` | the main analysis (no trend), its checks and figures (including the memory-window check and the tick-parameter calibration with its nested check) | `python run_all.py` | `results/` |
| `ticks` | tick parameters calibrated through DD-SINDy, each group of parameters in turn (10 particles x 20 iterations) | `python run_ticks.py --groups --set tick_iterations=20` | `results/tick_experiments.*` |
| `joint` | tick parameters estimated jointly with the choice of the model: the six parameters (10 particles x 200 iterations, about 12 h on 2 CPUs) and the four timing parameters (20 iterations) | `python run_joint.py --free six`, `--free four --set tick_iterations=20` | `results/joint_ticks_*` |
| `memory` | the whole selection with memory windows of at most 6 months | `run_all.py` with short grids, then `compare_runs.py` | `results_memory6*/`, `results/run_comparison.csv` |
| `harmonics` | no seasonal harmonics (weather anomalies, then raw weather) | `run_all.py --set harmonics=0 ...` | `results_no_harmonics_*/` |
| `trend` | the sensitivity analysis: the same analysis with a linear trend in every regression model, and both runs side by side | `python run_all.py --set trend=True --set results_dir=results_trend`, `compare_trend.py` | `results_trend/`, `results/trend_comparison.xlsx` |
| `forecasts` | backtests from the start of 2023-2026 and the forecast from August 2026 to December 2027, with the updated records (also for the trend run, if it exists) | `run_future.py --data data/updated ...` | `results*/future/` |
| `vintages` | the two versions of the records compared: revised counts, daily and monthly temperatures | `python compare_vintages.py --out results` | `results/vintages.xlsx` |

The exact options of every step are in `reproduce_paper.sh`. The whole set takes about a day on a 2-CPU machine,
most of it the joint estimation; `JOBS=8 bash reproduce_paper.sh` uses 8 workers.

**Two versions of the records.** The choice of the model, the cross-validation, the nested comparison and the
validation use the records to May 2026 in `data/`. The forecasts of 2026 and 2027 use the updated records to
August 2026 in `data/updated/` (`run_future.py --data data/updated`); the model and its settings still come
from the run in `results/`. See [`data/README.md`](data/README.md).

**What to expect.** The main run selects incidence memory + temperature activity + simulated infected adult
ticks (c + A + Na) on degree-day lags (σ = 2.5 years of warmth, ω = 0.2, T_b = 8 °C, λ = 0.001). The
negative-binomial dispersion is α = 0.439 around M0 (season only). RMSE in cases per month:

| | DD-SINDy | M0 (season only) | DLM | SARIMAX | seasonal naive |
|---|---|---|---|---|---|
| nested CV, 54 months (the principal comparison) | 53.8 | 92.5 | 95.3 | 36.8 | 90.2 |
| CV, 66 months (DD-SINDy was chosen on these) | 40.2 | 95.3 | 97.2 | 40.3 | 91.2 |
| validation, one forecast from Nov 2022, 42 months | 65.6 | 204.2 | 210.6 | 63.2 | 136.8 |

The nine outer folds of the nested comparison choose six different models, all of them with the incidence
memory. With the trend (`results_trend/`) the selected model is c + A + the climate group on calendar lags
(σ = 12 months, ω = 0.1, T_b = 0 °C, λ = 0.1), of which the sparsity step keeps the incidence and degree-day
(Dc) kernels; α = 0.076 around M0 + trend, the trend is +0.300 a year on the log scale (35% a year), and the
RMSE is 60.7 nested (M0 + trend 49.4, DLM + trend 47.0), 31.8 on the CV months and 136.8 on the validation
months. Each run writes these numbers to its `summary.txt`.

The forecasts beyond the data are Monte Carlo simulations with a fixed seed (`--seed`, default 1), so they repeat
exactly. From the end of August 2026 the main model expects about 2,760 cases in 2026 (2,088 of them already
reported; 90% interval 2,580-2,966) and about 3,689 in 2027 (2,872-4,609).

## Settings

Every setting is in [`simple_lyme/settings.py`](simple_lyme/settings.py), one commented line each. Change any
of them for one run by name, without editing the file:

```
python run_all.py --set "sigma_months=(12, 15, 18, 21, 24, 27, 30)" --set results_dir=results_finer
```

In Python: `Settings(sigma_months=(12, 15, 18))`, or `Settings.quick_test()` for tiny grids.

`trend` (default `False`) leaves the baseline without a trend term; `--set trend=True` puts a linear trend in time
(years since 1 January 2016, `trend_zero`) in the baseline of every regression model. `alpha_fixed` holds the
negative-binomial dispersion fixed in every fit and fold (by default it is estimated around M0: 0.439 without the
trend, 0.076 with it). `bash reproduce_paper.sh sensitivity` reruns the main analysis with `alpha_fixed=0.1`,
with `alpha_fixed=0.01` and with the base temperature fixed at 4 °C (`--set "t_base=(4.0,)"`), and
`compare_sensitivity.py` puts them side by side. These optional runs are not reported in the paper.

## Notebooks and MATLAB figures

The notebooks in `notebooks/` run the same steps as `run_all.py` one at a time and show the tables and figures
(`01_DDSINDy`, `02_DLNM`, `03_Compare`, `04_Figures`, in that order). They write to the same `results/`.

After a Python run, `make_matlab_figures` in MATLAB or GNU Octave (from `matlab/`) redraws the figures from
`results/figure_data/` as PNG and editable `.fig` files; see [`matlab/README_MATLAB.md`](matlab/README_MATLAB.md).

## Tests

```
pytest -m "not slow"     # the data, the study design, the trend and denominator options, the forecast months (seconds)
pytest -m slow           # every step of the pipeline on tiny grids, and a forecast (a few minutes)
```

## Data

The case counts come from Public Health Ontario and the Public Health Agency of Canada, and the weather from
Environment and Climate Change Canada; [`data/README.md`](data/README.md) describes the sources, the columns,
how the 2009-2015 months were rebuilt from annual totals, and how the two versions of the records differ
(`python compare_vintages.py` lists every difference). Please cite the original sources when you use the
data.

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)):

> [Author names]. Distributed-Delay Sparse Identification for Lyme Disease in Ontario: a Retrospective
> Comparison with a Distributed-Lag Model. [Journal], [year]. [DOI]

## Licence

The code is released under the MIT licence ([`LICENSE`](LICENSE)).
