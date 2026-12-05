# MATLAB figures: DD-SINDy, the DLM, the comparison and the ticks

Function files that read the CSV files the Python analysis writes to `results/figure_data/`
(`run_all.py`, or notebook 04).  Nothing is refitted and no input is changed.  Written for
MATLAB R2016b or later (no toolboxes); every script was run end to end in GNU Octave 8.4.

## Run

From this folder (`matlab/`), or with the results folder as the first argument:

```matlab
make_matlab_figures                                     % everything below, in one call
make_matlab_figures('C:\path\to\results')               % another results folder
plot_ddsindy_train_valid('models', {'c+A/cal', 'M0'})   % chosen DD-SINDy candidates (codes or full names)
plot_dlnm_train_valid('models', {'DLM', 'SARIMAX'})     % chosen DLM-side models
plot_comparison_train_valid('dd_model', 'c+A/cal')      % the comparison with another candidate
plot_ticks                                              % the tick model and the tick calibration
plot_memory_window                                      % how far back the kernels reach (memory window)
plot_joint_ticks                                        % tick parameters estimated with the model (run_joint.py)
plot_joint_ticks('label', 'four')                       % one set of parameters (six, four, screen)
```

Every function takes the options `'folder'` (the results folder; default `../results`),
`'outdir'` (default `<folder>/matlab_figures`), `'visible'` (`'off'`) and `'dpi'` (200).
Outputs are PNG plus an editable `.fig` for every figure, and the metrics as CSV.

GNU Octave draws the same content with its own fonts.  On a machine without a display run it
under `xvfb-run` (`xvfb-run -a octave --no-gui --eval "make_matlab_figures"`); Octave also needs
the FreeSans font (Debian/Ubuntu package `fonts-freefont-otf`).

## Model codes

DD-SINDy candidates are named by their mechanism groups and lag axis, e.g. `c+A+Na/dd`
(incidence memory + temperature activity + simulated adults, degree-day lags) or `c+A/cal`
(calendar lags); `M0` is the season-only baseline.  The DLM side (a
distributed-lag model linear in the exposure; file names call it `dlnm`): `DLM` (the pre-declared
exposure), `DLM, <exposure>` (the same model with another exposure: a sensitivity check),
`M0 (season only)`, `SARIMAX`, `seasonal naive` and `seasonal naive (recursive)`.

## Figures

| File | Content |
|---|---|
| `ddsindy_train_valid_<code>` | complete record of one candidate: fit on all training months, rolling-origin CV forecasts, validation (rolling 6-month origins and one forecast from Nov 2022); the selected model also the free-running recursion |
| `ddsindy_train_valid_all_p<k>` | every candidate in small panels, 8 per page, sorted by CV RMSE |
| `ddsindy_validation_overlay` | every candidate on the validation months, and CV vs validation RMSE by candidate |
| `dlnm_train_valid_<model>` | complete record of one DLM-side model |
| `dlnm_train_valid_all_models`, `dlnm_validation_overlay` | every DLM-side model; validation overlay and CV vs validation RMSE |
| `comparison_train_valid_record` | Jan 2009 - May 2026: (a) fit on all training months + one forecast from Nov 2022; (b) rolling-origin forecasts |
| `comparison_validation_zoom` | the validation months: DD-SINDy, the DLM, SARIMAX and the baselines |
| `comparison_validation_rmse` | validation RMSE grouped by forecast protocol |
| `comparison_nested_h2h` | the nested months: DD-SINDy's nested procedure against the DLM; the two months whose squared errors differ most are labelled |
| `comparison_error_by_month` | RMSE by calendar month: training fit; validation, one origin |
| `simple_train_valid_ddsindy`, `_dlnm`, `_selected` | the simple view: fit on all training months, then one forecast from Nov 2022 (same rule for both methods) |
| `ticks_simulated` | the Wu et al. (2013) tick model driven by the Ontario temperatures |
| `ticks_calibration` | the tick parameters calibrated through DD-SINDy: estimate vs published in the search range, the swarm, the tick season, the forecasts |
| `ticks_identifiability` | which tick parameters monthly cases can inform through the model |
| `ticks_joint_selection_<six, four, screen>` | tick parameters estimated jointly with the choice of the model (run_joint.py): the best candidates, the CV landscape over two tick parameters, small parameter steps, the nested comparison by fold (sequential, select then calibrate, joint) and the validation forecasts |
| `ddsindy_memory_window` | the memory-window check: CV, nested and validation RMSE against the window on each lag axis, and the kernels of every window |
| `ddsindy_memory_window_forecasts` | the nested and the one-origin validation forecasts of every window |

Metrics: `ddsindy_candidate_metrics.csv`, `dlnm_model_metrics.csv`, `comparison_metrics.csv`,
`simple_metrics.csv`.

Any candidate other than the selected one is a post-hoc display, and the figures say so:
choosing one because it does best on the validation months would turn those months into
training data.

## Files

| File | Role |
|---|---|
| `make_matlab_figures.m` | runs everything |
| `plot_ddsindy_train_valid.m`, `plot_dlnm_train_valid.m`, `plot_comparison_train_valid.m`, `plot_simple_train_valid.m`, `plot_ticks.m`, `plot_memory_window.m`, `plot_joint_ticks.m` | the figures |
| `lyme_read.m` | reads one `figure_data/*.csv` into a struct of columns (dates as datenums in `.dn`) |
| `lyme_info.m`, `lyme_pick.m`, `lyme_rmse.m`, `lyme_segments.m`, `lyme_record_axes.m`, `lyme_rotated_labels.m`, `lyme_suptitle.m`, `lyme_style.m`, `lyme_options.m`, `lyme_save.m` | small helpers |
