@echo off
rem Every run behind the paper, in order (the same steps as reproduce_paper.sh).
rem Each step writes its own results folder (results*\).  Times are for a 2-CPU machine.
cd /d "%~dp0"
if "%JOBS%"=="" set JOBS=0
set SHORT=--set "sigma_months=(3, 6)" --set "sigma_warmth_years=(0.25, 0.5)" --set "window_months=(3, 6)" --set "window_warmth_years=(0.25, 0.5)" --set tick_nested=False --set tick_iterations=20
set NOSEASON=--set harmonics=0 --set "lam=(0.0, 0.02, 0.05, 0.1, 0.2)" --set tick_iterations=20

rem main: the main analysis, without the trend (the default), and every figure (about 1 h)
python run_all.py --jobs %JOBS% || goto :error
rem ticks: tick parameters through DD-SINDy, what calibrating each group of parameters does (10 particles x 20 iterations)
python run_ticks.py --groups --jobs %JOBS% --set tick_iterations=20 || goto :error
rem joint: tick parameters estimated jointly with the choice of the model: six parameters with the default swarm
rem (10 particles x 200 iterations; about 12 h on 2 CPUs), the four timing parameters with 20 iterations (about 1.5 h)
python run_joint.py --free six --jobs %JOBS% || goto :error
python run_joint.py --free four --jobs %JOBS% --set tick_iterations=20 || goto :error
rem memory: the whole selection with memory windows of at most 6 months
python run_all.py --jobs %JOBS% --no-figures %SHORT% --set results_dir=results_memory6 || goto :error
python run_all.py --jobs %JOBS% --no-figures %SHORT% --set first_fitted=2011-09 --set results_dir=results_memory6_fixed || goto :error
python compare_runs.py results results_memory6 results_memory6_fixed --out results || goto :error
rem harmonics: no seasonal harmonics, weather anomalies and raw weather
python run_all.py --jobs %JOBS% --no-figures %NOSEASON% --set results_dir=results_no_harmonics_anom || goto :error
python run_all.py --jobs %JOBS% --no-figures %NOSEASON% --set weather_anomaly=False --set results_dir=results_no_harmonics_raw || goto :error
rem trend: the sensitivity analysis with a linear trend in every regression model (about 1 h)
python run_all.py --jobs %JOBS% --set trend=True --set results_dir=results_trend || goto :error
rem forecasts: 2026 and 2027 with the updated records (cases to Aug 2026), without and with the trend
for %%R in (results results_trend) do (
  python run_future.py --results %%R --data data/updated --start 2023-01 2024-01 2025-01 2026-01 --months 24 || goto :error
  python run_future.py --results %%R --data data/updated --end 2027-12 || goto :error
)
python compare_trend.py --base results --trend results_trend --out results || goto :error
rem vintages: the two versions of the records compared (seconds)
python compare_vintages.py --out results || goto :error
rem sensitivity (optional, not reported in the paper; remove "rem" to run): T_b = 4 C only, and the NB dispersion held at 0.1 and 0.01
rem set SENS=--jobs %JOBS% --no-figures --set tick_nested=False --set tick_iterations=20
rem python run_all.py %SENS% --set "t_base=(4.0,)" --set results_dir=results_tb4 || goto :error
rem python run_all.py %SENS% --set alpha_fixed=0.1 --set results_dir=results_alpha0.1 || goto :error
rem python run_all.py %SENS% --set alpha_fixed=0.01 --set results_dir=results_alpha0.01 || goto :error
rem python compare_sensitivity.py --out results/sensitivity.xlsx || goto :error
echo All runs finished.
goto :eof

:error
echo A step failed; see the message above.
exit /b 1
