#!/usr/bin/env bash
# Every run behind the paper, in order.  Each step writes its own results folder (results*/).
# Times are for a 2-CPU machine; set JOBS to the number of CPUs to use (0: all but one).
#
#   bash reproduce_paper.sh              everything
#   bash reproduce_paper.sh main trend   only some steps: main ticks joint memory harmonics trend forecasts vintages
#
# The main analysis has no trend term (Settings.trend = False, the default); `trend` repeats it with a linear
# trend in every regression model, the sensitivity analysis of the paper.
#   bash reproduce_paper.sh sensitivity  base temperature 4 C and the dispersion fixed at 0.1 and 0.01 (optional,
#                                        not in the default list and not reported in the paper; about 20 min
#                                        after the main step)
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-0}
STEPS=${*:-main ticks joint memory harmonics trend forecasts vintages}
SHORT=(--set "sigma_months=(3, 6)" --set "sigma_warmth_years=(0.25, 0.5)"
       --set "window_months=(3, 6)" --set "window_warmth_years=(0.25, 0.5)"
       --set tick_nested=False --set tick_iterations=20)
NOSEASON=(--set harmonics=0 --set "lam=(0.0, 0.02, 0.05, 0.1, 0.2)" --set tick_iterations=20)

for step in $STEPS; do
  case $step in
    main)        # the main analysis (no trend) with its checks and every figure (about 1 h): results/
      python run_all.py --jobs "$JOBS" ;;
    ticks)       # tick parameters through DD-SINDy: what calibrating each group of parameters does (small swarm,
                 # 10 particles x 20 iterations)
      python run_ticks.py --groups --jobs "$JOBS" --set tick_iterations=20 ;;
    joint)       # tick parameters estimated jointly with the choice of the model: the six parameters with the
                 # default swarm (10 particles x 200 iterations; about 12 h with the nested comparison on 2 CPUs),
                 # the four timing parameters with the small swarm (20 iterations; about 1.5 h)
      python run_joint.py --free six --jobs "$JOBS"
      python run_joint.py --free four --jobs "$JOBS" --set tick_iterations=20 ;;
    memory)      # the whole selection with memory windows of at most 6 months (about 10 min each)
      python run_all.py --jobs "$JOBS" --no-figures "${SHORT[@]}" --set results_dir=results_memory6
      python run_all.py --jobs "$JOBS" --no-figures "${SHORT[@]}" --set first_fitted=2011-09 \
          --set results_dir=results_memory6_fixed
      python compare_runs.py results results_memory6 results_memory6_fixed --out results ;;
    harmonics)   # no seasonal harmonics: weather anomalies, then raw weather (about 45 min each)
      python run_all.py --jobs "$JOBS" --no-figures "${NOSEASON[@]}" --set results_dir=results_no_harmonics_anom
      python run_all.py --jobs "$JOBS" --no-figures "${NOSEASON[@]}" --set weather_anomaly=False \
          --set results_dir=results_no_harmonics_raw ;;
    trend)       # the sensitivity analysis with a linear trend in every regression model (about 1 h):
                 # results_trend/, and both runs side by side in results/trend_comparison.xlsx
      python run_all.py --jobs "$JOBS" --set trend=True --set results_dir=results_trend
      python compare_trend.py --base results --trend results_trend --out results ;;
    forecasts)   # 2026 and 2027 with the updated records (cases to Aug 2026): backtests from the start of
                 # 2023-2026, then the forecast from August 2026 to December 2027 (seconds each)
      python run_future.py --results results --data data/updated --start 2023-01 2024-01 2025-01 2026-01 --months 24
      python run_future.py --results results --data data/updated --end 2027-12
      if [ -d results_trend ]; then   # the same with the trend run, and its forecasts added to the comparison
        python run_future.py --results results_trend --data data/updated --start 2023-01 2024-01 2025-01 2026-01 \
            --months 24
        python run_future.py --results results_trend --data data/updated --end 2027-12
        python compare_trend.py --base results --trend results_trend --out results
      fi ;;
    vintages)    # the two versions of the records compared (seconds): results/vintages.xlsx
      python compare_vintages.py --out results ;;
    sensitivity) # the main analysis with T_b = 4 C only, and with the NB dispersion held at 0.1 and 0.01 (optional)
      SENS=(--jobs "$JOBS" --no-figures --set tick_nested=False --set tick_iterations=20)
      python run_all.py "${SENS[@]}" --set "t_base=(4.0,)" --set results_dir=results_tb4
      python run_all.py "${SENS[@]}" --set alpha_fixed=0.1 --set results_dir=results_alpha0.1
      python run_all.py "${SENS[@]}" --set alpha_fixed=0.01 --set results_dir=results_alpha0.01
      python compare_sensitivity.py --out results/sensitivity.xlsx
      python compare_runs.py results results_tb4 results_alpha0.1 results_alpha0.01 \
          --labels "main" "T_b = 4" "alpha = 0.1" "alpha = 0.01" --out results ;;
    *) echo "unknown step: $step (main ticks joint memory harmonics trend forecasts vintages sensitivity)"; exit 1 ;;
  esac
done
