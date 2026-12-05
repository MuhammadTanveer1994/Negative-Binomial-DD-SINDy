#!/usr/bin/env bash
# Every run behind the paper, in order.  Each step writes its own results folder (results*/).
# Times are for a 2-CPU machine; set JOBS to the number of CPUs to use (0: all but one).
#
#   bash reproduce_paper.sh              everything
#   bash reproduce_paper.sh main trend   only some steps: main ticks joint memory harmonics trend forecasts
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-0}
STEPS=${*:-main ticks joint memory harmonics trend forecasts}
SHORT=(--set "sigma_months=(3, 6)" --set "sigma_warmth_years=(0.25, 0.5)"
       --set "window_months=(3, 6)" --set "window_warmth_years=(0.25, 0.5)"
       --set tick_nested=False --set tick_iterations=20)
NOSEASON=(--set harmonics=0 --set "lam=(0.0, 0.02, 0.05, 0.1, 0.2)" --set tick_iterations=20)

for step in $STEPS; do
  case $step in
    main)        # the main analysis with every figure (about 45 min): results/
      python run_all.py --jobs "$JOBS" ;;
    ticks)       # tick parameters through DD-SINDy: what calibrating each group of parameters does
      python run_ticks.py --groups --jobs "$JOBS" ;;
    joint)       # tick parameters estimated jointly with the choice of the model (about 2 h each)
      python run_joint.py --free six --jobs "$JOBS"
      python run_joint.py --free four --jobs "$JOBS" ;;
    memory)      # the whole selection with memory windows of at most 6 months (about 10 min each)
      python run_all.py --jobs "$JOBS" --no-figures "${SHORT[@]}" --set results_dir=results_memory6
      python run_all.py --jobs "$JOBS" --no-figures "${SHORT[@]}" --set first_fitted=2011-09 \
          --set results_dir=results_memory6_fixed
      python compare_runs.py results results_memory6 results_memory6_fixed --out results ;;
    harmonics)   # no seasonal harmonics: weather anomalies, then raw weather (about 45 min each)
      python run_all.py --jobs "$JOBS" --no-figures "${NOSEASON[@]}" --set results_dir=results_no_harmonics_anom
      python run_all.py --jobs "$JOBS" --no-figures "${NOSEASON[@]}" --set weather_anomaly=False \
          --set results_dir=results_no_harmonics_raw ;;
    trend)       # the trend sensitivity analysis (about 45 min) and both runs side by side
      python run_all.py --jobs "$JOBS" --set trend=True --set results_dir=results_trend ;;
    forecasts)   # 2026 and 2027 with the updated records (cases to Aug 2026): backtests from the start of
                 # 2023-2026, then the forecast from August 2026 to December 2027, without and with the trend
      for run in results results_trend; do
        python run_future.py --results "$run" --data data/updated --start 2023-01 2024-01 2025-01 2026-01 --months 24
        python run_future.py --results "$run" --data data/updated --end 2027-12
      done
      python compare_trend.py --base results --trend results_trend ;;
    *) echo "unknown step: $step (main ticks joint memory harmonics trend forecasts)"; exit 1 ;;
  esac
done
