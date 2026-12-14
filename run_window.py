"""The memory-window check alone, on a finished run: what happens to the forecasts and the kernels when
the memory window (how far back every kernel reaches) is shorter or longer.

    python run_window.py                                    # the run in results/, its own settings
    python run_window.py --set "window_months=(3, 6, 12)" --set "window_warmth_years=(0.25, 0.5, 1.0)"
    python run_window.py --jobs 8 --results results_memory6 # a run made with other grids

It reads the ladder and the selected model of <results>/ddsindy_results.xlsx (run_all.py or notebook 01
first) and uses the settings that run was made with (its settings.json; settings added since then keep
their defaults; --set changes any of them).  It runs checks.window_check, adds the sheets window_check,
window_kernels and window_forecasts to ddsindy_results.xlsx, writes figure_data/ddsindy_window_*.csv and
draws dd13_memory_window and dd14_memory_window_forecasts (results/figures/ddsindy/).  Nothing else in
the results changes.  The windows can only be as long as the longest window of the grid
(Settings.sigma_months, sigma_warmth_years): longer ones would need a longer memory history than the
fitted months have.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from run_all import _setting
from simple_lyme import Settings, checks, figures, load_data
from simple_lyme.pipeline import save_tables


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--results", default="results", help="results folder of the run (relative to this folder)")
    ap.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    out = Path(a.results) if Path(a.results).is_absolute() else Path(__file__).resolve().parent/a.results
    S = Settings.of_run(out, n_jobs=a.jobs, **dict(a.set))     # the run's own settings, changed by --set
    t0 = time.time()
    data = load_data(S)
    wb = pd.read_excel(out/"ddsindy_results.xlsx", sheet_name=None)
    ladder = wb["ladder"]
    ladder["terms"] = ladder["terms"].fillna("").astype(str)
    model = wb["summary"].set_index("item")["value"]["model"]
    selected = ladder[ladder["model"] == model].iloc[0]
    res = checks.window_check(data, ladder, selected)
    if res is None:
        print("the selected model has no memory terms: nothing to check")
        return
    table, kern, fc = res
    wb.update({"window_check": table, "window_kernels": kern, "window_forecasts": fc})
    save_tables(out/"ddsindy_results.xlsx", wb)
    fd_dir = out/"figure_data"
    if fd_dir.exists():
        for name, t in (("ddsindy_window_check", table), ("ddsindy_window_kernels", kern),
                        ("ddsindy_window_forecasts", fc)):
            t = t.copy()
            if "Date" in t:
                t["Date"] = pd.to_datetime(t["Date"]).dt.strftime("%Y-%m-%d")
            t.to_csv(fd_dir/f"{name}.csv", index=False)
        for name in ("dd13_memory_window", "dd14_memory_window_forecasts"):
            print("figure:", figures.make_one(S, name))
    cols = ["axis", "sigma", "reach_months_median", "history_months", "fitted_months_if_widest", "omega", "t_base", "lam",
            "kept", "cv_rmse", "nested_rmse", "validation_rmse_one_origin", "gate_passes", "selected", "reference"]
    text = table[cols].to_string(index=False, float_format=lambda v: f"{v:.4g}")
    (out/"window_check.txt").write_text(text + "\n")
    print(text)
    print(f"\n{(time.time() - t0)/60:.1f} min; written to {out/'ddsindy_results.xlsx'} (sheets window_*)")


if __name__ == "__main__":
    main()
