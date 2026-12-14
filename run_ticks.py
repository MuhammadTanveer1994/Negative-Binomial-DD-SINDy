"""The tick-parameter step alone, on a finished run: which Wu et al. (2013) parameters to calibrate
through DD-SINDy, and what calibrating other ones would do.

    python run_ticks.py                         # the tick step with the settings of simple_lyme/settings.py
    python run_ticks.py --set tick_select=listed --set "tick_free=('m7', 'D4_a')"
    python run_ticks.py --groups                # what-if: the four listed parameters, the screen's choice, and every
                                                # group of Wu et al. (2013) parameters, one at a time
    python run_ticks.py --groups --jobs 8 --results results

It reads the ladder and the selected model of <results>/ddsindy_results.xlsx (run_all.py or notebook
01 first) with the settings that run was made with (its settings.json, changed by --set), runs the
screen, the particle swarm, the validation check and the nested check
(tick_calibration.tick_procedure) and writes <results>/tick_experiments.xlsx and
<results>/tick_experiments.txt.  It never changes ddsindy_results.xlsx; run_all.py does the
calibration of Settings.tick_select as part of the analysis.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from run_all import _setting
from simple_lyme import Settings, load_data
from simple_lyme import tick_parameters as TP
from simple_lyme.pipeline import save_tables
from simple_lyme.tick_calibration import tick_procedure

EXPERIMENTS = [("four timing parameters (listed)", dict(tick_select="listed")),
               ("screen's choice (identifiable)", dict(tick_select="identifiable")),
               ("development (D1-D4 laws, hardening, diapause)", dict(tick_select="development")),
               ("mortality (m1-m12, density dependence)", dict(tick_select="mortality")),
               ("feeding and host finding", dict(tick_select="feeding and host finding")),
               ("reproduction", dict(tick_select="reproduction")),
               ("hosts (mice, deer)", dict(tick_select="hosts"))]


def one_row(name, res):
    r = dict(experiment=name, select=res["select"], parameters=res["parameters"],
             n_parameters=0 if res["parameters"] == "(none)" else len(res["parameters"].split(", ")))
    for k in ("cv_rmse_published", "cv_rmse_estimate", "validation_rmse_published", "validation_rmse_calibrated",
              "validation_change_pct", "evaluations"):
        r[k] = res.get(k)
    for k, v in (res.get("nested") or {}).items():
        r[f"nested_{k}"] = v
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--groups", action="store_true", help="run every experiment in EXPERIMENTS")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--results", default="results", help="results folder of the run (relative to this folder)")
    ap.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    out = Path(a.results) if Path(a.results).is_absolute() else Path(__file__).resolve().parent/a.results
    S = Settings.of_run(out, n_jobs=a.jobs, **dict(a.set))     # the run's own settings, changed by --set
    data = load_data(S)
    wb = pd.read_excel(out/"ddsindy_results.xlsx", sheet_name=None)
    ladder = wb["ladder"]
    ladder["terms"] = ladder["terms"].fillna("").astype(str)
    model = wb["summary"].set_index("item")["value"]["model"]
    selected = ladder[ladder["model"] == model].iloc[0]
    runs = EXPERIMENTS if a.groups else [(f"settings ({S.tick_select})", {})]
    rows, sheets, screen = [], {}, None
    t0 = time.time()
    for k, (name, change) in enumerate(runs):
        d = data if not change else load_data(S.with_changes(**change))
        res = tick_procedure(d, ladder, selected)
        screen = res["screen"] if screen is None else screen
        rows.append(one_row(name, res))
        if len(res.get("table", [])):
            sheets[f"par_{k + 1}"] = res["table"].assign(experiment=name)
        if res.get("nested_folds") is not None:
            sheets[f"nested_{k + 1}"] = res["nested_folds"].assign(experiment=name)
        print(f"[{(time.time() - t0)/60:.1f} min] {name}: {rows[-1]['parameters']}; "
              + (f"CV {rows[-1]['cv_rmse_published']:.2f} -> {rows[-1]['cv_rmse_estimate']:.2f}, validation "
                 f"{rows[-1]['validation_rmse_published']:.1f} -> {rows[-1]['validation_rmse_calibrated']:.1f}"
                 + (f", nested {rows[-1]['nested_nested_rmse_published']:.1f} -> "
                    f"{rows[-1]['nested_nested_rmse_calibrated']:.1f}" if "nested_nested_rmse_published" in rows[-1]
                    else "") if rows[-1]["cv_rmse_estimate"] is not None else "nothing calibrated"), flush=True)
    summary = pd.DataFrame(rows)
    cat = TP.CATALOGUE.drop(columns=["perturbation"])
    save_tables(out/"tick_experiments.xlsx", {"summary": summary, "screen": screen, "catalogue": cat, **sheets})
    (out/"tick_experiments.txt").write_text(summary.to_string(index=False, float_format=lambda v: f"{v:.4g}") + "\n")
    print(f"\nwritten: {out/'tick_experiments.xlsx'}")


if __name__ == "__main__":
    main()
