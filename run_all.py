"""Run the whole analysis and write every table and figure to the results folder.

    python run_all.py              the full analysis
    python run_all.py --quick      tiny grids: checks that everything runs (numbers mean nothing)
    python run_all.py --jobs 8     parallel workers (default: all CPUs but one)
    python run_all.py --no-nested  skip the nested cross-validation (the slowest step)
    python run_all.py --no-figures skip the extra checks and the figures (figure_data.py, figures/)
    python run_all.py --set harmonics=0 --set weather_anomaly=False --set results_dir=results_no_season
                                   change any setting of settings.py by name for this run

The three notebooks run the same steps one at a time.  Results (Settings.results_dir):
    ddsindy_results.xlsx   ladder, selection, final fit, validation, nested CV, checks,
                           tick parameters, biological kernel
    dlnm_results.xlsx      the DLNM (CV, validation, lag response) and the comparators
    comparison.xlsx        every forecast against DD-SINDy on the same months
    forecasts_*.csv        every forecast in one long table
    equation.txt, summary.txt, settings.json
    figure_data/*.csv      the numbers behind every figure (also read by the MATLAB scripts in matlab/)
    figures/<group>/       every figure (ddsindy, dlnm, comparison, ticks) as PNG, PDF, SVG and data workbook
"""
import argparse
import ast
import time
from pathlib import Path

from simple_lyme import Settings, figure_data, figures, load_data
from simple_lyme import pipeline as P
from simple_lyme.settings import PROJECT_DIR


def _setting(text):
    """'name=value' -> (name, value); the value is read as a Python literal (0, False, (1, 2)) or
    else kept as text.  A relative results_dir is placed in the project folder."""
    name, _, value = text.partition("=")
    name = name.strip()
    if name not in Settings.__dataclass_fields__:
        raise argparse.ArgumentTypeError(f"no setting called {name!r} (see simple_lyme/settings.py)")
    try:
        value = ast.literal_eval(value.strip())
    except (ValueError, SyntaxError):
        value = value.strip()
    if name == "results_dir" and not Path(str(value)).is_absolute():
        value = str(PROJECT_DIR/str(value))
    return name, value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--no-nested", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    changes = dict(n_jobs=a.jobs, run_nested=not a.no_nested, run_figures=not a.no_figures)
    changes.update(dict(a.set))
    S = Settings.quick_test(**changes) if a.quick else Settings(**changes)
    out = Path(S.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    P.save_settings(S)
    t0 = time.time()
    data = load_data(S)
    print(data.describe(), flush=True)

    # ---- notebook 01: DD-SINDy ----
    ladder, selected, gate = P.ddsindy_ladder(data)
    final = P.ddsindy_final(data, selected)
    print(final["equation"], flush=True)
    nested_res = P.ddsindy_nested(data) if S.run_nested else None
    chk = P.ddsindy_checks(data, ladder, selected)
    ticks = P.ddsindy_ticks(data, ladder, selected)
    bio_res = P.ddsindy_bio(data)
    P.save_ddsindy(S, ladder, gate, final, nested_res, chk, ticks, bio_res)
    P.save_forecasts(S, P.ddsindy_forecasts(final, nested_res[0] if nested_res else None, bio_res), "ddsindy")

    # ---- notebook 02: DLNM and the comparators ----
    dl = P.dlnm_all(data)
    comp = P.comparators(data)
    P.save_dlnm(S, dl, comp)
    P.save_forecasts(S, P.dlnm_forecasts(dl, comp), "dlnm")

    # ---- notebook 03: the comparison ----
    tables = P.comparison(S, P.load_forecasts(S))
    P.save_tables(out/"comparison.xlsx", tables)

    # ---- notebook 04: the extra checks behind the figures, the figure data and every figure ----
    if S.run_figures:
        print("figure data (with the extra checks of extras.py):", flush=True)
        figure_data.make(S, data)
        figures.make_all(S)

    text = P.summary_text(data, final, nested_res, chk, ticks, bio_res, dl, tables)
    text = f"Run finished in {(time.time() - t0)/60:.1f} min" + (" (QUICK TEST: the numbers mean nothing)"
                                                                 if a.quick else "") + "\n\n" + text
    (out/"summary.txt").write_text(text)
    print(text)
    print(f"\nresults written to {out}")


if __name__ == "__main__":
    main()
