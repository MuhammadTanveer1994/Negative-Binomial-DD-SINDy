"""Compare finished runs side by side: the selected model, its CV, nested and validation scores, and its
forecasts on the same months - e.g. the main analysis against a run with a shorter memory window.

    python compare_runs.py results results_memory6 results_memory6_fixed
    python compare_runs.py results results_memory6 --labels "main" "at most 6 months" --out results

Each run is read from its own ddsindy_results.xlsx, comparison.xlsx and summary.txt (run_all.py writes
them); nothing is refitted.  Writes <out>/run_comparison.csv (one column per run) and the figure
run_comparison in <out>/figures/comparison/ (PNG, PDF, SVG and the plotted numbers): (a) the nested
forecasts and (b) the one-origin validation forecasts of every run against the observed counts.
The nested and validation months are the same in every run (they do not depend on the settings), so
these scores compare like with like; the CV and the fitted months may differ between runs.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from simple_lyme import Settings
from simple_lyme.figures.common import ACC, ACC2, ACC3, ACC4, GREY, INK, plt, save

HERE = Path(__file__).resolve().parent
COLOURS = (ACC, ACC2, ACC4, ACC3, "#8C564B", "#17BECF")


def _folder(name):
    p = Path(name)
    return p if p.is_absolute() else HERE/p


def _window(row):
    unit = "mo" if "calendar" in str(row["model"]) else "yr"
    return f"{row['sigma']:g} {unit}"


def read_run(folder):
    """The numbers of one finished run (a dict) and its nested and validation forecasts."""
    dd = pd.read_excel(folder/"ddsindy_results.xlsx", sheet_name=None)
    cm = pd.read_excel(folder/"comparison.xlsx", sheet_name=None)
    sm = dd["summary"].set_index("item")["value"]
    ns = dd["nested_summary"].set_index("item")["value"]
    nm = cm["nested_months"].set_index("forecast")
    sk = [c for c in nm.columns if c.startswith("skill of")][0]
    fitted = "-"
    if (folder/"summary.txt").exists():
        lines = [x for x in (folder/"summary.txt").read_text().splitlines() if x.startswith("fitted months")]
        fitted = lines[0].split(": ", 1)[1] if lines else "-"
    reach = "-"
    w = dd.get("window_check")
    if w is not None and len(w) and w["selected"].astype(bool).any():
        s = w[w["selected"].astype(bool)].iloc[0]
        reach = f"{s['reach_months_median']:.1f} ({s['reach_months_min']:.1f}-{s['reach_months_max']:.1f})"
    ch = dd["nested_choices"]
    m0 = "M0 (season only)"
    row = {"fitted months": fitted, "NB dispersion": float(sm["alpha"]),
           "selected model": sm["model"], "settings": sm["settings"],
           "window reaches back (months, median and range)": reach, "kernels kept": sm["kept"],
           "CV RMSE": float(sm["cv_rmse"]), "CV RMSE of M0": float(sm["cv_rmse_m0"]),
           "nested RMSE": float(ns["nested_rmse"]), "nested RMSE of M0": float(ns["nested_rmse_m0"]),
           "nested skill vs M0 (%)": float(nm.loc[m0, sk]),
           "nested skill vs M0, 95% low": float(nm.loc[m0, "95% low"]),
           "nested skill vs M0, 95% high": float(nm.loc[m0, "95% high"]),
           "nested skill vs M0, DM p": float(nm.loc[m0, "DM p"]),
           "nested models chosen (9 folds)": int(ch["model"].nunique()),
           "nested windows chosen": ", ".join(_window(r) for _, r in ch.iterrows()),
           "validation one origin": float(sm["validation_rmse_one_origin"]),
           "validation rolling": float(sm["validation_rmse_rolling"]),
           "validation M0": float(sm["validation_rmse_m0"]),
           "gate peak ratio": float(sm["gate_peak_ratio"])}
    return row, dd["nested_forecasts"], dd["validation"]


def figure(runs, out):
    """(a) nested and (b) validation forecasts of every run."""
    fig, axes = plt.subplots(2, 1, figsize=(12.5, 8.6), constrained_layout=True)
    data = {}
    for ax, kind in zip(axes, ("nested", "validation")):
        first = runs[0][2] if kind == "nested" else runs[0][3]
        d0 = pd.to_datetime(first["Date"])
        ax.plot(d0, first["observed"], "o-", color=INK, ms=3.5, lw=1.0, label="observed", zorder=5)
        mcol = "m0"
        ax.plot(d0, first[mcol], "--", color=GREY, lw=1.2,
                label=f"M0 of {runs[0][0]} (RMSE {np.sqrt(np.mean((first['observed'] - first[mcol])**2)):.1f})")
        data[f"{kind} observed"] = pd.DataFrame({"Date": d0, "observed": first["observed"], "M0": first[mcol]})
        top = float(np.nanmax(first["observed"]))
        drawn = []
        for k, (label, row, nf, val) in enumerate(runs):
            t = nf if kind == "nested" else val
            col = "ddsindy" if kind == "nested" else "one_origin"
            d = pd.to_datetime(t["Date"])
            r = np.sqrt(np.mean((t["observed"] - t[col])**2))
            colour = COLOURS[k % len(COLOURS)]
            ax.plot(d, t[col], "-", color=colour, lw=2.2 if k == 0 else 1.6, label=f"{label} (RMSE {r:.1f})")
            drawn.append((d, t[col].to_numpy(float), colour))
            data[f"{kind} {label}"] = pd.DataFrame({"Date": d, "observed": t["observed"], "forecast": t[col]})
        # the y-axis stops at 1.6 x the largest observed month; forecasts beyond it are marked and labelled
        high = max(float(np.nanmax(v)) for _, v, _ in drawn)
        cap = min(1.6*top, max(1.12*top, 1.08*high))
        ax.set_ylim(-0.02*cap, cap)
        stacked = {}                                   # labels of the same month go one under the other
        for d, v, colour in drawn:
            for x_, y_ in zip(d[v > cap], v[v > cap]):
                n = stacked.get(x_, 0)
                stacked[x_] = n + 1
                ax.plot([x_], [0.97*cap], marker="^", color=colour, ms=7, clip_on=False)
                ax.annotate(f"{y_:,.0f}", (x_, 0.97*cap), xytext=(-8, -2 - 11*n), textcoords="offset points",
                            ha="right", va="top", fontsize=8, color=colour)
        if kind == "validation":
            ax.set_title("(b) validation: one forecast from the end of training, 42 months (the same months in every run)",
                         loc="left", fontsize=10)
        else:
            ax.set_title("(a) nested CV: the whole selection repeated inside each outer fold, 54 months "
                         "(the same months in every run)", loc="left", fontsize=10)
        ax.set_ylabel("monthly cases")
        ax.legend(loc="upper left", fontsize=8, ncol=2)
    fig.suptitle("Forecasts of the selected DD-SINDy model in each run", fontsize=11, fontweight="bold")
    S = Settings(results_dir=str(out))
    return save(fig, "run_comparison", "comparison", S, data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="results folders (relative to this folder)")
    ap.add_argument("--labels", nargs="+", default=None, help="one label per run (default: the folder names)")
    ap.add_argument("--out", default=None, help="folder for the table and the figure (default: the first run)")
    a = ap.parse_args()
    folders = [_folder(r) for r in a.runs]
    labels = a.labels or [f.name for f in folders]
    if len(labels) != len(folders):
        raise SystemExit("give one label per run")
    out = _folder(a.out) if a.out else folders[0]
    runs = []
    for label, f in zip(labels, folders):
        row, nf, val = read_run(f)
        runs.append((label, row, nf, val))
    table = pd.DataFrame({label: row for label, row, _, _ in runs})
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 70)
    print(table.to_string())
    table.to_csv(out/"run_comparison.csv")
    print("\nwritten:", out/"run_comparison.csv")
    print("figure:", figure(runs, out))


if __name__ == "__main__":
    main()
