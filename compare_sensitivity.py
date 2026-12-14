"""The sensitivity runs side by side: the main analysis against the same analysis with the base temperature
fixed at 4 C and with the negative-binomial dispersion held at 0.1 and at 0.01 (reproduce_paper.sh
sensitivity).  Reads the finished run folders; nothing is refitted.

    python compare_sensitivity.py
    python compare_sensitivity.py --runs results results_tb4 --labels "main" "T_b = 4" --out results/sens.xlsx

For every run: the selected model and its settings, the CV, nested and validation scores, the comparison
with the benchmarks block by block, the models chosen in the nested folds, the kernel checks, and the
validation totals of 2023-2025.  Writes one workbook (sheets summary and nested_folds); the figure of the
forecasts comes from compare_runs.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def _folder(name):
    p = Path(name)
    return p if p.is_absolute() else HERE/p


def rmse(y, f):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(f, float))**2)))


def read(folder):
    x = pd.ExcelFile(folder/"ddsindy_results.xlsx")
    c = pd.ExcelFile(folder/"comparison.xlsx")
    sm = x.parse("summary").set_index("item")["value"]
    ns = x.parse("nested_summary").set_index("item")["value"]
    ch = x.parse("nested_choices")
    pen = x.parse("selection_penalty").set_index("item")["value"]
    ks = x.parse("kernel_stability")
    nt = x.parse("null_test").set_index("item")["value"]
    ot = x.parse("observed_targets").set_index("fit")
    ax = x.parse("axis_comparison").set_index("item")["value"]
    lad = x.parse("ladder").sort_values("cv_rmse")
    nm = c.parse("nested_months").set_index("forecast")
    vo = c.parse("validation_one_origin").set_index("forecast")
    vp = c.parse("validation_no_provisional").set_index("forecast")
    cvm = c.parse("cv_months").set_index("forecast")
    # nested months block by block (DD-SINDy and M0 from the run, comparators from their CV forecasts)
    nf = x.parse("nested_forecasts", parse_dates=["Date"])
    bm = pd.read_csv(folder/"forecasts_dlnm.csv", parse_dates=["Date"])
    for k, v in {"SARIMAX": "sarimax", "DLM (fixed design)": "dlm", "seasonal naive": "snaive"}.items():
        s = bm[(bm["months"] == "cv") & (bm["forecast"] == k)].set_index("Date")["mu"]
        nf[v] = nf["Date"].map(s)
    g = nf.groupby("fold")
    blk = pd.DataFrame({k: g.apply(lambda d, k=k: rmse(d["observed"], d[k]))
                        for k in ("ddsindy", "m0", "dlm", "sarimax", "snaive")})
    row = {
        "dispersion alpha (fits)": sm["alpha"],
        "selected model": sm["model"],
        "settings": sm["settings"],
        "settings on a grid edge": sm.get("grid_edge", ""),
        "kernels kept (coefficients)": f"{sm['kept']} ({sm['coefficients_kept']} of {sm['coefficients']})",
        "CV RMSE, selected (66 months)": sm["cv_rmse"],
        "CV RMSE, M0": sm["cv_rmse_m0"],
        "2nd-5th best candidates (CV)": "; ".join(f"{m} {v:.1f}" for m, v in
                                                   zip(lad["model"].iloc[1:5], lad["cv_rmse"].iloc[1:5])),
        "incidence memory alone, calendar / degree-day (CV)": " / ".join(
            f"{lad.loc[lad['model'] == m, 'cv_rmse'].iloc[0]:.1f}" for m in ("c | calendar", "c | degree-day")),
        "nested RMSE, DD-SINDy (54 months)": ns["nested_rmse"],
        "nested RMSE, M0": ns["nested_rmse_m0"],
        "nested RMSE, DLM": nm.loc["DLM (fixed design)", "rmse"],
        "nested RMSE, SARIMAX": nm.loc["SARIMAX", "rmse"],
        "nested RMSE, seasonal naive": nm.loc["seasonal naive", "rmse"],
        "nested MAE, DD-SINDy": nm.loc["DD-SINDy nested", "mae"],
        "skill vs M0, % [95%], p": "{:+.1f} [{:+.1f}, {:+.1f}], {:.3f}".format(
            *nm.loc["M0 (season only)", ["skill of DD-SINDy nested (%)", "95% low", "95% high", "DM p"]]),
        "skill vs DLM, % [95%], p": "{:+.1f} [{:+.1f}, {:+.1f}], {:.3f}".format(
            *nm.loc["DLM (fixed design)", ["skill of DD-SINDy nested (%)", "95% low", "95% high", "DM p"]]),
        "skill vs SARIMAX, % [95%], p": "{:+.1f} [{:+.1f}, {:+.1f}], {:.3f}".format(
            *nm.loc["SARIMAX", ["skill of DD-SINDy nested (%)", "95% low", "95% high", "DM p"]]),
        "blocks better than M0 / DLM / SARIMAX / seasonal naive": " / ".join(
            f"{int((blk['ddsindy'] < blk[k]).sum())}" for k in ("m0", "dlm", "sarimax", "snaive")) + " of 9",
        "models chosen in the 9 folds": int(ch["model"].nunique()),
        "folds whose model has c / A / climate / Nq / Na / DD axis": " / ".join(str(int(n)) for n in (
            ch["model"].str.contains(r"(?:^|\+)c(?:\+| )").sum(), ch["model"].str.contains(r"\+A(?:\+| )|^A").sum(),
            ch["model"].str.contains("climate").sum(), ch["model"].str.contains("Nq").sum(),
            ch["model"].str.contains("Na").sum(), ch["model"].str.contains("degree").sum())),
        "fold dispersion alpha (min-max)": f"{ch['alpha'].min():.3f}-{ch['alpha'].max():.3f}",
        "selection cost: skill vs M0, all folds -> nested": f"{pen['flat_skill_vs_m0']:.1f} -> {pen['nested_skill_vs_m0']:.1f}",
        "nested 95% coverage": f"{ns['coverage_covered']:.0f}/{ns['coverage_months']:.0f} = {100*ns['coverage_coverage']:.1f}%",
        "validation RMSE, one origin (42)": sm["validation_rmse_one_origin"],
        "validation RMSE, without provisional (37)": vp.loc["DD-SINDy selected", "rmse"],
        "validation RMSE, rolling (42)": sm["validation_rmse_rolling"],
        "validation RMSE, M0 / DLM / SARIMAX": " / ".join(f"{vo.loc[k, 'rmse']:.1f}" for k in
                                                         ("M0 (season only)", "DLM (fixed design)", "SARIMAX")),
        "CV months: skill vs seasonal naive, p": "{:+.1f}, {:.3f}".format(
            *cvm.loc["seasonal naive", ["skill of DD-SINDy selected (%)", "DM p"]]),
        "N1 year-shuffled drivers: median CV; p": f"{nt['null_median']:.1f}; {nt['p_value']:.3f}",
        "degree-day vs calendar lags, same mechanisms (CV)": f"{ax['rmse_degree_day']:.1f} vs {ax['rmse_calendar']:.1f}",
        "kernel bands including 0 (share of lags)": ", ".join(f"{r.driver} {100*r.share_of_lags_band_includes_0:.0f}%"
                                                              for r in ks.itertuples()),
        "split-half r of the kernels": ", ".join(f"{r.driver} {r.split_half_correlation:+.2f}" for r in ks.itertuples()),
        "observed targets only: CV (54) / validation": "{:.1f} / {:.1f}".format(
            ot.loc["observed targets", "cv_rmse"], ot.loc["observed targets", "validation_rmse_one_origin"]),
    }
    fd = pd.read_csv(folder/"forecasts_ddsindy.csv", parse_dates=["Date"])
    v = fd[(fd["months"] == "validation") & (fd["forecast"] == "DD-SINDy selected")].copy()
    v["year"] = v["Date"].dt.year
    tot = v[v["year"].between(2023, 2025)].groupby("year")[["observed", "mu"]].sum()
    row["validation totals 2023 / 2024 / 2025, % off the reported"] = " / ".join(
        f"{100*(r.mu/r.observed - 1):+.0f}%" for r in tot.itertuples())
    row = {k: (round(float(x), 3 if k.startswith("dispersion") else 1) if isinstance(x, (int, float, np.floating))
               and not isinstance(x, bool) else x) for k, x in row.items()}
    folds = ch[["fold", "block", "model", "sigma", "omega", "t_base", "lam"]].copy()
    folds["rmse DD-SINDy"] = blk["ddsindy"].round(1).to_numpy()
    return row, folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["results", "results_tb4", "results_alpha0.1", "results_alpha0.01"])
    ap.add_argument("--labels", nargs="+", default=None)
    ap.add_argument("--out", default="results/sensitivity.xlsx")
    a = ap.parse_args()
    labels = a.labels or [Path(r).name for r in a.runs]
    rows, folds = {}, []
    for r, lab in zip(a.runs, labels):
        f = _folder(r)
        if not (f/"comparison.xlsx").exists():
            print("not finished:", r)
            continue
        rows[lab], fo = read(f)
        fo.insert(0, "run", lab)
        folds.append(fo)
    tab = pd.DataFrame(rows)
    _folder(a.out).parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(_folder(a.out)) as w:
        tab.to_excel(w, sheet_name="summary")
        pd.concat(folds).to_excel(w, sheet_name="nested_folds", index=False)
    with pd.option_context("display.width", 250, "display.max_colwidth", 70, "display.max_columns", 10):
        print(tab.to_string())
        print(pd.concat(folds).to_string(index=False))


if __name__ == "__main__":
    main()
