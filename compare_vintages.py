"""Compare the two versions of the input data: how much the provisional counts were revised, and how the
daily weather series differs between the versions.

    python compare_vintages.py                                   # data/ against data/updated/
    python compare_vintages.py --first data --second data/updated --out results

Writes <out>/vintages.xlsx (default out: results/):
    cases          every month whose count differs, or that only the second version has
    weather_years  by year: mean and mean absolute difference of the daily mean temperature (second - first),
                   largest difference, share of days with identical values
    weather_months the monthly means of both versions and their difference
    resolution     share of the daily values that lie on a 0.1, 0.05 and 0.025 degree grid (an average of two
                   readings to 0.1 degree lies on the 0.05 grid, an average of four on the 0.025 grid), and the
                   coordinates stored with each version
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CASES, CLIMATE = "human_cases_lyme_Ontario.xlsx", "climate_daily_Ontario.xlsx"


def _folder(name):
    p = Path(name)
    return p if p.is_absolute() else HERE/p


def read(folder):
    c = pd.read_excel(folder/CASES, parse_dates=["date"])
    c["cases"] = pd.to_numeric(c["cases"], errors="coerce")
    w = pd.read_excel(folder/CLIMATE, parse_dates=["date"])
    return c.set_index("date")["cases"], w.set_index("date")


def on_grid(x, step):
    x = np.asarray(x, float)
    return float(np.mean(np.isclose(x/step - np.round(x/step), 0, atol=1e-6)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--first", default="data")
    ap.add_argument("--second", default="data/updated")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    c1, w1 = read(_folder(a.first))
    c2, w2 = read(_folder(a.second))

    t = pd.DataFrame({"first": c1, "second": c2})
    t = t[t["second"].notna() & ~(np.isclose(t["first"].fillna(-1), t["second"]))].copy()
    t["revision"] = t["second"] - t["first"]
    t["revision (%)"] = 100*t["revision"]/t["first"]
    cases = t.reset_index().rename(columns={"date": "month"})

    col = "mean_temp_c"
    j = pd.DataFrame({"first": w1[col], "second": w2[col]}).dropna()
    d = j["second"] - j["first"]
    same = pd.Series(np.isclose(d, 0), index=d.index)
    years = pd.DataFrame({"days": d.groupby(d.index.year).size(), "mean difference (C)": d.groupby(d.index.year).mean(),
                          "mean absolute difference (C)": d.abs().groupby(d.index.year).mean(),
                          "largest difference (C)": d.abs().groupby(d.index.year).max(),
                          "identical days (%)": 100*same.groupby(same.index.year).mean()})
    years.loc["all"] = [len(d), d.mean(), d.abs().mean(), d.abs().max(), 100*same.mean()]
    months = j.resample("MS").mean()
    months["difference"] = months["second"] - months["first"]
    res = []
    for name, w in (("first", w1), ("second", w2)):
        for v in ("min_temp_c", "mean_temp_c", "max_temp_c"):
            x = w[v].dropna()
            res.append({"version": name, "variable": v, "days": len(x), "last day": x.index.max().date(),
                        "on 0.1 grid (%)": 100*on_grid(x, 0.1), "on 0.05 grid (%)": 100*on_grid(x, 0.05),
                        "on 0.025 grid (%)": 100*on_grid(x, 0.025),
                        "latitude": ", ".join(f"{v:.4f}" for v in w["latitude"].dropna().unique()),
                        "longitude": ", ".join(f"{v:.4f}" for v in w["longitude"].dropna().unique())})
    out = _folder(a.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out/"vintages.xlsx"
    with pd.ExcelWriter(path) as xw:
        cases.to_excel(xw, sheet_name="cases", index=False)
        years.reset_index(names="year").to_excel(xw, sheet_name="weather_years", index=False)
        months.reset_index(names="month").to_excel(xw, sheet_name="weather_months", index=False)
        pd.DataFrame(res).to_excel(xw, sheet_name="resolution", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print("== revised or added months\n" + cases.to_string(index=False, float_format=lambda x: f"{x:.1f}"))
        print("\n== daily mean temperature, second - first\n" + years.to_string(float_format=lambda x: f"{x:.2f}"))
        print(f"\nmonthly means: difference mean {months['difference'].mean():.2f}, sd {months['difference'].std():.2f}, "
              f"largest {months['difference'].abs().max():.2f} C")
        print("\n== resolution\n" + pd.DataFrame(res).to_string(index=False, float_format=lambda x: f"{x:.1f}"))
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
