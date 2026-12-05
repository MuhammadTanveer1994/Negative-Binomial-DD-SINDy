"""Forecast the months after the last month with a count, with the model selected in a finished run.

    python run_future.py                                  # the 12 months after the last month with a count
    python run_future.py --start 2026-01 --end 2027-12    # 2026 and 2027, forecast from 1 Jan 2026 (data to Dec 2025)
    python run_future.py --end 2027-12                    # from the last month with a count to Dec 2027
    python run_future.py --start 2023-01 2024-01 2025-01 2026-01 --months 24
                                                          # two calendar years from the start of each year:
                                                          # backtests, and the forecast for 2026-27
    python run_future.py --origin 2023-08 2024-08 2025-08 # backtests from other months
    python run_future.py --weather climatology            # one smooth weather scenario instead of analog years
    python run_future.py --model "c+A+Na | calendar"      # another candidate of the run's ladder
    python run_future.py --data data/updated --out results/future_updated --end 2027-12
                                                          # with the updated records (cases to Aug 2026)

Months are written YYYY-MM (2026-01); 1-1-2026 and 31-12-2026 (day first) work too.  --start is the first
month to forecast: the forecast is made from the month before it, with the data up to that month only, so the
months reported since can be compared with it.  --end is the last month to forecast (instead of --months).

The model (mechanism groups, lag axis, settings) is the one selected in --results; its coefficients are
re-estimated on every month up to the origin.  The weather after the last known day is filled by each earlier
year of the record (analogs), the tick model is re-run on it, and the forecast feeds its own values back as
incidence memory.  See simple_lyme/future.py.

--data is the folder with the two input workbooks (default data/: the records used to choose and evaluate the
model).  The model, its settings and the dispersion settings always come from --results.

Written to <results>/future/ (or --out), for each forecast:
    forecast_<first month>_to_<last month>.xlsx   summary, monthly forecast and intervals, calendar-year totals,
                                                  the total, the forecast dispersion, every scenario's mean
                                                  path, the error by lead on earlier origins
    forecast_<first>_to_<last>_monthly.csv, .png, .pdf
and, when more than one forecast is made at once:
    backtests.csv        one row per forecast that has reported months after its origin
    calendar_years.csv   one row per forecast and calendar year
(their names add the horizon when it is not 12 months).  With --weather climatology or --model, every file
name ends with them, so that the default files are not overwritten.
"""
import argparse
import time
from pathlib import Path

import pandas as pd

from simple_lyme import Settings
from simple_lyme.data import load_data
from simple_lyme.future import future_forecast, option_suffix, plot_forecast, save_forecast

HERE = Path(__file__).resolve().parent
CASES, CLIMATE = "human_cases_lyme_Ontario.xlsx", "climate_daily_Ontario.xlsx"


def _folder(name):
    p = Path(name)
    return p if p.is_absolute() else HERE/p


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="the finished run whose selected model is used")
    ap.add_argument("--origin", nargs="+", default=None,
                    help="forecast origin(s): the last month whose data are used (default: the last month with a count)")
    ap.add_argument("--start", nargs="+", default=None,
                    help="first month(s) to forecast; the forecast is made from the month before")
    ap.add_argument("--end", default=None, help="last month to forecast (instead of --months)")
    ap.add_argument("--months", type=int, default=12, help="months to forecast (default 12)")
    ap.add_argument("--weather", default="analogs", choices=["analogs", "climatology"])
    ap.add_argument("--paths", type=int, default=400, help="simulated paths per weather scenario")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", default=None, help="a candidate of the run's ladder (default: the selected one)")
    ap.add_argument("--data", default="data",
                    help=f"folder with {CASES} and {CLIMATE} (default: data)")
    ap.add_argument("--out", default=None, help="output folder (default: <results>/future)")
    a = ap.parse_args()
    if a.origin and a.start:
        ap.error("give --origin or --start, not both")
    runs = ([dict(start=x) for x in a.start] if a.start else
            [dict(origin=x) for x in a.origin] if a.origin else [dict()])

    results, data_dir = _folder(a.results), _folder(a.data)
    S = Settings.of_run(results, cases_file=str(data_dir/CASES), climate_file=str(data_dir/CLIMATE))
    data = load_data(S)
    out_dir = _folder(a.out) if a.out else results/"future"
    done, scores, years = [], [], []
    for run in runs:
        t0 = time.time()
        res = future_forecast(S, n_months=a.months, end=a.end, weather=a.weather, n_paths=a.paths, seed=a.seed,
                              model=a.model, data=data, **run)
        path, tag = save_forecast(res, out_dir)
        plot_forecast(res, out_dir, tag)
        s, tot, cal = res["summary"], res["totals"], res["calendar"]
        for r in cal.itertuples():
            head = f"{r.year}" if r.year_complete else f"{r.forecast_months} {r.year}"
            line = f"   {head}: {r.year_total:.0f} cases (90% interval {r.q05:.0f}-{r.q95:.0f})"
            if r.cases_reported_before > 0:
                line += f", incl. {r.cases_reported_before:.0f} reported {r.reported_before}"
            if r.reported_since:
                line += (f"; reported {r.reported_since}: {r.cases_reported_since:.0f}, forecast for those months "
                         f"{r.forecast_same_months:.0f} ({r.same_months_q05:.0f}-{r.same_months_q95:.0f})")
            print(line)
        if "rmse_forecast" in s:
            print(f"   {s['backtest_months']} reported months: RMSE {s['rmse_forecast']:.1f} (seasonal naive "
                  f"{s['rmse_seasonal_naive']:.1f}); intervals covered {s['coverage_50']:.0%} (50%) and "
                  f"{s['coverage_90']:.0%} (90%)")
            scores.append(dict(origin=s["origin"], forecast_window=s["forecast_window"], months=s["backtest_months"],
                               rmse=s["rmse_forecast"], rmse_median=s["rmse_median"],
                               rmse_seasonal_naive=s["rmse_seasonal_naive"], coverage_50=s["coverage_50"],
                               coverage_90=s["coverage_90"], total_forecast=tot["forecast"], total_q05=tot["q05"],
                               total_q95=tot["q95"], total_reported=tot["observed"]))
        years.append(cal.assign(origin=s["origin"], forecast_window=s["forecast_window"]))
        done.append(res)
        print(f"   written {path} [{time.time() - t0:.0f} s]")

    if len(done) > 1:
        ns = {len(r["monthly"]) for r in done}
        last = max(r["monthly"]["Date"].iloc[-1] for r in done)
        suffix = (("" if ns == {12} else f"_{ns.pop()}months") if len(ns) == 1 else f"_to_{last:%Y-%m}") \
            + option_suffix(done[0])
        if scores:
            pd.DataFrame(scores).to_csv(out_dir/f"backtests{suffix}.csv", index=False)
            print(f"backtests: {out_dir/f'backtests{suffix}.csv'}")
        cols = ["origin", "forecast_window"]
        table = pd.concat(years, ignore_index=True)
        table[cols + [c for c in table if c not in cols]].to_csv(out_dir/f"calendar_years{suffix}.csv", index=False)
        print(f"calendar years: {out_dir/f'calendar_years{suffix}.csv'}")


if __name__ == "__main__":
    main()
