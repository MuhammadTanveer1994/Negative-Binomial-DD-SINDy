# Data

Two versions of the same two workbooks. Both cover Ontario, Canada, month by month (cases) and day by day
(weather) from 1 January 2009.

| folder | cases | weather | used for |
|---|---|---|---|
| `data/` | January 2009 - May 2026 | to 10 August 2026 | choosing the model, cross-validation, the nested comparison, the retrospective validation, the sensitivity analyses (the default of every script) |
| `data/updated/` | January 2009 - August 2026 (the counts of February - May 2026 revised upwards by 8-16%) | to 30 August 2026 (a different combination of station readings; see below) | the forecasts of 2026 and 2027 only (`run_future.py --data data/updated`) |

The months of 2026 are provisional in both versions.

## `human_cases_lyme_Ontario.xlsx`

One row per month. The code reads three columns; the others are kept for reference.

| column | meaning |
|---|---|
| `date` | first day of the month |
| `cases` | reported Lyme disease cases in Ontario. A cell that is empty or not a number (such as `—` for a month not yet reported) counts as missing; the months with a count must be consecutive |
| `population` | population of Ontario. Where it is missing, the code fills it with a log-linear trend fitted to the years that have it |
| `region`, `year`, `month`, `month_name`, `rate_per_100k`, `days_in_month` | not read by the code |

Monthly counts were available from 2016 only; the 84 months of 2009-2015 were rebuilt from annual totals. The
code keeps each annual total and splits it again with the monthly shares of 2016 (largest-remainder
allocation), so that no forecast reads information from after its origin (`data.read_cases`).

Sources: Public Health Ontario, *Reportable Disease Trends in Ontario*
(<https://www.publichealthontario.ca/en/Data-and-Analysis/Infectious-Disease/Reportable-Disease-Trends-Annually>),
and the Public Health Agency of Canada, *Surveillance of Lyme disease*
(<https://www.canada.ca/en/public-health/services/diseases/lyme-disease/surveillance-lyme-disease.html>).

## `climate_daily_Ontario.xlsx`

One row per day. The code reads four columns.

| column | meaning |
|---|---|
| `date` | the day |
| `mean_temp_c`, `min_temp_c`, `max_temp_c` | daily mean, minimum and maximum temperature (°C) |
| `year`, `month`, `day`, `day_of_year`, `total_precip_mm`, `latitude`, `longitude` | not read by the code |

The daily records of three Ontario stations of Environment and Climate Change Canada (Ottawa CDA, Kingston
and Windsor A) were combined into one series for the province. [Authors: state how they were combined:
averaged, concatenated or gap-filled.] In `data/` every value lies on a 0.05 °C grid and about half end in
0.05 °C, as averages of two readings to 0.1 °C do. The series in `data/updated/` is a different combination of
readings (values on a 0.025 °C grid): its daily means differ from those of `data/` on 95% of days, by 0.46 °C
on average, and its monthly means by up to 1.2 °C (`python compare_vintages.py`). The code fills short gaps
by linear interpolation and puts the minimum, mean and maximum in order on the few days on which they are not
(`data.read_climate`). Days after the last observed day are ignored.

Source: Environment and Climate Change Canada, historical climate data (<https://climate.weather.gc.ca/>).

## Using other data

Any workbooks with the columns above can be used: give their paths with
`python run_all.py --set cases_file=<path> --set climate_file=<path>`, or put them in a folder with the same
file names and use `python run_future.py --data <folder>`. The reconstructed years, the reference period of
the weather anomalies and the first forecast origin are settings (`reconstructed_years`, `reference_end`,
`first_origin` in `simple_lyme/settings.py`).
