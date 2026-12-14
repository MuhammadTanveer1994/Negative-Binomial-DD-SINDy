"""The figures.  Every function returns a matplotlib Figure (save it with fig.savefig)."""
import matplotlib.pyplot as plt
import pandas as pd

INK, BLUE, ORANGE, GREEN, GREY, PURPLE = "#1f1f1f", "#2a6fdb", "#d9822b", "#3a9b5c", "#9a9a9a", "#7b4b94"
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 200, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def plot_data(data):
    m = data.months
    fig, ax = plt.subplots(figsize=(10, 3.6), constrained_layout=True)
    for prov, style in (("reconstructed", dict(color=GREY, ls="--")), ("observed", dict(color=INK)),
                        ("provisional", dict(color=ORANGE, marker="o", ms=3))):
        s = m[m["provenance"] == prov]
        ax.plot(s["Date"], s["cases"], lw=1.2, label=prov, **style)
    v0 = m["Date"].iloc[data.validation_rows[0]]
    ax.axvspan(v0, m["Date"].iloc[-1] + pd.DateOffset(months=1), color=ORANGE, alpha=0.08, lw=0)
    ax.text(v0, ax.get_ylim()[1]*0.95, "  validation", color=ORANGE, va="top")
    ax.set_ylabel("cases per month")
    ax.legend(frameon=False, loc="upper left")
    return fig


def plot_ladder(ladder, n=20, selected=None):
    top = ladder.sort_values("cv_rmse").head(n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.28*len(top) + 1.2), constrained_layout=True)
    colors = [ORANGE if selected is not None and r == selected else (BLUE if "calendar" in r else GREEN)
              for r in top["model"]]
    ax.barh(top["model"], top["cv_rmse"], color=colors)
    ax.set_xlabel("CV RMSE (cases per month, 66 forecast months)")
    ax.set_title("The best candidates (blue: calendar lags, green: degree-day lags, orange: selected)",
                 fontsize=9, loc="left")
    return fig


def plot_kernels(table):
    """table: kernels() or the bands of checks.kernel_bands()."""
    drivers = list(dict.fromkeys(table["driver"]))
    fig, axes = plt.subplots(1, len(drivers), figsize=(3.4*len(drivers), 2.9), constrained_layout=True,
                             squeeze=False)
    for ax, d in zip(axes[0], drivers):
        s = table[table["driver"] == d]
        y = s["fit"] if "fit" in s else s["weight"]
        if "low95" in s:
            ax.fill_between(s["lag"], s["low95"], s["high95"], color=BLUE, alpha=0.2, lw=0, label="95% band")
        ax.plot(s["lag"], y, color=BLUE, lw=2, label="fit")
        ax.axhline(0, color=GREY, lw=0.8)
        kept = bool(s["kept"].iloc[0]) if "kept" in s else True
        ax.set_title(f"K_{d}" + ("" if kept else " (removed in the final fit)"), fontsize=10)
        ax.set_xlabel(f"lag ({s['unit'].iloc[0]})")
    axes[0][0].set_ylabel("kernel weight")
    return fig


def plot_forecasts(dates, observed, forecasts, title="", shade_from=None):
    """forecasts: {label: values}."""
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    ax.plot(dates, observed, color=INK, lw=1.8, marker="o", ms=3, label="observed")
    palette = [BLUE, ORANGE, GREEN, PURPLE, GREY, "#b03a2e"]
    for (label, v), c in zip(forecasts.items(), palette):
        ax.plot(dates, v, lw=1.4, color=c, label=label, ls="--" if "naive" in label.lower() else "-")
    if shade_from is not None:
        ax.axvspan(shade_from, pd.Timestamp(dates.max()) + pd.DateOffset(months=1), color=GREY, alpha=0.1, lw=0)
    ax.set_ylabel("cases per month")
    ax.set_title(title, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=3)
    return fig


def plot_rmse_bars(table, value="rmse", title=""):
    t = table.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 0.34*len(t) + 1.2), constrained_layout=True)
    colors = [BLUE if str(f).startswith("DD-SINDy") else GREY for f in t["forecast"]]
    ax.barh(t["forecast"], t[value], color=colors)
    for y, v in enumerate(t[value]):
        ax.text(v, y, f" {v:.1f}", va="center", fontsize=8)
    ax.set_xlabel("RMSE (cases per month)")
    ax.set_title(title, fontsize=10, loc="left")
    return fig


def plot_lag_response(lr):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3), constrained_layout=True)
    for ax, (c, lo, hi, ttl) in zip(axes, (("w", "low95", "high95", "lag response w(l)"),
                                           ("cumulative", "cum_low95", "cum_high95", "cumulative effect"))):
        ax.fill_between(lr["lag"], lr[lo], lr[hi], color=BLUE, alpha=0.2, lw=0)
        ax.plot(lr["lag"], lr[c], color=BLUE, lw=2)
        ax.axhline(0, color=GREY, lw=0.8)
        ax.set_title(ttl, fontsize=10)
        ax.set_xlabel("lag (months)")
    axes[0].set_ylabel("log rate ratio per degree")
    return fig


def plot_null(null_result):
    fig, ax = plt.subplots(figsize=(5, 3), constrained_layout=True)
    ax.hist(null_result["null"], bins=25, color=GREY)
    ax.axvline(null_result["observed_cv_rmse"], color=ORANGE, lw=2, label="real weather")
    ax.set_xlabel("CV RMSE with year-shuffled weather and ticks")
    ax.set_title(f"one-sided p = {null_result['p_value']:.3f}", fontsize=10, loc="left")
    ax.legend(frameon=False)
    return fig
