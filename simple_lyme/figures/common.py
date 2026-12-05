"""Shared pieces of the figures: the style and colours, the figure-data loader and the saver.

save() writes, for figure <name> of group <group> (ddsindy, dlnm, comparison, ticks):
    results/figures/<group>/<name>.png         200 dpi
    results/figures/<group>/pdf/<name>.pdf     text kept as text (editable in Illustrator/Inkscape)
    results/figures/<group>/svg/<name>.svg     text kept as text
    results/figures/<group>/data/<name>_data.xlsx   the numbers drawn, one sheet per panel or series
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ACC, ACC2, ACC3, ACC4, GREY = "#226E8C", "#C1662D", "#4C9F70", "#7B4B94", "#999999"
INK, SHADE_VAL, SHADE_HIST = "#111111", "#F9E9DA", "#E6E6E6"
STYLE = {"figure.dpi": 110, "savefig.dpi": 200, "axes.grid": True, "grid.alpha": 0.3,
         "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
         "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
         "legend.fontsize": 8, "svg.fonttype": "none", "pdf.fonttype": 42}
plt.rcParams.update(STYLE)


class FigureData:
    """The CSV files of results/figure_data/, read once each (Date parsed, t kept)."""

    def __init__(self, S):
        self.S = S
        self.dir = Path(S.results_dir)/"figure_data"
        if not self.dir.exists():
            raise FileNotFoundError(f"{self.dir} does not exist: run figure_data.make(S) (or run_all.py) first")
        self._cache = {}
        info = self.get("run_info").set_index("item")["value"]
        self.info = info
        self.alpha = float(info["alpha"])
        self.selected = str(info["selected_model"])
        self.selected_code = str(info["selected_code"])
        self.val_start = pd.Timestamp(info["first_validation"])
        self.train_end = pd.Timestamp(info["last_training"])
        self.first_fitted = pd.Timestamp(info["first_fitted"])
        self.last_month = pd.Timestamp(info["last_month"])
        self.cv_start, self.cv_end = pd.Timestamp(info["first_cv_month"]), pd.Timestamp(info["last_cv_month"])

    def has(self, name):
        return (self.dir/f"{name}.csv").exists()

    def get(self, name):
        if name not in self._cache:
            t = pd.read_csv(self.dir/f"{name}.csv")
            if "Date" in t:
                t["Date"] = pd.to_datetime(t["Date"])
            self._cache[name] = t
        return self._cache[name].copy()

    @property
    def observed(self):
        return self.get("observed")

    def dd(self, model=None, kind=None):
        t = self.get("ddsindy_trajectories")
        if model is not None:
            t = t[t["model"] == model]
        if kind is not None:
            t = t[t["kind"] == kind]
        return t

    def dl(self, model=None, kind=None):
        t = self.get("dlnm_trajectories")
        if model is not None:
            t = t[t["model"] == model]
        if kind is not None:
            t = t[t["kind"] == kind]
        return t


def rmse(y, mu):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    m = np.isfinite(y) & np.isfinite(mu)
    return float(np.sqrt(np.mean((y[m] - mu[m])**2))) if m.any() else np.nan


def plot_observed(ax, fd, start=None, end=None, label="observed", ms=3):
    """Observed counts: black dots and line; the rebuilt 2009-2015 months as open circles;
    provisional months as open diamonds."""
    o = fd.observed
    if start is not None:
        o = o[o["Date"] >= pd.Timestamp(start)]
    if end is not None:
        o = o[o["Date"] <= pd.Timestamp(end)]
    ax.plot(o["Date"], o["cases"], "-", color=INK, lw=1.1, zorder=3)
    obs = o[o["provenance"] == "observed"]
    ax.plot(obs["Date"], obs["cases"], "o", color=INK, ms=ms, zorder=4, label=label)
    rec = o[o["provenance"] == "reconstructed"]
    if len(rec):
        ax.plot(rec["Date"], rec["cases"], "o", mfc="white", mec=INK, ms=ms, mew=0.8, zorder=4,
                label="reconstructed (2009-2015, annual totals split by 2016's months)")
    pro = o[o["provenance"] == "provisional"]
    if len(pro):
        ax.plot(pro["Date"], pro["cases"], "D", mfc="white", mec=ACC2, ms=ms + 1, mew=0.9, zorder=4,
                label="provisional (counts may still rise)")


def shade_validation(ax, fd, label=True, color=SHADE_VAL):
    end = fd.last_month + pd.DateOffset(months=1)
    ax.axvspan(fd.val_start - pd.DateOffset(days=15), end, color=color, alpha=0.6, lw=0, zorder=0)
    ax.axvline(fd.val_start - pd.DateOffset(days=15), color=INK, ls=":", lw=1)
    if label:
        ax.text(fd.val_start, 0.97, "  validation", transform=ax.get_xaxis_transform(), color=ACC2,
                va="top", fontsize=8)


def shade_history(ax, fd, label=None):
    ax.axvspan(fd.observed["Date"].min() - pd.DateOffset(days=15), fd.first_fitted - pd.DateOffset(days=15),
               color=SHADE_HIST, alpha=0.7, lw=0, zorder=0)
    if label:
        ax.text(0.01, 0.6, label, transform=ax.transAxes, fontsize=7.5, color="#555555", va="top")


def cap_axis(ax, ymax_data, factor=1.3):
    """y-axis cut at factor x the largest observed month; returns the cap."""
    cap = factor*ymax_data
    ax.set_ylim(min(ax.get_ylim()[0], 0) if ax.get_ylim()[0] < 0 else -0.02*cap, cap)
    return cap


def _trend_labels(fig):
    """In a trend run (Settings.trend) M0 is season + trend: say so wherever a figure says 'season only', and
    note under the figure that every regression model (M0, DD-SINDy, the DLM) has the trend."""
    from matplotlib.text import Text
    for t in fig.findobj(Text):
        s = t.get_text()
        if "season only" in s:
            t.set_text(s.replace("season only (no climate)", "season + trend (no climate)")
                        .replace("season only", "season + trend"))
    fig.text(0.0, -0.005, "Trend run: M0, every DD-SINDy model and the DLM have a linear trend in time in their "
             "baseline (SARIMAX and the seasonal naive forecast are unchanged).", ha="left", va="top", fontsize=7,
             color="#555555")


def save(fig, name, group, S, data=None):
    """PNG, PDF, SVG and the data workbook of one figure."""
    base = Path(S.results_dir)/"figures"/group
    for sub in ("", "pdf", "svg", "data"):
        (base/sub).mkdir(parents=True, exist_ok=True)
    if getattr(S, "trend", False):
        _trend_labels(fig)
    fig.savefig(base/f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(base/"pdf"/f"{name}.pdf", bbox_inches="tight")
    fig.savefig(base/"svg"/f"{name}.svg", bbox_inches="tight")
    if data:
        used = set()
        with pd.ExcelWriter(base/"data"/f"{name}_data.xlsx") as xw:
            for sheet, t in data.items():
                if t is None or not len(t):
                    continue
                t = t.copy()
                for col in t.columns:
                    if pd.api.types.is_datetime64_any_dtype(t[col]):
                        t[col] = t[col].dt.strftime("%Y-%m-%d")
                sh = "".join("_" if ch in '[]:*?/\\' else ch for ch in str(sheet))[:31] or "data"
                while sh in used:
                    sh = sh[:28] + f"_{len(used)}"
                used.add(sh)
                t.to_excel(xw, sheet_name=sh, index=False)
    plt.close(fig)
    return base/f"{name}.png"


def year_ticks(ax, start=2009, end=2027, step=2):
    ax.set_xticks([pd.Timestamp(f"{y}-01-01") for y in range(start, end + 1, step)])
    ax.set_xticklabels([str(y) for y in range(start, end + 1, step)])


def pearson(y, mu, alpha):
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return (y - mu)/np.sqrt(mu + alpha*mu**2)


def acf(x, nlags=24):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)] - np.nanmean(x)
    n = len(x)
    c0 = np.sum(x*x)/n
    r = np.array([1.0] + [np.sum(x[k:]*x[:-k])/n/c0 for k in range(1, nlags + 1)])
    band = np.array([np.nan] + [1.96*np.sqrt((1 + 2*np.sum(r[1:k]**2))/n) for k in range(1, nlags + 1)])  # Bartlett
    return np.arange(nlags + 1), r, band
