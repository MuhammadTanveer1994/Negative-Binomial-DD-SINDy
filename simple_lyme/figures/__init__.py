"""Every figure, drawn from results/figure_data/ (figure_data.make).

    from simple_lyme import figures
    figures.make_all(S)                       # every figure
    figures.make_all(S, groups=["dlnm"])      # one group: ddsindy, dlnm, comparison, ticks
    figures.make_one(S, "dd05_trajectory")    # one figure (returns the PNG path)

Each figure is written as results/figures/<group>/<name>.png, pdf/<name>.pdf, svg/<name>.svg and
data/<name>_data.xlsx (see common.save).  Nothing is refitted: every number comes from the CSV
files, so a figure can be redrawn (or restyled) in seconds.
"""
import traceback

from . import compare, ddsindy, dlnm, ticks
from .common import FigureData, save

GROUPS = {"ddsindy": ddsindy, "dlnm": dlnm, "comparison": compare, "ticks": ticks}


def _figures(groups=None):
    for g in (groups or GROUPS):
        mod = GROUPS[g]
        for fn in mod.FIGURES:
            yield g, mod, fn


def make_one(S, name, fd=None):
    fd = fd or FigureData(S)
    for g, mod, fn in _figures():
        if fn.__name__ == name:
            fig, data = fn(fd)
            return save(fig, name, g, S, data)
    raise KeyError(f"no figure called {name!r}")


def make_all(S, groups=None, verbose=True):
    """Draw every figure whose data exist; returns {name: path or error message}."""
    fd = FigureData(S)
    out = {}
    for g, mod, fn in _figures(groups):
        name = fn.__name__
        need = getattr(mod, "NEEDS", {}).get(name)
        if need and not fd.has(need):
            out[name] = f"skipped: {need}.csv missing (figure_data.make(S, extras=True) writes it)"
            continue
        try:
            fig, data = fn(fd)
            out[name] = save(fig, name, g, S, data)
        except Exception as err:                       # one failing figure must not stop the others
            out[name] = f"FAILED: {err!r}"
            if verbose:
                traceback.print_exc()
    if verbose:
        ok = sum(1 for v in out.values() if not isinstance(v, str))
        print(f"{ok} of {len(out)} figures written to {S.results_dir}/figures")
        for k, v in out.items():
            if isinstance(v, str):
                print(f"   {k}: {v}")
    return out
