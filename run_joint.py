"""Tick-model parameters estimated JOINTLY with the choice of the model, on a finished run (joint.py).

    python run_joint.py                              # six parameters: everything (development, nested, landscape)
    python run_joint.py --free four                  # the four timing parameters (m7, D3_a, D3_b, diapause_doy)
    python run_joint.py --free six                   # these four and the nymph -> adult law (D4_a, D4_b)
    python run_joint.py --free screen                # the parameters the identifiability screen chooses, per candidate
    python run_joint.py --free m7,D4_a,D4_b          # any parameters of tick_parameters.CATALOGUE
    python run_joint.py --part development           # only the choice on the development months
    python run_joint.py --part nested --folds 3,4,5  # some outer folds of the nested comparison
    python run_joint.py --part landscape             # what the swarm minimises (CV over two parameters, steps)
    python run_joint.py --jobs 8 --results results

The main analysis chooses the model with the published tick parameters and calibrates them afterwards
("select, then calibrate"; tick_calibration.py).  Here the tick parameters are estimated inside the outer
loop for every candidate that reads a tick driver, and the model, its settings and the tick parameters are
chosen together.  The development months compare three approaches: the sequential choice with the published
ticks, the same model calibrated afterwards, and the joint choice.  The nested comparison repeats all three
inside every outer fold, from that fold's training months and inner folds only.

It reads the ladder and the selected model of <results>/ddsindy_results.xlsx (run_all.py first) with the
settings of that run (its settings.json; --set changes them).  Every part is saved when it finishes
(<results>/joint_ticks_parts/), so an interrupted run continues where it stopped (--fresh starts again);
the inner ladders of the nested folds and the landscape are shared by every --free.  When every part exists
it writes <results>/joint_ticks_<free>.xlsx and .txt, figure_data/ticks_joint_<free>_*.csv (and
ticks_joint_landscape.csv, ticks_joint_steps.csv) and the figure figures/ticks/tick_joint_selection_<free>.
Nothing else in the results changes.

Time: about half a CPU-minute per candidate that reads a tick driver (48) for the development months, and
about 20 CPU-minutes per outer fold (9) for the nested comparison; divide by the number of workers.
"""
import argparse
import pickle
import time
from pathlib import Path

import pandas as pd

from run_all import _setting
from simple_lyme import Settings, joint, load_data
from simple_lyme.figures.common import FigureData, save
from simple_lyme.pipeline import save_tables
from simple_lyme.tick_calibration import model_for_calibration

PARTS = ("development", "nested", "landscape")
FOUR = ("m7", "D3_a", "D3_b", "diapause_doy")
SIX = FOUR + ("D4_a", "D4_b")
STEP_PARAMETERS = SIX                                     # the step responses: every parameter of the six


def free_settings(free):
    """--free -> (label, changes of the settings)."""
    if free == "screen":
        return "screen", dict(tick_select="identifiable")
    if free in ("four", "six"):
        return free, dict(tick_select="listed", tick_free=FOUR if free == "four" else SIX)
    names = tuple(n.strip() for n in free.split(",") if n.strip())
    return "custom", dict(tick_select="listed", tick_free=names)


def _key(S, shared=False):
    """The settings a part depends on; the inner ladders and the landscape do not depend on how the tick
    parameters are estimated."""
    d = S.as_dict()
    d.pop("n_jobs", None)
    if shared:
        d = {k: v for k, v in d.items() if not k.startswith(("tick_", "joint_"))}
    return repr(sorted(d.items()))


def _load(path, key):
    if not path.exists():
        return None
    with open(path, "rb") as fh:
        part = pickle.load(fh)
    if part.get("settings") != key:
        print(f"{path.name}: made with other settings - recomputed")
        return None
    return part


def _save(path, key, **content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh:
        pickle.dump(dict(settings=key, **content), fh)


def _csv(t, path):
    t = t.copy()
    if "Date" in t:
        t["Date"] = pd.to_datetime(t["Date"]).dt.strftime("%Y-%m-%d")
    t.to_csv(path, index=False)


def _settings_text(r, suffix=""):
    sp = joint.spec_of(dict(terms=r["terms"], axis=r["axis"], sigma=r["sigma" + suffix], omega=r["omega" + suffix],
                            t_base=r["t_base" + suffix], lam=r["lam" + suffix]))
    return sp.settings_text()


def assemble(S, out, label, dev, folds, land, main_nested, n_outer, data=None):
    """The workbook, the text summary, the figure data and the figure from whatever parts exist."""
    sheets, items = {}, [("parameters estimated (--free)", label), ("tick_select", S.tick_select),
                         ("tick_free", ", ".join(S.tick_free) if S.tick_select == "listed" else "")]
    if dev is not None:
        d = dev["result"]
        sheets.update(development=d["approaches"], candidates=d["candidates"], gate=d["gate"], rounds=d["rounds"],
                      validation=d["validation"], cv_forecasts=d["cv"], kernels=d.get("kernels", pd.DataFrame()))
        for _, r in d["approaches"].iterrows():
            for c in ("model", "settings", "estimates", "cv_rmse", "validation_rmse_one_origin", "validation_rmse_rolling"):
                items.append((f"development | {r['approach']} | {c}", r[c]))
        c = d["candidates"]
        t = c[c["stage"] == "swarm and grid"]
        moved = (t.apply(_settings_text, axis=1) != t.apply(lambda r: _settings_text(r, "_published"), axis=1)) if len(t) else []
        items += [("development | candidates with a tick driver", int((c["stage"] != "no tick driver").sum())),
                  ("development | candidates whose tick parameters were estimated", len(t)),
                  ("development | parameter sets", "; ".join(sorted(set(t["parameters"])))),
                  ("development | settings moved by the grid after the swarm", int(sum(moved))),
                  ("development | largest |score at the published values - ladder score| (check)",
                   float((t["cv_rmse_start_check"] - t["cv_rmse_published"]).abs().max()) if len(t) else float("nan")),
                  ("development | best CV RMSE, published ticks", float(c["cv_rmse_published"].min())),
                  ("development | best CV RMSE, joint", float(c["cv_rmse"].min())),
                  ("development | rank of the joint choice with the published ticks",
                   int(c.loc[c["selected"], "rank_published"].iloc[0]))]
        if data is not None:                              # do the best joint candidates hold up on unseen months?
            tv = joint.validation_table(data, c, d["thetas"])
            sheets["top_validation"] = tv
            ref = float(d["approaches"].set_index("approach").loc["sequential (published ticks)", "validation_rmse_one_origin"])
            items += [("development | 10 best joint candidates: validation RMSE below 1.5 x the sequential choice's",
                       int((tv["validation_rmse_one_origin"] < 1.5*ref).sum())),
                      ("development | 10 best joint candidates: validation RMSE range",
                       f"{tv['validation_rmse_one_origin'].min():.1f} to {tv['validation_rmse_one_origin'].max():.1f}"),
                      ("development | 10 best joint candidates: passing the stability gate", int(tv["gate_passes"].sum()))]
    if folds:
        picks = pd.DataFrame([f["pick"] for f in folds]).sort_values("fold")
        fc = pd.concat([f["forecasts"] for f in folds], ignore_index=True).sort_values("Date")
        sheets.update(nested_folds=picks, nested_forecasts=fc,
                      nested_candidates=pd.concat([f["candidates"] for f in folds], ignore_index=True),
                      nested_gate=pd.concat([f["gate"] for f in folds], ignore_index=True))
        if len(folds) == n_outer:
            ns = joint.nested_summary(S, fc, picks)
            items += [(f"nested | {k}", v) for k, v in ns.items()]
            if main_nested is not None:
                items.append(("nested | sequential RMSE minus the main analysis's nested RMSE (check)",
                              ns["nested_rmse_sequential"] - main_nested))
        else:
            items.append(("nested | outer folds done", f"{len(folds)} of {n_outer} (summary when all are done)"))
    if land is not None:
        sheets.update(landscape=land["landscape"], step_response=land["steps"])
        L = land["landscape"]
        items += [("landscape | model", land["model"]), ("landscape | parameters", ", ".join(land["names"])),
                  ("landscape | grid points", len(L)), ("landscape | CV RMSE min", float(L["cv_rmse"].min())),
                  ("landscape | CV RMSE median", float(L["cv_rmse"].median())),
                  ("landscape | CV RMSE max", float(L["cv_rmse"].max())),
                  ("landscape | CV RMSE at the published values", float(land["steps"]["cv_rmse"].iloc[0]))]
    summary = pd.DataFrame(items, columns=["item", "value"])
    save_tables(out/f"joint_ticks_{label}.xlsx", {"summary": summary, **sheets})
    (out/f"joint_ticks_{label}.txt").write_text(summary.to_string(index=False) + "\n")
    fd = out/"figure_data"
    if not fd.exists():
        return summary
    pre = f"ticks_joint_{label}_"
    if dev is not None:
        d = dev["result"]
        _csv(d["candidates"][["model", "axis", "stage", "parameters", "cv_rmse_published", "cv_rmse", "rank_published",
                              "rank_joint", "selected", "settings", "estimates"]], fd/f"{pre}candidates.csv")
        _csv(d["approaches"], fd/f"{pre}approaches.csv")
        if "top_validation" in sheets:
            _csv(sheets["top_validation"], fd/f"{pre}top_validation.csv")
        v = d["validation"]
        long = []
        for col in v.columns[2:]:
            approach, kind = col.split(": ")
            long.append(pd.DataFrame(dict(Date=v["Date"], approach=approach, kind=kind, observed=v["observed"], mu=v[col])))
        _csv(pd.concat(long, ignore_index=True), fd/f"{pre}validation.csv")
    if folds:
        _csv(sheets["nested_folds"], fd/f"{pre}nested.csv")
        _csv(sheets["nested_forecasts"], fd/f"{pre}nested_forecasts.csv")
    if land is not None:
        _csv(land["landscape"], fd/"ticks_joint_landscape.csv")
        _csv(land["steps"], fd/"ticks_joint_steps.csv")
    if dev is not None:
        try:
            from simple_lyme.figures.ticks import tick_joint_selection
            fig, data_ = tick_joint_selection(FigureData(S), label)
            print("figure:", save(fig, f"tick_joint_selection_{label}", "ticks", S, data_))
        except Exception as err:                          # the tables matter more than the figure
            print(f"figure tick_joint_selection_{label} not drawn: {err!r}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--free", default="six", help="four, six, screen, or names separated by commas (default: six)")
    ap.add_argument("--part", choices=("all",) + PARTS, default="all")
    ap.add_argument("--folds", default="", help="outer folds of the nested comparison, e.g. 3,4,5 (default: all)")
    ap.add_argument("--fresh", action="store_true", help="recompute parts that were saved before")
    ap.add_argument("--landscape-n", type=int, default=31, help="grid points per parameter of the CV landscape")
    ap.add_argument("--jobs", type=int, default=0)
    ap.add_argument("--results", default="results", help="results folder of the run (relative to this folder)")
    ap.add_argument("--set", type=_setting, action="append", default=[], metavar="NAME=VALUE")
    a = ap.parse_args()
    out = Path(a.results) if Path(a.results).is_absolute() else Path(__file__).resolve().parent/a.results
    label, changes = free_settings(a.free)
    S = Settings.of_run(out, n_jobs=a.jobs, **{**changes, **dict(a.set)})   # the run's settings, changed
    key, shared = _key(S), _key(S, shared=True)
    parts = out/"joint_ticks_parts"
    t0 = time.time()
    data = load_data(S)
    wb = pd.read_excel(out/"ddsindy_results.xlsx", sheet_name=None)
    ladder = wb["ladder"]
    ladder["terms"] = ladder["terms"].fillna("").astype(str)
    model = wb["summary"].set_index("item")["value"]["model"]
    selected = ladder[ladder["model"] == model].iloc[0]
    ns = wb.get("nested_summary")
    main_nested = float(ns.set_index("item")["value"]["nested_rmse"]) if ns is not None else None
    sens = joint.Sensitivities(data)
    todo = PARTS if a.part == "all" else (a.part,)
    print(f"tick parameters estimated: {label} ({S.tick_select}"
          + (f": {', '.join(S.tick_free)})" if S.tick_select == "listed" else ")"), flush=True)

    def note(msg):
        print(f"[{(time.time() - t0)/60:.1f} min] {msg}", flush=True)

    dev = None if a.fresh else _load(parts/label/"development.pkl", key)
    if dev is None and "development" in todo:
        res = joint.development(data, ladder, selected, sens)
        _save(parts/label/"development.pkl", key, result=res)
        dev = _load(parts/label/"development.pkl", key)
        note("development: " + "; ".join(f"{r['approach']}: {r['model']} [{r['estimates']}] CV {r['cv_rmse']:.1f}, "
                                          f"validation {r['validation_rmse_one_origin']:.1f}"
                                          for _, r in res["approaches"].iterrows()))
    folds = []
    wanted = {int(x) for x in a.folds.split(",") if x.strip()} if a.folds else None
    outer = joint.outer_folds(data)
    for k, inner in outer:
        path = parts/label/f"fold_{k + 1:02d}.pkl"
        part = None if a.fresh else _load(path, key)
        if part is None and "nested" in todo and (wanted is None or k + 1 in wanted):
            lpath = parts/"inner_ladders"/f"fold_{k + 1:02d}.pkl"
            lad = _load(lpath, shared)
            if lad is None:
                _save(lpath, shared, ladder=joint.inner_ladder(data, k, inner))
                lad = _load(lpath, shared)
            res = joint.nested_fold(data, k, inner, sens, ladder=lad["ladder"])
            _save(path, key, **res)
            part = _load(path, key)
            p = res["pick"]
            note(f"fold {k + 1}: sequential {p['sequential_model']} ({p['rmse_sequential']:.1f}); then calibrated "
                 f"[{p['select_then_calibrate_estimates']}] ({p['rmse_select_then_calibrate']:.1f}); joint "
                 f"{p['joint_model']} [{p['joint_estimates']}] ({p['rmse_joint']:.1f})")
        if part is not None:
            folds.append(part)
    # the landscape and the step responses need a model that reads a tick driver: the selected model if it does,
    # otherwise the best ladder candidate that does (as for the tick calibration of run_all.py)
    tick_row = model_for_calibration(ladder, selected)
    land = None if a.fresh else _load(parts/"landscape.pkl", shared)
    if land is not None and land.get("model") != tick_row["model"]:
        land = None                                       # made with another model: recompute
    if land is None and "landscape" in todo:
        names = ["D4_a", "D4_b"]
        L = joint.landscape(data, tick_row, names, a.landscape_n)
        steps = pd.concat([joint.step_response(data, tick_row, n) for n in STEP_PARAMETERS], ignore_index=True)
        _save(parts/"landscape.pkl", shared, landscape=L, steps=steps, model=tick_row["model"], names=names)
        land = _load(parts/"landscape.pkl", shared)
        note(f"landscape: {len(L)} points, CV RMSE {L['cv_rmse'].min():.1f} to {L['cv_rmse'].max():.1f}")
    summary = assemble(S, out, label, dev, folds, land, main_nested, len(outer), data)
    print(summary.to_string(index=False))
    note(f"written: {out/f'joint_ticks_{label}.xlsx'}")


if __name__ == "__main__":
    main()
