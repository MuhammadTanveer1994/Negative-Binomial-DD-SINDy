"""The parameters of the tick model, and how the ones calibrated through DD-SINDy are chosen.

CATALOGUE lists every parameter of the tick model in ticks.py with its published value, meaning,
biological group, source and the range a calibration searches:

  "Wu et al. 2013, Table 1"     the stage-structured tick population model's own parameters: host
                                numbers, fecundity, mortality of every stage, density dependence,
                                hardening and feeding rates, host finding, female fraction, diapause
  "Wu et al. 2013 / Ogden 2004" the temperature-dependent development times D(T) = a T^b that Wu et al.
                                (2013) take from Ogden et al. (2004): pre-oviposition (D1), egg (D2),
                                larva -> nymph (D3), nymph -> adult (D4)
  "Lou & Wu 2014"               transmission of B. burgdorferi (the infection layer; not in Wu 2013)
  "placeholder"                 questing activity and mouse turnover: not given in the papers

Only the first two sources (in_wu2013 = True, 35 parameters) are candidates when the parameters are
chosen automatically (Settings.tick_select = "identifiable").

Search ranges.  Rates, coefficients and host numbers: a factor of 2 either side of the published value
(log scale).  Exponents of the development laws: +-0.3.  Host-finding exponent: +-0.15.  Female
fraction: 0.4-0.6.  Diapause day: 145-220.  The four listed parameters (Settings.tick_free) have the
ranges m7 0.0015-0.009 and D3_a 50,590-303,543.

The screen (local identifiability; Brun et al. 2001).  A small change of one parameter changes the
simulated tick drivers; pushed through the fitted kernels it changes log mu(t).  The part of that
change that the model's own terms (baseline and every kernel coefficient) cannot absorb, weighted by
the negative-binomial Fisher information, is what monthly cases can tell about the parameter:

  half_width_natural_steps  95% interval half-width, parameter alone, in natural steps (a factor of 2
                            for rates, coefficients and exponents; 10 days; 1 C)
  half_width_range          the same, as a fraction of half the search range: below 1, the cases pin
                            the parameter down to within the range it is searched in
  absorbed_share            share of the parameter's effect that the model's own terms absorb

Selection (tick_select = "identifiable").  The Wu et al. (2013) candidates are taken in order of
half_width_range; a candidate joins the set if the JOINT 95% half-widths of every chosen parameter
(from the joint Fisher information, so correlated parameters inflate each other) stay below
Settings.tick_ident_threshold, until Settings.tick_max_free parameters are chosen.  Near the
published values most parameters change mainly the level of tick numbers (removed when the drivers
are standardised) or a timing the kernels absorb, so they are not chosen.  The screen is local (at
the published values) and conditional on the model it is run through: pushed far from their
published values, parameters of fecundity and mortality change the multi-year growth of the simulated
population, which a calibration can exploit to mimic the growth of reported cases.
"""
import numpy as np
import pandas as pd

from .library import block
from .model import baseline, design, fit, in_sample
from .parallel import get_data, pmap
from .search import spec_of
from .ticks import WU_2013

WU = "Wu et al. 2013, Table 1"
WUO = "Wu et al. 2013 / Ogden 2004"
LW = "Lou & Wu 2014"
PH = "placeholder"
V15 = {"m7": (0.0015, 0.009, "log"), "D3_a": (50590.5, 303543.0, "log"), "D3_b": (-2.85, -2.25, "linear"),
       "diapause_doy": (145, 220, "integer")}


def _published(name):
    if name[:2] in ("D1", "D2", "D3", "D4") and name[2:] in ("_a", "_b"):
        return float(WU_2013[name[:2]][0 if name.endswith("_a") else 1])
    if name in ("adult_T_lo", "adult_T_hi"):
        return float(WU_2013["adult_T_range"][0 if name.endswith("lo") else 1])
    return float(WU_2013[name])


def _rows():
    """(name, group, source, meaning, perturbation for the screen)."""
    r = []
    for nm, grp, mean in [("R", "hosts", "rodent hosts (mice)"), ("D", "hosts", "deer"),
                          ("p", "reproduction", "eggs per egg-laying female"),
                          ("fec_c0", "reproduction", "density-dependent fecundity reduction, c0"),
                          ("fec_c1", "reproduction", "density-dependent fecundity reduction, c1"),
                          ("sex_fraction", "reproduction", "female fraction"),
                          ("m1", "mortality", "mortality, egg-laying females"), ("m2", "mortality", "mortality, eggs"),
                          ("m3", "mortality", "mortality, hardening larvae"), ("m4", "mortality", "mortality, questing larvae"),
                          ("m5_base", "mortality", "mortality, feeding larvae (base)"),
                          ("m6", "mortality", "mortality, engorged larvae"), ("m7", "mortality", "mortality, questing nymphs"),
                          ("m8_base", "mortality", "mortality, feeding nymphs (base)"),
                          ("m9", "mortality", "mortality, engorged nymphs"), ("m10", "mortality", "mortality, questing adults"),
                          ("m11_base", "mortality", "mortality, feeding adults (base)"),
                          ("m12", "mortality", "mortality, engorged adult females"),
                          ("dd_coef", "mortality", "density dependence of feeding mortality"),
                          ("d3", "development", "hardening rate of larvae"),
                          ("d5", "feeding and host finding", "feeding rate, larvae"),
                          ("d8", "feeding and host finding", "feeding rate, nymphs"),
                          ("d11", "feeding and host finding", "feeding rate, adults"),
                          ("hf_imm_coef", "feeding and host finding", "host finding, immatures (coefficient)"),
                          ("hf_adult_coef", "feeding and host finding", "host finding, adults (coefficient)"),
                          ("hf_exponent", "feeding and host finding", "host finding, exponent of host density")]:
        r.append((nm, grp, WU, mean, ("mul", nm, 1.10)))
    for k, mean in [("D1", "pre-oviposition time"), ("D2", "egg development time"),
                    ("D3", "larva -> nymph development time"), ("D4", "nymph -> adult development time")]:
        r.append((f"{k}_a", "development", WUO, f"{mean}, coefficient a in a T^b", ("tup", k, 0, 1.10)))
        r.append((f"{k}_b", "development", WUO, f"{mean}, exponent b in a T^b", ("tup", k, 1, 1.05)))
    r.append(("diapause_doy", "development", WU, "day of year after which fed ticks enter diapause",
              ("add", "diapause_doy", 10.0)))
    for nm, mean in [("b_M", "nymph -> mouse transmission"), ("b_L", "mouse -> larva transmission"),
                     ("b_N", "mouse -> nymph transmission")]:
        r.append((nm, "transmission", LW, mean, ("mul", nm, 1.10)))
    r.append(("mouse_turnover", "transmission", PH, "mouse turnover (placeholder)", ("mul", "mouse_turnover", 1.10)))
    r.append(("active_half_T", "questing activity", PH, "immature activity, half-activity temperature (C)",
              ("add", "active_half_T", 1.0)))
    r.append(("adult_T_lo", "questing activity", PH, "adult activity, lower temperature (C)", ("tupadd", "adult_T_range", 0, 1.0)))
    r.append(("adult_T_hi", "questing activity", PH, "adult activity, upper temperature (C)", ("tupadd", "adult_T_range", 1, 1.0)))
    return r


def _range(name, v, how):
    if name in V15:
        return V15[name]
    if name == "hf_exponent":
        return (v - 0.15, v + 0.15, "linear")
    if name == "sex_fraction":
        return (0.4, 0.6, "linear")
    if name.endswith("_b") and name[:2] in ("D1", "D2", "D3", "D4"):
        return (v - 0.3, v + 0.3, "linear")
    if name in ("b_M", "b_L", "b_N"):
        return (v/2, min(1.0, 2*v), "log")
    if how[0] in ("add", "tupadd"):
        return (v - 3.0, v + 3.0, "linear")
    return (v/2, 2*v, "log")


CATALOGUE = pd.DataFrame([dict(parameter=nm, group=grp, source=src, in_wu2013=src in (WU, WUO), meaning=mean,
                               published=_published(nm), lower=_range(nm, _published(nm), how)[0],
                               upper=_range(nm, _published(nm), how)[1], scale=_range(nm, _published(nm), how)[2],
                               perturbation=how)
                          for nm, grp, src, mean, how in _rows()]).set_index("parameter", drop=False)
WU2013_CANDIDATES = tuple(CATALOGUE.index[CATALOGUE["in_wu2013"]])
PUBLISHED = dict(zip(CATALOGUE["parameter"], CATALOGUE["published"]))


def search_box(entry):
    """(name, lower, upper, scale) of a name in the catalogue, or a full tuple given as is."""
    if isinstance(entry, (tuple, list)) and len(entry) == 4:
        return tuple(entry)
    e = CATALOGUE.loc[str(entry)]
    return (e["parameter"], float(e["lower"]), float(e["upper"]), str(e["scale"]))


# ---- the screen ---------------------------------------------------------------------------------------------------
def _perturbed(P, how, sign):
    """The perturbed parameter, the step and its unit ('log': the derivative is per unit of log|value|)."""
    kind = how[0]
    if kind == "mul":
        return {how[1]: P[how[1]]*how[2]**sign}, np.log(how[2]), "log"
    if kind == "add":
        return {how[1]: P[how[1]] + sign*how[2]}, how[2], ("days" if how[1] == "diapause_doy" else "C")
    t = list(P[how[1]])
    if kind == "tup":
        t[how[2]] = t[how[2]]*how[3]**sign
        return {how[1]: tuple(t)}, np.log(how[3]), "log"
    t[how[2]] = t[how[2]] + sign*how[3]
    return {how[1]: tuple(t)}, how[3], "C"


def _sensitivity_task(S, row, name):
    """d(library columns of the tick drivers)/d(parameter), central difference at the current values."""
    data = get_data(S)
    spec = spec_of(row)
    P = {**WU_2013, **data.tick_params}
    ticks = [d for d in S.drivers_of(spec.terms) if d in ("Nq", "Na")]
    how = CATALOGUE.loc[name, "perturbation"]
    out = {}
    for sign in (+1, -1):
        dp, step, unit = _perturbed(P, how, sign)
        dd = data.with_tick_params({**data.tick_params, **dp})
        out[sign] = {d: block(dd, d, spec.axis, spec.sigma, spec.omega, spec.t_base)["theta"] for d in ticks}
    return {d: (out[1][d] - out[-1][d])/(2*step) for d in ticks}, step, unit


def sensitivities(data, row, names=None):
    """The library sensitivities of every catalogue parameter (computed once; reused for every fold)."""
    names = list(CATALOGUE.index if names is None else names)
    res = pmap(_sensitivity_task, [(data.S, dict(row), nm) for nm in names], data.S, "tick sensitivities")
    return dict(row=dict(row), names=names, res=dict(zip(names, res)))


def _to_scale_factor(name, unit):
    """Multiply a derivative in perturbation units by this to get it per unit of the search scale."""
    e = CATALOGUE.loc[name]
    v = abs(float(e["published"]))
    if unit == "log":                                  # per log|value|
        return 1.0 if e["scale"] == "log" else 1.0/max(v, 1e-12)
    return v if e["scale"] == "log" else 1.0           # per unit of value


def _half_range(name):
    e = CATALOGUE.loc[name]
    if e["scale"] == "log":
        return 0.5*np.log(e["upper"]/e["lower"])
    return 0.5*(e["upper"] - e["lower"])


def screen(data, row, sens, rows=None, alpha=None, calibrated=()):
    """The identifiability table of every parameter in `sens`, with the model fitted to `rows`.
    Returns (table, residual matrix in search-scale units) - the matrix serves the joint screen."""
    S = data.S
    spec = spec_of(row)
    rows = data.fit_rows if rows is None else np.asarray(rows, int)
    alpha = data.alpha if alpha is None else alpha
    des = design(data, spec)
    f = fit(data, spec, rows, alpha, des=des)
    mu = in_sample(data, f, rows, des)
    w = np.sqrt(mu/(1 + alpha*mu))
    X = np.hstack([baseline(data, spec)[rows], des.theta[rows]])*w[:, None]
    R = S.n_basis
    out, cols = [], []
    for nm in sens["names"]:
        dth, step, unit = sens["res"][nm]
        s = np.zeros(len(rows))
        for d, dt in dth.items():
            j = des.drivers.index(d)
            s += dt[rows] @ f["xi"][j*R:(j + 1)*R]
        b = s*w
        r = b - X @ np.linalg.lstsq(X, b, rcond=None)[0]
        info = float(r @ r)
        se = 1/np.sqrt(info) if info > 0 else np.inf
        natural = np.log(2) if unit == "log" else (10.0 if unit == "days" else 1.0)
        c = _to_scale_factor(nm, unit)
        cols.append(r*c)
        hw_range = 1.96*se/abs(c)/_half_range(nm) if np.isfinite(se) else np.inf
        e = CATALOGUE.loc[nm]
        out.append(dict(parameter=nm, group=e["group"], source=e["source"], in_wu2013=bool(e["in_wu2013"]),
                        meaning=e["meaning"], published=e["published"], lower=e["lower"], upper=e["upper"],
                        scale=e["scale"], unit_of_step=unit, logmean_rms=float(np.sqrt(np.mean(s**2))),
                        absorbed_share=float(1 - info/(b @ b)) if b @ b > 0 else np.nan, se=se,
                        half_width_natural_steps=1.96*se/natural, identifiable_alone=bool(1.96*se/natural < 1),
                        half_width_range=hw_range, calibrated=nm in set(calibrated)))
    return pd.DataFrame(out), np.column_stack(cols) if cols else np.zeros((len(rows), 0))


def joint_half_widths(Rm, names, idx):
    """Joint 95% half-widths (fractions of half the search range) of the parameters idx."""
    M = Rm[:, idx]
    J = M.T @ M
    try:
        cov = np.linalg.inv(J)
    except np.linalg.LinAlgError:
        return np.full(len(idx), np.inf)
    d = np.diag(cov)
    if np.any(d <= 0) or not np.all(np.isfinite(d)):
        return np.full(len(idx), np.inf)
    return np.array([1.96*np.sqrt(d[k])/_half_range(names[i]) for k, i in enumerate(idx)])


def choose(table, Rm, threshold, max_free, candidates=WU2013_CANDIDATES):
    """Greedy choice of jointly identifiable parameters among `candidates` (see the module notes).
    Returns (chosen names, table with the columns joint_half_width_range and chosen)."""
    names = list(table["parameter"])
    order = [i for i in np.argsort(table["half_width_range"].to_numpy(float), kind="stable")
             if names[i] in set(candidates) and np.isfinite(table["half_width_range"].iloc[i])]
    chosen = []
    for i in order:
        if len(chosen) >= max_free or table["half_width_range"].iloc[i] >= threshold:
            break
        if np.all(joint_half_widths(Rm, names, chosen + [i]) < threshold):
            chosen.append(i)
    t = table.copy()
    t["chosen"] = False
    t["joint_half_width_range"] = np.nan
    if chosen:
        t.loc[t.index[chosen], "chosen"] = True
        t.loc[t.index[chosen], "joint_half_width_range"] = joint_half_widths(Rm, names, chosen)
    return [names[i] for i in chosen], t


def tick_free(S, table=None, Rm=None):
    """The (name, lower, upper, scale) of the parameters to calibrate under Settings.tick_select."""
    mode = S.tick_select
    if mode == "none":
        return []
    if mode == "listed":
        return [search_box(e) for e in S.tick_free]
    if mode == "identifiable":
        names, _ = choose(table, Rm, S.tick_ident_threshold, S.tick_max_free)
        return [search_box(n) for n in names]
    if mode in CATALOGUE["group"].unique():           # a whole biological group of the Wu et al. (2013) model
        return [search_box(n) for n in CATALOGUE.index[(CATALOGUE["group"] == mode) & CATALOGUE["in_wu2013"]]]
    raise ValueError(f"tick_select must be 'identifiable', 'listed', 'none' or a group "
                     f"{sorted(CATALOGUE['group'].unique())}, not {mode!r}")
