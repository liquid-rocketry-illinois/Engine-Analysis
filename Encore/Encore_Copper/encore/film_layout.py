"""
film_layout.py - where to put the rows of film holes, and how much film each gets.

    design_film(setup, params, n_channels, t_closure, sf_target, m_dot, ofratio, ...)
                            rows of holes (positions, flows) and the injector film for a worst case SF
                            above sf_target everywhere, with as little fuel as the search finds
    optimize_row_positions(setup, rows, params, n_channels, t_closure, ...)
                            moves the given rows (flows fixed) to maximize the worst case minimum SF
    layout_score(setup, rows, params, n_channels, t_closure, ...)
    save_film_design(path, ...) / load_film_design(path)
                            the film design main.py runs with (film_design.json), so the search only
                            runs when asked

WHAT IS MAXIMIZED
The safety factor SF = (yield strength) / (von Mises stress) of stress.py, on the hot wall AND the cold
wall, in the WORST case (Bartz x1.3, Nu x0.9), at every station. The layout with the highest MINIMUM SF
over the whole engine wins (maximin: "the SF is as high as it can be everywhere"). Ties - e.g. when the
lowest SF sits somewhere the hole rows cannot reach - go to the layout with the higher mean of the
lowest 5 % of stations.

Only the axial positions of the rows of wall holes move. The flows (fuel percentages, row split), the
hole counts and the injector film are held fixed. Every evaluation is a full film + regen solve of the
worst case (axially insulated) with the worst channel's coolant drops for that layout, then the stress.

SEARCH
Coordinate descent on a grid: one row at a time is moved to its best grid position while the others are
held, until no row moves; first on a coarse grid over [x_min, x_max], then on a fine grid around the
result. Rows stay in order and at least min_spacing apart. It is started from several layouts (the given
one, rows spread evenly between x_min and the throat, rows bunched toward the throat) and the best end
point is kept. This finds a very good layout, not a proven global optimum.
"""

import numpy as np
from dataclasses import replace

from .engine_setup import with_coolant_drops
from .film_cooling import (make_film_rows, film_flows, rows_to_mdot_drops, solve_with_film,
                          worst_channel_candidates)
from .heat_transfer import CASES
from .stress import stress_ratios_from_result
from .thermal_network import solve_insulated


def _with_positions(rows, xs):
    """rows with the hole rows moved to xs (in the order they appear), injector rows unchanged."""
    out, k = [], 0
    for r in rows:
        if r.from_channels:
            out.append(replace(r, x=float(xs[k])))
            k += 1
        else:
            out.append(r)
    return out


def layout_score(setup, rows, params, n_channels, t_closure, case="worst", channel="worst", mdot_fuel=None):
    """Returns ((min SF, mean of the lowest 5 % SF), SF at every station) for this layout.
    channel="worst" checks every candidate hottest channel kind (worst_channel_candidates) and keeps the
    lowest SF at each station.
    setup must hold the NO-film T_aw (straight from build_setup). mdot_fuel: fuel into the channels
    [kg/s] if it differs from the one setup was built with. A layout that boils the channels dry or
    melts the wall scores -inf."""
    if mdot_fuel is not None:
        setup = replace(setup, mdot_chan_in=mdot_fuel / n_channels)
    c = CASES[case]
    drops_list = (worst_channel_candidates(rows, n_channels, setup.x[0]) if channel == "worst"
                  else [rows_to_mdot_drops(rows, n_channels, channel, setup.x[0])])
    hot = cold = None
    try:
        for drops in drops_list:                    # every candidate hottest channel; keep the lowest SF
            s = with_coolant_drops(setup, drops)
            case_setup, _, res = solve_with_film(s, rows, solve_insulated, params,
                                                 nu_scale=c["nu_scale"], bartz_scale=c["bartz_scale"])
            h, cd = stress_ratios_from_result(case_setup, res, n_channels, t_closure)
            hot = h if hot is None else np.minimum(hot, h)
            cold = cd if cold is None else np.minimum(cold, cd)
    except ValueError:
        return (-np.inf, -np.inf), np.full(setup.N, -np.inf)
    sf = np.minimum(hot, cold)
    k = max(1, len(sf) // 20)
    return (float(sf.min()), float(np.sort(sf)[:k].mean())), sf


def _better(a, b, tol=1e-4):
    """Is score a better than score b (maximin, then the low-5 % mean)?"""
    if a[0] > b[0] + tol:
        return True
    return a[0] > b[0] - tol and a[1] > b[1] + tol


def optimize_row_positions(setup, rows, params, n_channels, t_closure, x_min=None, x_max=None,
                           coarse_step=8e-3, fine_step=1e-3, min_spacing=3e-3, case="worst",
                           channel="worst", starts=None, verbose=True):
    """Best axial positions for the rows of wall holes in `rows` (see the module docstring).

    x_min, x_max : search range [m] (default: 5 mm inside each end of the contour)
    starts       : list of starting position lists (default: given rows, even spread, throat-bunched)
    Returns (rows with the best positions, best score, SF at every station for them).
    """
    x = setup.x
    n = sum(r.from_channels for r in rows)
    if n == 0:
        raise ValueError("no rows of wall holes to place")
    x_min = x[0] + 5e-3 if x_min is None else x_min
    x_max = x[-1] - 5e-3 if x_max is None else x_max
    x_t = x[int(np.argmin(setup.A))]

    cache = {}

    def score(xs):
        key = tuple(np.round(xs, 6))
        if key not in cache:
            cache[key] = layout_score(setup, _with_positions(rows, xs), params, n_channels, t_closure,
                                      case, channel)
        return cache[key]

    def descend(xs, grid):
        xs = list(xs)
        best = score(xs)[0]
        moved = True
        while moved:
            moved = False
            for k in range(n):
                lo = xs[k - 1] + min_spacing if k > 0 else x_min
                hi = xs[k + 1] - min_spacing if k < n - 1 else x_max
                for xc in grid(k, xs[k]):
                    if lo - 1e-12 <= xc <= hi + 1e-12 and abs(xc - xs[k]) > 1e-9:
                        trial = xs[:k] + [xc] + xs[k + 1:]
                        sc = score(trial)[0]
                        if _better(sc, best):
                            xs, best, moved = trial, sc, True
        return xs, best

    coarse = np.arange(x_min, x_max + 1e-12, coarse_step)

    if starts is None:
        given = sorted(r.x for r in rows if r.from_channels)
        spread = list(np.linspace(x_min, x_t, n + 2)[1:-1])
        bunched = list(np.linspace(x_t - 0.06, x_t - 0.005, n))
        starts = [given, spread, bunched]

    best_xs, best_sc = None, None
    for s0 in starts:
        s0 = sorted(float(np.clip(v, x_min, x_max)) for v in s0)
        xs, sc = descend(s0, lambda k, xk: coarse)
        xs, sc = descend(xs, lambda k, xk: np.arange(xk - coarse_step, xk + coarse_step + 1e-12, fine_step))
        if verbose:
            print(f"  start {', '.join(f'{v*1e3:.0f}' for v in s0)} mm -> rows at "
                  f"{', '.join(f'{v*1e3:.1f}' for v in xs)} mm, min SF {sc[0]:.3f} "
                  f"(lowest 5 % mean {sc[1]:.3f}), {len(cache)} layouts solved so far")
        if best_sc is None or _better(sc, best_sc):
            best_xs, best_sc = xs, sc

    return _with_positions(rows, best_xs), best_sc, score(best_xs)[1]


# =====================================================================================================
# Designing the film: number of rows, positions and flows
# =====================================================================================================
class _FilmProblem:
    """The design search's objective, as an object so the parallel workers can pickle it.
    x = [injector %, x_1, % _1, x_2, % _2, ...]; returns total film % + penalty * (target - min SF)."""

    def __init__(self, setup, params, n_channels, t_closure, sf_target, m_dot, ofratio, ofratio_is_core,
                 holes_per_row, min_spacing, case, channel, penalty=300.0):
        self.__dict__.update(locals())
        del self.__dict__["self"]

    def decode(self, v):
        xs, ps = np.asarray(v[1::2], float), np.asarray(v[2::2], float)
        order = np.argsort(xs)
        rows = [(float(x), float(p), self.holes_per_row) for x, p in zip(xs[order], ps[order]) if p >= 0.25]
        return float(v[0]), rows

    def score(self, v):
        p_inj, hole_rows = self.decode(v)
        total = p_inj + sum(r[1] for r in hole_rows)
        m_fuel = film_flows(self.m_dot, self.ofratio, total, self.ofratio_is_core)[0]
        rows = make_film_rows(m_fuel, p_inj, hole_rows)
        sc, sf = layout_score(self.setup, rows, self.params, self.n_channels, self.t_closure, self.case,
                              self.channel, m_fuel)
        return total, sc, sf

    def __call__(self, v):
        _, hole_rows = self.decode(v)
        xs = [r[0] for r in hole_rows]
        pen = 50.0 if any(b - a < self.min_spacing for a, b in zip(xs, xs[1:])) else 0.0
        total, sc, _ = self.score(v)
        msf = sc[0] if np.isfinite(sc[0]) else 0.0
        return total + self.penalty * max(0.0, self.sf_target - msf) + pen


def design_film(setup, params, n_channels, t_closure, sf_target, m_dot, ofratio, ofratio_is_core=True,
                n_rows=5, holes_per_row=30, max_inj_pct=25.0, max_row_pct=10.0, min_spacing=3e-3,
                maxiter=35, popsize=8, workers=-1, seed=1, case="worst", channel="worst", verbose=True):
    """Rows of film holes (positions and flows) and the injector film that give a worst case SF (hot and
    cold wall) >= sf_target at every station with as little film fuel as the search finds.

    setup         : build_setup of the engine with NO film and no drops
    m_dot, ofratio, ofratio_is_core : as in main.py (the fuel flow changes with the film, film_flows)
    n_rows        : rows of wall holes to place (a row whose flow goes under 0.25 % is dropped)
    holes_per_row : holes in every row. With n_channels / holes_per_row = k, the holes are every k-th
                    channel and the rows are staggered (assign_channels), so n_rows = k rows give exactly
                    one hole per channel. Fewer holes = bigger holes, but each holed channel loses more.
    max_inj_pct, max_row_pct : upper bounds of the injector film / each row, % of the fuel
    workers       : parallel processes (-1 = all cores)
    Returns dict(pct_injector, hole_rows [(x, pct, n_holes)], min_sf, sf, feasible, total_pct).

    SEARCH: differential evolution (scipy) over [injector %, x_1, %_1, ..., x_n, %_n] minimizing
        total film % + 300 * max(0, sf_target - min SF)
    (1 % of fuel is worth 0.0033 of SF shortfall, so any layout short of the target loses to one that
    reaches it unless it saves a lot of fuel). Every evaluation is the full worst case film + regen solve
    with that layout's worst channel, then the stress.

    WHY NOT PLACE ROWS ONE AT A TIME: a film row only cools downstream of itself, but the coolant it bleeds
    goes missing all the way UPSTREAM to the injector, where the barrel's margin is thin (SF 1.11-1.17
    without film). Row-by-row marches (injector -> exit, or exit -> injector) cannot see that trade: they
    stalled at the throat, or spent the holes on small nozzle rows that never fixed the exit. Searching
    all the rows and the injector film together handles it.
    """
    from scipy.optimize import differential_evolution
    prob = _FilmProblem(setup, params, n_channels, t_closure, sf_target, m_dot, ofratio, ofratio_is_core,
                        holes_per_row, min_spacing, case, channel)
    x = setup.x
    bounds = [(0.0, max_inj_pct)] + [(x[0] + 5e-3, x[-1] - 3e-3), (0.0, max_row_pct)] * n_rows

    def report(xk, convergence=None):
        if verbose:
            p_inj, hr = prob.decode(xk)
            print(f"  best so far: injector {p_inj:.2f} %, rows " +
                  ", ".join(f"{r[0]*1e3:.1f} mm {r[1]:.2f} %" for r in hr), flush=True)

    res = differential_evolution(prob, bounds, maxiter=maxiter, popsize=popsize, tol=1e-6, mutation=(0.5, 1.0),
                                 recombination=0.7, seed=seed, workers=workers, updating="deferred",
                                 polish=False, init="sobol", callback=report)
    p_inj, hole_rows = prob.decode(res.x)
    total, sc, sf = prob.score(res.x)
    return {"pct_injector": p_inj, "hole_rows": hole_rows, "min_sf": sc[0], "sf": sf,
            "feasible": bool(sc[0] >= sf_target), "total_pct": total}


# =====================================================================================================
# The saved film design (film_design.json)
# =====================================================================================================
def save_film_design(path, pct_injector, hole_rows, min_sf=None, sf_target=None, note=""):
    """Write the film design main.py loads: injector film %, and the rows [(x [m], % of fuel, holes)]."""
    import datetime
    import json
    data = {"pct_injector": round(float(pct_injector), 4),
            "hole_rows": [[round(float(x), 5), round(float(p), 4), int(n)] for x, p, n in hole_rows],
            "worst_case_min_sf": None if min_sf is None else round(float(min_sf), 4),
            "sf_target": sf_target, "note": note,
            "saved": datetime.datetime.now().isoformat(timespec="seconds"),
            "units": "x in m (contour x, throat at 0); percentages of the total fuel flow"}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"Saved the film design to {path}")


def load_film_design(path):
    """(pct_injector, hole_rows [(x, %, holes)], the whole dict) from a film_design.json."""
    import json
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return float(data["pct_injector"]), [(float(x), float(p), int(n)) for x, p, n in data["hole_rows"]], data
