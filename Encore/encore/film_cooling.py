"""
Film cooling plumbing: connects the film model (film_model.py) to the regen solvers. Nothing in here
depends on HOW the film model works, only on the contract at the top of film_model.py.

    rows_to_mdot_drops      the coolant each row bleeds out of the channels, as Engine.mdot_drops
    apply_film_cooling      swap setup.T_aw for the film cooled one (safe to call again)
    solve_with_film         apply, solve, re-apply with the solved coolant temperature at the holes
    run_film_cooling        the whole film step main.py runs: solve, print, size the holes, sweep
    size_film_holes         orifice size of every row's holes
    row_spacing_sweep       where the next (staggered) row should go for a few hole flows
    print_film_summary, print_coolant_budget

The single representative channel in the 1D solver loses the AVERAGE bleed per channel at each row
(n_holes * mdot_hole / n_channels), see rows_to_mdot_drops.
"""

import numpy as np

from .film_holes import size_holes_from_result, print_hole_table, CD_SHARP_EDGE
from .film_model import FilmRow, film_effectiveness
from .thermal_network import solve_insulated


def rows_to_mdot_drops(rows, n_channels):
    """mdot_drops for the Engine (x, kg/s per channel): the average bleed per channel at each row."""
    return [(r.x, r.mdot_row / n_channels) for r in rows]


def apply_film_cooling(setup, rows, T_inject=None, params=None):
    """Swap setup.T_aw for the film cooled T_aw. Safe to call again (always starts from the no film T_aw)."""
    if not hasattr(setup, "T_aw_nofilm"):
        setup.T_aw_nofilm = np.array(setup.T_aw, float)
    film = film_effectiveness(setup, rows, T_inject, params, T_aw0=setup.T_aw_nofilm)
    setup.T_aw = film["T_aw_film"]
    return film


def solve_with_film(setup, rows, solver, params=None, n_pass=2, **solver_kwargs):
    """Apply the film, solve, and repeat with the coolant temperature at each hole from the last solve.
    Returns (film, result) from the last pass; setup.T_aw is left film cooled."""
    film = apply_film_cooling(setup, rows, None, params)
    result = solver(setup, **solver_kwargs)
    for _ in range(n_pass - 1):
        film = apply_film_cooling(setup, rows, result["T_inf"], params)
        result = solver(setup, **solver_kwargs)
    return film, result


def size_film_holes(setup, result, rows, Cd=CD_SHARP_EDGE, back_pressure=None):
    """Orifice size for each row's holes from a solve that already has the drops (see film_holes.py)."""
    return size_holes_from_result(setup, result, [(r.x, r.mdot_hole) for r in rows],
                                  Cd=Cd, back_pressure=back_pressure)


def row_spacing_sweep(setup, x_row, mdot_holes, n_holes, eta_min=0.5, T_inject=None, params=None, verbose=True):
    """For ONE row at x_row, try several hole flows and find where its eta falls below eta_min.
    That is where the next (staggered) row should go at the latest.

    mdot_holes : iterable of per-hole flows [kg/s]
    Returns a list of dicts (mdot_hole, mdot_row, liquid_length, x_eta_min, spacing).
    """
    out = []
    for m in mdot_holes:
        film = film_effectiveness(setup, [FilmRow(x_row, m, n_holes)], T_inject, params,
                                  T_aw0=getattr(setup, "T_aw_nofilm", setup.T_aw))
        r = film["rows"][0]
        i0 = int(np.argmin(np.abs(setup.x - x_row)))
        below = np.nonzero(film["eta"][i0:] < eta_min)[0]
        x_lim = setup.x[i0 + below[0]] if below.size else np.nan
        out.append({"mdot_hole": m, "mdot_row": m * n_holes, "liquid_length": r["liquid_length"],
                    "x_eta_min": x_lim, "spacing": x_lim - setup.x[i0]})
    if verbose:
        print(f"\n--- Film row spacing sweep: row at x = {x_row*1e3:.1f} mm, {n_holes} holes, eta_min = {eta_min} ---")
        print(f"{'mdot/hole [g/s]':>16} {'row [g/s]':>10} {'liquid L [mm]':>14} {'next row by [mm]':>17} {'spacing [mm]':>13}")
        for o in out:
            print(f"{o['mdot_hole']*1e3:16.3f} {o['mdot_row']*1e3:10.2f} {o['liquid_length']*1e3:14.1f} "
                  f"{o['x_eta_min']*1e3:17.1f} {o['spacing']*1e3:13.1f}")
    return out


def run_film_cooling(setup, rows, params=None, sweep_mdot_holes=(), sweep_eta_min=0.5):
    """The film step of the pipeline. Leaves setup.T_aw film cooled for every solver that runs after it.

    1. solve_with_film (nominal case, axially insulated) so the coolant temperature at each hole is known
    2. print the rows, size the holes, and sweep the first row's hole flow for the row spacing
    Returns (film, nominal_result).
    """
    film, film_nominal = solve_with_film(setup, rows, solve_insulated, params=params)
    print_film_summary(film)
    print_hole_table(size_film_holes(setup, film_nominal, rows))
    if len(sweep_mdot_holes):
        row_spacing_sweep(setup, rows[0].x, sweep_mdot_holes, rows[0].n_holes, eta_min=sweep_eta_min)
    return film, film_nominal


def print_film_summary(film):
    print("\n--- Film cooling rows ---")
    for i, r in enumerate(film["rows"]):
        row = r["row"]
        end = "reaches exit" if r["liquid_reaches_exit"] else f"ends at {r['x_liquid_end']*1e3:.1f} mm"
        print(f"Row {i+1}: x = {r['x_row']*1e3:.1f} mm, {row.n_holes} holes x {row.mdot_hole*1e3:.3f} g/s "
              f"= {row.mdot_row*1e3:.2f} g/s, T_in = {r['T_inject']:.0f} K, liquid film "
              f"{r['liquid_length']*1e3:.1f} mm long ({end})")


def print_coolant_budget(m_dot, ofratio, rows, n_channels):
    """Coolant into the channels (all the fuel), bled out through the film holes, and what is left."""
    mdot_cool_in = m_dot / (ofratio + 1)               # all fuel goes through the channels
    mdot_bled = sum(r.mdot_row for r in rows)          # total out of every hole in every row
    mdot_cool_exit = mdot_cool_in - mdot_bled
    print(f"Total coolant at channel exit (all {n_channels} channels): {mdot_cool_exit:.4f} kg/s "
          f"(inlet {mdot_cool_in:.4f} kg/s, bled {mdot_bled:.4f} kg/s)")
