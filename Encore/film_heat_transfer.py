"""
film_heat_transfer.py - fast film cooling model for the regen solver

IDEA
----
Film cooling only changes what the hot gas "sees" at the wall. So instead of a new solver, this
lowers the hot-gas adiabatic wall temperature that the existing 1D solvers already use:

    T_aw_film(x) = T_aw(x) - eta(x) * (T_aw(x) - T_film_ref(x))

eta = film effectiveness (1 = wall sees only coolant, 0 = no film). The Bartz h_g is left as it is.
Everything downstream (solve_insulated, solve_axial, transient) runs unchanged on setup.T_aw.

Each ROW of holes (e.g. 75 of 150 channels at x1, the other 75 at x2) is modelled in two phases:

1. LIQUID FILM (eta = 1, film at T_sat of the coolant at the local gas pressure)
   A fraction `entrain_eff` of the injected liquid actually stays on the wall as a film (the rest is
   torn off into the core; Stechman / Shine report roughly 0.3-0.7 for IPA/water style films). The film
   lasts until it has soaked up enough heat to warm to T_sat and fully evaporate:
       mdot_film * (cp_l*(T_sat - T_inject) + h_fg) = integral of h_g*(T_aw - T_sat) * 2*pi*r dx
   h_g is Bartz evaluated with the wall at T_sat.

2. GASEOUS FILM (vapor layer that decays as it mixes with the core gas)
   The row is treated as an equivalent 2D slot spread round the circumference. Slot correlation of
   Goldstein & Haji-Sheikh (the standard form used in Simon's rocket film-cooling work):
       eta = min(1, 1.9 Pr^(2/3) / (1 + 0.329 (cp_gas/cp_vap) xi^0.8))
       xi  = (x / (M s)) * (Re_s * mu_c/mu_gas)^-0.25
   With m' = vapor mass flow per unit circumference [kg/s/m] and G = core gas mass flux, M*s = m'/G and
   Re_s*mu_c/mu_gas = m'/mu_gas, so the slot height drops out:
       xi = (integral of G dx from the end of the liquid film) / m' * (mu_gas / m')^0.25

3. ROWS COMBINED with Sellers superposition: 1 - eta_total = product over rows of (1 - eta_row).

ASSUMPTIONS / LIMITS (it's meant to be quick, not exact)
- Each row is spread uniformly round the circumference, i.e. the holes in a row are close enough that
  the jets merge. Circumferential hot streaks between holes are not captured; that is exactly what the
  stagger is meant to fix, so space rows so row 2 starts before row 1 has decayed.
- Each row's liquid film is marched on its own with the full uncooled heat load, even where it overlaps
  another row's film. This shortens the liquid lengths a little (conservative).
- T_film_ref is the coolant saturation temperature at the local gas pressure for both phases.
- Blowing does not reduce h_g (another conservative choice).
- Gas side x is the contour x, hot gas flows from x[0] (injector) toward x[-1] (exit). The coolant in the
  channels flows the other way.
- The single representative channel in the 1D solver loses the AVERAGE bleed per channel at each row
  (n_holes*mdot_hole/n_channels). See rows_to_mdot_drops.
- Default h_fg ~ 1.0 MJ/kg is a mass weighted 70/30 IPA/water value near 1 atm, and it falls with
  pressure. cp_l and cp_vap are rough constants. Change them in FilmParams.

USAGE (see the reply in the thread for exactly where this goes)
    rows = [FilmRow(x=0.030, mdot_hole=0.4e-3, n_holes=75),
            FilmRow(x=0.060, mdot_hole=0.4e-3, n_holes=75)]
    film = apply_film_cooling(setup, rows)                       # edits setup.T_aw in place
    nom  = solve_insulated(setup)
    film = apply_film_cooling(setup, rows, T_inject=nom["T_inf"]) # 2nd pass with real coolant temps
"""

from dataclasses import dataclass, field

import numpy as np

from HeatTransferFunct import h_bartz, T_sat_coolant
from film_holes import size_holes_from_result, CD_SHARP_EDGE


@dataclass
class FilmRow:
    x: float              # axial location of the row [m] (contour x)
    mdot_hole: float      # coolant out of ONE hole [kg/s]
    n_holes: int          # holes in this row (e.g. 75 of 150 channels)

    @property
    def mdot_row(self):
        return self.mdot_hole * self.n_holes


@dataclass
class FilmParams:
    entrain_eff: float = 0.3    # fraction of injected liquid that forms a wall film (Stechman/Shine ~0.3-0.7)
    h_fg: float = 1.0e6         # coolant latent heat [J/kg]
    cp_liquid: float = 3500.0   # liquid coolant cp [J/kg K]
    cp_vapor: float = 2000.0    # coolant vapor cp [J/kg K]
    gaseous_film: bool = True   # False -> liquid film only (most conservative)


def rows_to_mdot_drops(rows, n_channels):
    """mdot_drops for the Engine (x, kg/s per channel): the average bleed per channel at each row."""
    return [(r.x, r.mdot_row / n_channels) for r in rows]


def _bartz_at(setup, i, T_wall):
    return h_bartz(T_wall, setup.T0, setup.gamma, setup.Mach[i], setup.D_t, setup.mu_gas, setup.cp_gas,
                   setup.Pr, setup.P0, setup.c_star, setup.Rc_throat, setup.A_t, setup.A[i])


def row_effectiveness(setup, row, T_inject, T_aw0, T_sat, params):
    """eta(x) of one row on the station grid, plus the index where its liquid film ends."""
    x, N, dx = setup.x, setup.N, setup.dx
    i0 = int(np.argmin(np.abs(x - row.x)))
    eta = np.zeros(N)

    # ---- liquid phase: march downstream until the film has absorbed its heat budget ----
    mdot_film = params.entrain_eff * row.mdot_row
    budget = mdot_film * (params.cp_liquid * max(T_sat[i0] - T_inject, 0.0) + params.h_fg)   # [W]
    absorbed, i_end = 0.0, N
    for i in range(i0, N):
        eta[i] = 1.0
        q = _bartz_at(setup, i, T_sat[i]) * max(T_aw0[i] - T_sat[i], 0.0) * 2 * np.pi * setup.r[i] * dx
        absorbed += q
        if absorbed >= budget:
            i_end = i + 1
            break

    # ---- gaseous phase: slot film decay of the evaporated film ----
    if params.gaseous_film and i_end < N:
        G = setup.mdot_total / setup.A                  # core gas mass flux [kg/m^2 s]
        S = np.cumsum(G[i_end:] * dx)                   # integral of G dx from the end of the liquid
        m_prime = mdot_film / (2 * np.pi * setup.r[i_end:])
        xi = S / m_prime * (setup.mu_gas / m_prime) ** 0.25
        eta[i_end:] = np.minimum(1.0, 1.9 * setup.Pr ** (2 / 3)
                                 / (1 + 0.329 * (setup.cp_gas / params.cp_vapor) * xi ** 0.8))
    return eta, i0, i_end


def film_effectiveness(setup, rows, T_inject=None, params=None, T_aw0=None):
    """Total eta(x), the film reference temperature and per-row details. Does not change setup.

    T_inject : coolant temperature entering each hole. None -> setup.T_inf_0; a float; or an array on
               setup.x (e.g. result["T_inf"] from a solver run), read at each row's station.
    """
    params = params or FilmParams()
    T_aw0 = np.asarray(setup.T_aw if T_aw0 is None else T_aw0, float)
    T_sat = np.array([T_sat_coolant(p) for p in setup.p_gas])

    one_minus = np.ones(setup.N)
    rows_out = []
    for row in rows:
        i_row = int(np.argmin(np.abs(setup.x - row.x)))
        if T_inject is None:
            Tin = setup.T_inf_0
        elif np.isscalar(T_inject):
            Tin = float(T_inject)
        else:
            Tin = float(np.asarray(T_inject)[i_row])
        eta_r, i0, i_end = row_effectiveness(setup, row, Tin, T_aw0, T_sat, params)
        one_minus *= 1 - eta_r
        rows_out.append({"row": row, "eta": eta_r, "x_row": setup.x[i0], "T_inject": Tin,
                         "x_liquid_end": setup.x[min(i_end, setup.N - 1)],
                         "liquid_length": setup.x[min(i_end, setup.N - 1)] - setup.x[i0],
                         "liquid_reaches_exit": i_end >= setup.N})
    eta = 1 - one_minus
    return {"eta": eta, "T_sat": T_sat, "T_aw_nofilm": T_aw0,
            "T_aw_film": T_aw0 - eta * (T_aw0 - T_sat), "rows": rows_out, "params": params}


def apply_film_cooling(setup, rows, T_inject=None, params=None):
    """Swap setup.T_aw for the film cooled T_aw. Safe to call again (always starts from the no film T_aw)."""
    if not hasattr(setup, "T_aw_nofilm"):
        setup.T_aw_nofilm = np.array(setup.T_aw, float)
    film = film_effectiveness(setup, rows, T_inject, params, T_aw0=setup.T_aw_nofilm)
    setup.T_aw = film["T_aw_film"]
    return film


def solve_with_film(setup, rows, solver, params=None, n_pass=2, **solver_kwargs):
    """Apply the film, solve, and repeat with the coolant temperature at each hole from the last solve."""
    film = apply_film_cooling(setup, rows, None, params)
    result = solver(setup, **solver_kwargs)
    for _ in range(n_pass - 1):
        film = apply_film_cooling(setup, rows, result["T_inf"], params)
        result = solver(setup, **solver_kwargs)
    return film, result


def size_film_holes(setup, result, rows, Cd=CD_SHARP_EDGE, back_pressure=None):
    """Orifice size for each row's holes from a solve that already has the drops (coolant_holes.py)."""
    return size_holes_from_result(setup, result, [(r.x, r.mdot_hole) for r in rows],
                                  Cd=Cd, back_pressure=back_pressure)


def row_spacing_sweep(setup, x_row, mdot_holes, n_holes, eta_min=0.5, T_inject=None, params=None, verbose=True):
    """For ONE row at x_row, try several hole flows and find where its eta falls below eta_min.
    That is where the next (staggered) row should go at the latest.

    mdot_holes : iterable of per-hole flows [kg/s]
    Returns a list of dicts (mdot_hole, liquid_length, x_eta_min, spacing).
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


def print_film_summary(film):
    print("\n--- Film cooling rows ---")
    for i, r in enumerate(film["rows"]):
        row = r["row"]
        end = "reaches exit" if r["liquid_reaches_exit"] else f"ends at {r['x_liquid_end']*1e3:.1f} mm"
        print(f"Row {i+1}: x = {r['x_row']*1e3:.1f} mm, {row.n_holes} holes x {row.mdot_hole*1e3:.3f} g/s "
              f"= {row.mdot_row*1e3:.2f} g/s, T_in = {r['T_inject']:.0f} K, liquid film "
              f"{r['liquid_length']*1e3:.1f} mm long ({end})")


def plot_film(setup, film):
    import matplotlib.pyplot as plt
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(9, 6))
    x = setup.x * 1e3
    for i, r in enumerate(film["rows"]):
        a1.plot(x, r["eta"], "--", lw=1, label=f"row {i+1}")
    a1.plot(x, film["eta"], "k", lw=2, label="total (Sellers)")
    a1.set_ylabel("film effectiveness eta"); a1.set_ylim(0, 1.05); a1.legend()
    a2.plot(x, film["T_aw_nofilm"], color="gray", label="T_aw, no film")
    a2.plot(x, film["T_aw_film"], color="#1f4e79", label="T_aw with film")
    a2.set_xlabel("x [mm]"); a2.set_ylabel("T [K]"); a2.legend()
    fig.tight_layout()
    return fig
