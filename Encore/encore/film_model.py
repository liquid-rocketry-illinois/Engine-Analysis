"""
film_model.py - THE film cooling model. To change the film model, change this file only.

THE CONTRACT (everything outside this file relies on exactly this, nothing more)
-------------------------------------------------------------------------------
FilmRow(x, mdot_hole, n_holes)   one row of holes; .mdot_row = mdot_hole * n_holes
FilmParams(...)                  the model's tuning knobs (free to change)

film_effectiveness(setup, rows, T_inject=None, params=None, T_aw0=None) -> dict with
    "T_aw_film"    (N,) adiabatic wall temperature WITH the film     <- the only thing the solvers use
    "T_aw_nofilm"  (N,) adiabatic wall temperature without it (T_aw0)
    "eta"          (N,) total film effectiveness, 0..1                (plot)
    "T_sat"        (N,) coolant saturation temperature at the gas pressure
    "rows"         one dict per row, in the order given, with keys
                       row, eta (N,), x_row, T_inject, x_liquid_end, liquid_length, liquid_reaches_exit
                   (print_film_summary, row_spacing_sweep and the plot read these)
    "params"       the FilmParams used

    setup    : engine_setup.EngineSetup (x, dx, r, A, Mach, p_gas, gas properties, ...)
    T_inject : coolant temperature entering each hole. None -> setup.T_inf_0; a float; or an array on
               setup.x (e.g. result["T_inf"] from a solver run), read at each row's station.
    T_aw0    : the no-film T_aw to start from (default setup.T_aw). Must not modify setup.

THE CURRENT MODEL
-----------------
Film cooling only changes what the hot gas "sees" at the wall, so it lowers the adiabatic wall
temperature the solvers already use:

    T_aw_film(x) = T_aw(x) - eta(x) * (T_aw(x) - T_film_ref(x))

eta = film effectiveness (1 = wall sees only coolant, 0 = no film). The Bartz h_g is left as it is.

Each ROW of holes is modelled in two phases:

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

ASSUMPTIONS / LIMITS
- Each row is spread uniformly round the circumference, i.e. the holes in a row are close enough that
  the jets merge. Circumferential hot streaks between holes are not captured.
- Each row's liquid film is marched on its own with the full uncooled heat load, even where it overlaps
  another row's film. This shortens the liquid lengths a little (conservative).
- T_film_ref is the coolant saturation temperature at the local gas pressure for both phases.
- Blowing does not reduce h_g (another conservative choice).
- Gas side x is the contour x, hot gas flows from x[0] (injector) toward x[-1] (exit). The coolant in the
  channels flows the other way.
- Default h_fg ~ 1.0 MJ/kg is a mass weighted 70/30 IPA/water value near 1 atm, and it falls with
  pressure. cp_l and cp_vap are rough constants.
"""

from dataclasses import dataclass

import numpy as np

from .coolant_props import T_sat_coolant
from .correlations import h_bartz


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


def _bartz_at(setup, i, T_wall):
    return h_bartz(T_wall, setup.T0, setup.gamma, setup.Mach[i], setup.D_t, setup.mu_gas, setup.cp_gas,
                   setup.Pr, setup.P0, setup.c_star, setup.Rc_throat, setup.A_t, setup.A[i])


def row_effectiveness(setup, row, T_inject, T_aw0, T_sat, params):
    """eta(x) of one row on the station grid, plus the index of the row and where its liquid film ends."""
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
    """Total eta(x), the film cooled T_aw and per-row details. Does not change setup. See the contract above."""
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
