"""
film_model.py - THE film cooling model: NASA SP-8124 "Liquid Rocket Engine Nozzles... Film Cooling"
(Rousar / Ewen, 1977), Appendix B (liquid film) and Appendix A (gas film / adiabatic wall). To change
the film model, change this file only.

THE CONTRACT (everything outside this file relies on exactly this, nothing more)
-------------------------------------------------------------------------------
FilmRow(x, mdot_hole, n_holes, from_channels=True, name="")
                                 one ring of film injection; .mdot_row = mdot_hole * n_holes.
                                 from_channels=True : holes through the hot wall, bled out of the regen
                                                      channels (the channels lose this coolant)
                                 from_channels=False: injector film, fed from the injector manifold
                                                      after the regen (the channels keep it). x=None
                                                      puts it at the injector face (setup.x[0]).
FilmParams(...)                  the model's tuning constants (free to change)

film_effectiveness(setup, rows, T_inject=None, params=None, T_aw0=None, bartz_scale=1.0) -> dict with
    "T_aw_film"    (N,) adiabatic wall temperature WITH the film     <- the only thing the solvers use
    "T_aw_nofilm"  (N,) adiabatic wall temperature without it (T_aw0)
    "eta"          (N,) total film effectiveness, 0..1 (1 where any liquid film is on the wall)
    "T_sat"        (N,) coolant saturation temperature at the local gas pressure
    "rows"         one dict per row, in the order given, with keys
                       row, eta (N,), x_row, T_inject, T_if, x_liquid_end, liquid_length,
                       liquid_reaches_exit, beyond_chart
    "params"       the FilmParams used

    setup       : engine_setup.EngineSetup (x, dx, r, A, Mach, p_gas, gas properties, ...)
    T_inject    : coolant temperature entering each row. None -> setup.T_inf_0; a float; or an array on
                  setup.x (e.g. result["T_inf"] from a solver run), read at each row's station. The
                  injector film reads it at x[0], i.e. the coolant leaving the channels.
    T_aw0       : the no-film T_aw to start from (default setup.T_aw). Must not modify setup.
    bartz_scale : the hot-gas h multiplier of the case being solved (worst case 1.3): it sets how fast
                  the liquid film boils off, so the film is different in every case.

THE MODEL (SP-8124 pp. 87-99; equations in SI here, the chart lookups keep the paper's units)
--------------------------------------------------------------------------------------------
Each row is computed on its own, then the rows are combined.

1. LIQUID FILM (App. B eq. 1, marched as an ODE so the local gas state is used at every station)
       dW/dx = -V - A W          W = liquid left on the wall [kg/s], from W_c at the row to 0
   V = 2 pi r * a * (h_g/cp_e) * B       vaporization [kg/s per m of length]
   B = (H_o,e - H_e(T_if)) / (H_c,sv - H_c) = cp_e (T0 - T_if) / (cp_l (T_if - T_inject) + h_fg(T_if))
   A = A(X_e)   liquid stripped off the surface into the core      (Fig. B-1, 1/in)
   a = a(X_e, X_r) heat transfer augmentation by the rough liquid  (Fig. B-1)
   X_e = delta (rho_e/g)^0.5 u_e (T_e/T_if)^0.25 / sigma           (lbm/ft^3, ft/s, lbf/ft)
   X_r = sigma X_e
   The liquid surface is at T_if = T_sat at the vapor partial pressure
       p_v = p / (1 + MW_c / (B MW_e))                              (iterated with B)
   While the liquid is there the wall sees the liquid: T_aw_film = T_if, eta = 1.
   h_g is Bartz at a wall temperature of T_if, times bartz_scale.

2. DOWNSTREAM OF THE LIQUID (App. B eqs. 2-4: mixing layer entrainment, psi_m = 1, 1D mass velocity)
       eta = 1 / (theta (1 + W_E/W_c))
       W_E/W_c = (W - W_c)/W_c [2 z sqrt(1 - W_EL/(W - W_c)) - z^2] + W_EL/W_c,  z = psi_L xbar / r_i
       xbar = integral from the end of the liquid of (r_i / r) dx
       W_EL/W_c = 1/(0.6 eta_L) - 1,   eta_L = B/(1+B) at the end of the liquid
       theta = 0.6 + 0.263 (W_E - W_EL)/W_c  until W_E = W_EL + 0.6 W_c, then 0.758
   Once the whole core is entrained (W_E = W - W_c) eta stays at its fully mixed value.

3. ROWS COMBINED: Sellers superposition 1 - eta = product over rows of (1 - eta_row), and the film
   vapor temperature T_c is the eta weighted T_if of the rows.

4. ADIABATIC WALL TEMPERATURE (App. A eq. 3, non-reactive model; App. B eq. 5 with f_v = 1)
       T_aw = T0 - [eta cp_c (T0 - T_c) + cp_e (T0 - T_aw0)] / [eta cp_c + (1 - eta) cp_e]
   (cp_e (T0 - T_aw0) is the paper's recovery term (1 - Pr^1/3)(H_o,e - H_e).)

CONSTANTS AND WHY (FilmParams)
- psi_L = 0.06: SP-8124 p. 87, "rocket data analyses with psi_m = 1 indicate psi_L = 0.025 to 0.06".
  The high end mixes the film away fastest (conservative). 0.025 is the optimistic end.
- delta = 1.6: p. 87, "for orifice injection parallel to the core flow, delta of 1.0 to 1.6"; swirl
  injection can be as low as 0.4. Angled holes (25-35 deg to the wall, p. 52) are taken at the top end.
- sigma = 0.012 N/m: IPA-rich liquid surface tension near the 400-450 K film interface.

ASSUMPTIONS / LIMITS
- All of W_c forms the film (delta carries the injection losses, as in SP-8124).
- Each row is spread evenly round the circumference (holes close enough that the jets merge; SP-8124
  p. 52 keeps orifice spacing <= 0.3 in). Streaks between holes are not captured.
- Each row's liquid boils off under the full uncooled core (T0), even where another row's film is
  upstream of it. Heat into the regen wall from under the liquid (q_w) is left out: in a regen engine
  it is negative, so leaving it out boils the liquid off sooner (both conservative).
- Blowing does not reduce h_g; Bartz is used unchanged with the film T_aw (conservative).
- Fig. B-1 stops at X_e = 2e5. The throat region can be past it; there the chart is extrapolated
  linearly and the row is flagged (beyond_chart).
- The core gas is whatever setup holds. Film fuel leaves the core oxidizer richer (hotter); that is
  handled where the setup is built (main.py runs CEA at the core mixture ratio).
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .coolant_props import (T_sat_coolant_fast, h_fg_coolant, cp_ipa70, MW_COOLANT_VAPOR,
                            CP_COOLANT_VAPOR)
from .correlations import h_bartz

LBM_FT3 = 0.062428          # (kg/m^3) -> lbm/ft^3
FT = 3.28084                # m -> ft
LBF_FT = 0.0685218          # (N/m) -> lbf/ft
PER_IN_TO_PER_M = 39.3701
G_C = 32.174                # lbm ft / (lbf s^2)

# SP-8124 Figure B-1, digitized. X_e; A [1/in]; a / (1 + 3 X_r^-0.8)
_FIG_B1_XE = np.array([0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20]) * 1e4
_FIG_B1_A = np.array([0, .105, .20, .29, .37, .44, .50, .56, .62, .665, .71])
_FIG_B1_ARED = np.array([1.0, 1.6, 2.3, 3.0, 3.7, 4.4, 5.0, 5.6, 6.2, 6.65, 7.1])


@dataclass
class FilmRow:
    x: Optional[float]          # axial location [m] (contour x); None = injector face
    mdot_hole: float            # coolant out of ONE hole / orifice [kg/s]
    n_holes: int                # holes in this row (e.g. 50 of 150 channels)
    from_channels: bool = True  # True: bled out of the regen channels; False: injector film
    name: str = ""

    @property
    def mdot_row(self):
        return self.mdot_hole * self.n_holes


@dataclass
class FilmParams:
    psi_L: float = 0.06                 # downstream entrainment fraction (SP-8124: 0.025-0.06)
    delta: float = 1.6                  # liquid entrainment augmentation (SP-8124: 1.0-1.6 orifices)
    sigma: float = 0.012                # liquid surface tension at the film interface [N/m]
    cp_vapor: float = CP_COOLANT_VAPOR  # coolant vapor cp [J/kg-K]
    MW_vapor: float = MW_COOLANT_VAPOR  # coolant vapor molar mass [g/mol]


def _chart(xv, ys):
    """Fig. B-1 lookup, linear; past the chart, extrapolated with the last slope."""
    xs = _FIG_B1_XE
    if xv <= xs[-1]:
        return float(np.interp(xv, xs, ys))
    return float(ys[-1] + (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) * (xv - xs[-1]))


def _row_index(setup, row):
    return 0 if row.x is None else int(np.argmin(np.abs(setup.x - row.x)))


def _interface(setup, i, T_in, p, MW_e, params, T_if):
    """Liquid surface temperature T_if and blowing parameter B at station i (fixed point on p_v)."""
    B = 1.0
    for _ in range(30):
        dh = cp_ipa70(0.5 * (T_in + T_if)) * max(T_if - T_in, 0.0) + h_fg_coolant(T_if)
        B = setup.cp_gas * (setup.T0 - T_if) / dh
        T_new = T_sat_coolant_fast(p / (1 + params.MW_vapor / (B * MW_e)))
        if abs(T_new - T_if) < 0.02:
            return T_new, B
        T_if = 0.5 * (T_if + T_new)
    return T_if, B


def liquid_film(setup, row, i0, T_in, params, bartz_scale):
    """March the liquid film from station i0. Returns (i_end, T_if, B, beyond_chart); the liquid
    covers stations i0 .. i_end-1 (i_end = N if it reaches the exit)."""
    N, dx = setup.N, setup.dx
    MW_e = 8314.46 / setup.R
    u = setup.Mach * np.sqrt(setup.gamma * setup.R * setup.T_static)
    rho = setup.p_gas / (setup.R * setup.T_static)
    sigma_e = params.sigma * LBF_FT

    W = row.mdot_row
    T_if, B = T_sat_coolant_fast(setup.p_gas[i0]), 1.0
    beyond = False
    i = i0
    while i < N:
        T_if, B = _interface(setup, i, T_in, setup.p_gas[i], MW_e, params, T_if)
        Xe = (params.delta * (rho[i] * LBM_FT3 / G_C) ** 0.5 * (u[i] * FT)
              * (setup.T_static[i] / T_if) ** 0.25 / sigma_e)
        beyond |= Xe > _FIG_B1_XE[-1]
        Xr = max(sigma_e * Xe, 1e-9)
        A = _chart(Xe, _FIG_B1_A) * PER_IN_TO_PER_M                       # 1/m
        a = _chart(Xe, _FIG_B1_ARED) * (1 + 3 * Xr ** -0.8)
        h = bartz_scale * h_bartz(T_if, setup.T0, setup.gamma, setup.Mach[i], setup.D_t, setup.mu_gas,
                                  setup.cp_gas, setup.Pr, setup.P0, setup.c_star, setup.Rc_throat,
                                  setup.A_t, setup.A[i])
        V = 2 * np.pi * setup.r[i] * a * (h / setup.cp_gas) * B           # kg/(s m)
        W -= (V + A * W) * dx
        i += 1
        if W <= 0:
            break
    return i, T_if, B, beyond


def downstream_eta(setup, row, i0, i_end, B, params):
    """eta on stations i_end .. N-1 from the mixing layer entrainment model (App. B eqs. 2-4)."""
    Wc = row.mdot_row
    W_core = setup.mdot_total - Wc
    eta_L = B / (1 + B)
    WEL = Wc * (1 / (0.6 * eta_L) - 1)
    r_i = setup.r[i0]
    xbar = np.cumsum(r_i / setup.r[i_end:] * setup.dx)
    z = params.psi_L * xbar / r_i
    z_max = np.sqrt(max(1 - WEL / W_core, 0.0))                 # whole core entrained at z = z_max
    WE = np.where(z < z_max, W_core * (2 * z * z_max - z ** 2) + WEL, W_core)
    theta = np.where(WE < WEL + 0.6 * Wc, 0.6 + 0.263 * (WE - WEL) / Wc, 0.758)
    return np.minimum(1.0, 1 / (theta * (1 + WE / Wc)))


def film_effectiveness(setup, rows, T_inject=None, params=None, T_aw0=None, bartz_scale=1.0):
    """Total eta(x), the film cooled T_aw and per-row details. Does not change setup. See the contract above."""
    params = params or FilmParams()
    N = setup.N
    T_aw0 = np.asarray(setup.T_aw if T_aw0 is None else T_aw0, float)
    T_sat = T_sat_coolant_fast(np.asarray(setup.p_gas, float))

    one_minus = np.ones(N)
    eta_Tc = np.zeros(N)                 # sum of eta_row * T_if_row (film vapor temperature)
    eta_sum = np.zeros(N)
    T_liquid = np.full(N, np.inf)        # coldest liquid surface on the wall at each station
    rows_out = []
    for row in rows:
        i0 = _row_index(setup, row)
        if T_inject is None:
            T_in = setup.T_inf_0
        elif np.isscalar(T_inject):
            T_in = float(T_inject)
        else:
            T_in = float(np.asarray(T_inject)[i0])

        eta_r = np.zeros(N)
        if row.mdot_row > 0:
            i_end, T_if, B, beyond = liquid_film(setup, row, i0, T_in, params, bartz_scale)
            eta_r[i0:i_end] = 1.0
            T_liquid[i0:i_end] = np.minimum(T_liquid[i0:i_end], T_if)
            if i_end < N:
                eta_r[i_end:] = downstream_eta(setup, row, i0, i_end, B, params)
        else:
            i_end, T_if, beyond = i0, T_in, False
        one_minus *= 1 - eta_r
        eta_Tc += eta_r * T_if
        eta_sum += eta_r
        rows_out.append({"row": row, "eta": eta_r, "x_row": setup.x[i0], "T_inject": T_in, "T_if": T_if,
                         "x_liquid_end": setup.x[min(i_end, N - 1)],
                         "liquid_length": setup.x[min(i_end, N - 1)] - setup.x[i0],
                         "liquid_reaches_exit": i_end >= N, "beyond_chart": beyond})

    eta = 1 - one_minus
    T_c = np.where(eta_sum > 0, eta_Tc / np.maximum(eta_sum, 1e-12), setup.T0)
    cp_c, cp_e = params.cp_vapor, setup.cp_gas
    T_aw = setup.T0 - (eta * cp_c * (setup.T0 - T_c) + cp_e * (setup.T0 - T_aw0)) / (eta * cp_c + (1 - eta) * cp_e)
    T_aw = np.where(np.isfinite(T_liquid), T_liquid, T_aw)        # wetted wall: sees the liquid surface
    T_aw = np.minimum(T_aw, T_aw0)
    eta = np.where(np.isfinite(T_liquid), 1.0, eta)
    return {"eta": eta, "T_sat": T_sat, "T_aw_nofilm": T_aw0, "T_aw_film": T_aw,
            "rows": rows_out, "params": params}
