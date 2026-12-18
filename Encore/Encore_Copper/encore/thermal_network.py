"""
The physics of ONE station of the regen channel: the coolant state, the hot-gas heat transfer
coefficient, and the thermal resistance network between the hot gas and the coolant. Both the
axially insulated solve (solve_insulated, at the bottom) and the axial conduction solve use it, so
the two can never disagree about what a resistance is.

THE NETWORK AT ONE STATION (see the resistance diagram)
-------------------------------------------------------
T_aw --R1-- T2_hw --R2.25-- T_wall --R2.75-- T3_cw --(R3 fin || R4,R5 channel)-- T_inf

    R1     = R_conv1         hot gas convection into the hot wall
    R2.25  = R_bw / 2        top half of the bottom wall
    R2.75  = R_bw / 2        bottom half of the bottom wall
    R3..R5 = R_fin || R_conv2   fin and channel-floor convection into the coolant

T_wall is the mid-wall node (T2.5_bulk_wall). It is the node the axial conductances connect to
its neighbours. Collapsing the network to what that node sees gives the simplified network:

    G1 = 1 / (R_conv1 + R_bw/2)           gas side,     T_aw  -> T_wall
    G2 = 1 / (R_bw/2 + R_fin||R_conv2)    coolant side, T_wall -> T_inf

ASSUMPTIONS
-----------
Rectangular channels, per-channel quantities (one channel plus one fin)
Gas properties are constant along the engine (set once in engine_setup)
"""

from collections import namedtuple
from dataclasses import dataclass

import numpy as np

from .coolant_props import rho_ipa70, cp_ipa70, mu_ipa70, k_ipa70
from .correlations import calc_velocity, hCoolant, h_bartz, RthConv, RthBW, RthFin
from .engine_setup import assemble_result
from .materials import calculate_kc


T2_TOL = 1e-3   # K, tolerance of the per-station T2 iteration in the axially insulated solve

CoolantState = namedtuple("CoolantState", "rho cp mu u h2")
StationSolution = namedtuple("StationSolution", "T2 T3 Q_fluid u_fluid cp_fluid")


@dataclass
class WallNetwork:
    """The resistances [K/W] at one station, for one channel."""
    kc: float        # wall conductivity [W/m-K]
    R_conv1: float   # hot gas to hot wall
    R_bw: float      # whole bottom wall, hot face to coolant face
    R_fin: float
    R_conv2: float   # channel floor convection

    @property
    def R_par(self):
        """Fin in parallel with the channel floor: coolant face of the wall to the coolant."""
        return 1 / ((1 / self.R_fin) + (1 / self.R_conv2))

    @property
    def G1(self):
        """Gas side conductance [W/K]: T_aw to the mid-wall node."""
        return 1 / (self.R_conv1 + 0.5 * self.R_bw)

    @property
    def G2(self):
        """Coolant side conductance [W/K]: mid-wall node to the coolant bulk."""
        return 1 / (0.5 * self.R_bw + self.R_par)


def coolant_state(setup, i, T_inf, nu_scale=1.0):
    """Coolant properties at the bulk temperature T_inf, its velocity, and the coolant side heat
    transfer coefficient h2 (the Nusselt number is scaled by nu_scale) at station i."""
    rho = rho_ipa70(T_inf)
    cp = cp_ipa70(T_inf)
    mu = mu_ipa70(T_inf)
    k = k_ipa70(T_inf)
    u = calc_velocity(setup.mdot_chan[i], rho, setup.a[i], setup.h_c[i])
    h2 = nu_scale * hCoolant(mu, k, cp, rho, u, setup.a[i], setup.h_c[i], setup.L[i])
    return CoolantState(rho, cp, mu, u, h2)


def bartz_h(setup, i, T_hw, bartz_scale=1.0):
    """Hot-gas side Bartz coefficient at station i for a hot wall temperature T_hw (scaled by bartz_scale)."""
    return bartz_scale * h_bartz(T_hw, setup.T0, setup.gamma, setup.Mach[i], setup.D_t, setup.mu_gas,
                                 setup.cp_gas, setup.Pr, setup.P0, setup.c_star, setup.Rc_throat,
                                 setup.A_t, setup.A[i])


def wall_network(setup, i, T2, T3, h1, h2):
    """The resistances at station i. The wall conductivity is taken at the average of the two wall
    face temperatures T2 and T3."""
    kc = calculate_kc(T2, T3)   # thermal conductivity of inconel 718
    pitch_hot = 2 * np.pi * setup.r[i] / setup.n_channels
    return WallNetwork(
        kc=kc,
        R_conv1=RthConv(h1, pitch_hot, setup.dx),
        R_bw=RthBW(kc, setup.r[i], setup.t_BW[i], setup.dx, setup.n_channels),
        R_fin=RthFin(h2, kc, setup.h_c[i], setup.fin[i], setup.dx),
        R_conv2=RthConv(h2, setup.a[i], setup.dx))


def solve_station_insulated(setup, i, T_inf, nu_scale=1.0, bartz_scale=1.0, tol=T2_TOL):
    """One station with NO axial conduction: the gas-to-coolant resistance chain in series, with
    the wall temperatures iterated until T2 stops moving (the Bartz h and the wall k depend on them).

    T_inf is the coolant bulk temperature at this station. Returns a StationSolution holding the
    wall face temperatures, the heat into the coolant per channel [W], the coolant velocity and cp.
    """
    fl = coolant_state(setup, i, T_inf, nu_scale)
    T_aw = setup.T_aw[i]

    T2_prev, T2, T3 = 0.0, T_aw, T_aw
    net = None
    while abs(T2_prev - T2) > tol:
        T2_prev = T2
        h1 = bartz_h(setup, i, T2, bartz_scale)
        net = wall_network(setup, i, T2, T3, h1, fl.h2)
        Q = (T_inf - T_aw) / (net.R_conv1 + net.R_bw + net.R_par)   # negative: gas is hotter
        T2 = Q * net.R_conv1 + T_aw
        T3 = Q * net.R_bw + T2

    Q_fluid = (T3 - T_inf) / net.R_par   # heat rate into the coolant
    return StationSolution(T2, T3, Q_fluid, fl.u, fl.cp)


def solve_insulated(setup, nu_scale=1.0, bartz_scale=1.0):
    """Steady solve with NO axial conduction: every station on its own, the coolant marched from the
    exit (index N-1) to the injector (index 0). Fast, and the initial guess for solve_axial."""
    N = setup.N
    T2, T3 = np.empty(N), np.empty(N)
    T_inf = np.full(N, setup.T_inf_0, dtype=float)
    Q_chan, u_fluid = np.empty(N), np.empty(N)

    for idx in range(N - 1, -1, -1):
        sol = solve_station_insulated(setup, idx, T_inf[idx], nu_scale, bartz_scale)
        T2[idx], T3[idx] = sol.T2, sol.T3
        Q_chan[idx], u_fluid[idx] = sol.Q_fluid, sol.u_fluid
        if idx > 0:
            T_inf[idx - 1] = T_inf[idx] + sol.Q_fluid / (setup.mdot_chan[idx] * sol.cp_fluid)

    return assemble_result(setup, T2, T3, T_inf, Q_chan, u_fluid)
