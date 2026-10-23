from dataclasses import dataclass

import numpy as np

from geometric_functions import calculate_geometry
from hot_gas_temp import calculate_parameters, calculate_power
from gasproperties import calculate_mu_gas, calculate_k_gas, calculate_cp_gas
from HeatTransferFunct import (pran, T_adiabatic_wall, K_COOLANT, rho_ipa70, mu_ipa70,
                               calc_velocity, channel_pressure_drop)

"""
The purpose of this script is to do everything that has to happen ONCE before either heat transfer
solver (axially insulated or axial conduction) runs: parse the engine into per-station arrays,
work out the coolant flow at every station, and, afterwards, turn a solver's temperatures into the
result dict that the printing and plotting code reads.

INPUTS
------
engine        : EncoreHeatTransfer.Engine (inputs: n_channels, P0, T0, gamma, R, M, OF, ...)
chamber_geo   : dict from contour_parser.parse_contour

OUTPUTS
-------
build_setup           -> EngineSetup, every per-station array a solver needs (all SI)
coolant_pressure_profile -> channel pressure at every station, from a coolant temperature profile
assemble_result       -> the result dict (same keys for both solvers)

ASSUMPTIONS
-----------
The contour csv is constant dx
Gas transport properties (and so Pr and the recovery factor) are evaluated once at (T0, P0)
Coolant flows from the exit (x[-1]) to the injector (x[0]), so the arrays are marched with
decreasing index
"""


@dataclass
class EngineSetup:
    # axial grid
    x: np.ndarray                 # station positions [m]
    dx: float                     # station spacing [m]
    A: np.ndarray                 # flow area [m^2]
    r: np.ndarray                 # hot-gas radius, sqrt(A/pi) [m]
    # channel geometry at every station [m]
    a: np.ndarray                 # channel width (derived from the circumference)
    h_c: np.ndarray               # channel height (AKA b)
    fin: np.ndarray               # fin width
    t_BW: np.ndarray              # bottom wall thickness
    # hot gas
    Mach: np.ndarray
    T_static: np.ndarray          # static gas temperature [K]
    T_aw: np.ndarray              # adiabatic wall temperature [K] 
    p_gas: np.ndarray             # static gas pressure [Pa]
    mu_gas: float
    k_gas: float
    cp_gas: float
    Pr: float
    # coolant
    mdot_chan: np.ndarray         # per-channel coolant flow at each station [kg/s]
    L: np.ndarray                 # length along the coolant path from the exit, for Hauser [m]
    k_f: float                    # coolant conductivity [W/m-K]
    T_inf_0: float                # coolant temperature entering at the exit end [K]
    # engine
    n_channels: int
    P0: float
    T0: float
    gamma: float
    R: float
    c_star: float
    inj_stiffness: float
    # throat
    D_t: float
    A_t: float
    Rc_throat: float
    # totals
    mdot_total: float             # total propellant flow [kg/s]
    output_power: float           # [W]

    @property
    def N(self):
        return len(self.x)


def load_channel_dims(engine, x):
    """t_BW, fin_width and h_c arrays [m] on the stations x, with the minimum wall thickness enforced."""
    prof = engine.channel_profiles(x)
    t_BW, fin, h_c = prof["t_BW"], prof["fin_width"], prof["h_c"]
    if engine.min_wall_thickness is not None and t_BW.min() < engine.min_wall_thickness:
        i = int(np.argmin(t_BW))
        raise ValueError(f"t_BW = {t_BW[i]*1e3:.3f} mm at x = {x[i]*1e3:.1f} mm is below the "
                         f"minimum wall thickness of {engine.min_wall_thickness*1e3:.3f} mm")
    return t_BW, fin, h_c


def map_coolant_drops(engine, x):
    """{station index: coolant removed per channel [kg/s]} - each requested drop lands on the
    nearest station, and drops landing on the same station add up."""
    drop_at = {}
    for x_drop, drop in engine.mdot_drops:
        idx = int(np.argmin(np.abs(x - x_drop)))
        drop_at[idx] = drop_at.get(idx, 0.0) + drop
        print(f"Coolant drop of {drop*1e3:.3f} g/s per channel requested at x = {x_drop*1e3:.1f} mm "
              f"-> applied at station x = {x[idx]*1e3:.1f} mm (index {idx})")
    return drop_at


def per_channel_mdot(x, mdot_f_c, drop_at):
    """Per-channel coolant flow [kg/s] at every station. The coolant enters at the exit with the
    full flow and loses `drop` at each drop station on its way to the injector."""
    N = len(x)
    mdot = np.empty(N)
    local = mdot_f_c
    for idx in range(N - 1, -1, -1):
        if idx in drop_at:
            local -= drop_at[idx]
            if local <= 0:
                raise ValueError(f"Coolant drops remove all flow by x = {x[idx]*1e3:.1f} mm")
        mdot[idx] = local
    return mdot


def build_setup(engine, chamber_geo):
    """Everything the solvers need, computed once. See EngineSetup for the fields."""
    x, A = chamber_geo["x"], chamber_geo["A"]
    N = len(x)
    dx = x[1] - x[0]

    t_BW, fin, h_c = load_channel_dims(engine, x)
    a, P_fin, Ac_fin = calculate_geometry(A, x, engine.n_channels, t_BW, fin)  # a = derived channel width

    Mach, A_star, mdot, res = calculate_parameters(A, x, engine.P0, engine.T0, engine.gamma, engine.R)
    Mach = np.asarray(Mach, float)
    p_gas = np.array([r[4] for r in res])         # local hot-gas static pressure [Pa]
    T_static = np.array([r[5] for r in res])      # local hot-gas static temperature [K]

    # gas transport properties at the stagnation state, one value for the whole engine
    mu_gas = calculate_mu_gas(engine.M, engine.T0, engine.P0)
    k_gas = calculate_k_gas(engine.M, engine.T0, engine.P0)
    cp_gas = calculate_cp_gas(engine.M, engine.T0, engine.P0)
    Pr = pran(cp_gas, mu_gas, k_gas)
    T_aw = T_adiabatic_wall(T_static, Mach, engine.gamma, Pr)

    mdot_f = engine.mdot_true / (engine.OF + 1) # FIX ME
    mdot_f_c = mdot_f / engine.n_channels
    drop_at = map_coolant_drops(engine, x)
    mdot_chan = per_channel_mdot(x, mdot_f_c, drop_at)

    L = np.cumsum(np.full(N, dx))[::-1]           # L[idx] = (N - idx)*dx, measured from the exit

    output_power = calculate_power(engine.mdot_true, cp_gas, T_static[-1], Mach[-1], engine.gamma, engine.R)

    return EngineSetup(
        x=x, dx=dx, A=np.asarray(A, float), r=np.sqrt(np.asarray(A, float) / np.pi),
        a=a, h_c=h_c, fin=fin, t_BW=t_BW,
        Mach=Mach, T_static=T_static, T_aw=T_aw, p_gas=p_gas,
        mu_gas=mu_gas, k_gas=k_gas, cp_gas=cp_gas, Pr=Pr,
        mdot_chan=mdot_chan, L=L, k_f=K_COOLANT, T_inf_0=engine.T_inf_0,
        n_channels=engine.n_channels, P0=engine.P0, T0=engine.T0, gamma=engine.gamma, R=engine.R,
        c_star=engine.c_star, inj_stiffness=engine.inj_stiffness,
        D_t=chamber_geo["D_t"], A_t=chamber_geo["A_t"], Rc_throat=chamber_geo["Rc_throat_up"],
        mdot_total=engine.mdot_true, output_power=output_power)


def coolant_pressure_profile(setup, T_inf):
    """Channel pressure [Pa] at every station for the coolant temperature profile T_inf.

    The frictional loss of each cell only depends on rho, mu, v and Dh, not on the absolute
    pressure level, so the trace is first built from a placeholder 0 at the exit and then shifted
    so that the coolant arrives at the injector end at P0*(1 + injector stiffness).

    Returns (P_chan, channel_pressure_loss, starting_fluid_pressure).
    """
    N = setup.N
    P_raw = np.zeros(N)
    for idx in range(N - 1, 0, -1):
        rho = rho_ipa70(T_inf[idx])
        mu = mu_ipa70(T_inf[idx])
        u = calc_velocity(setup.mdot_chan[idx], rho, setup.a[idx], setup.h_c[idx])
        dp = channel_pressure_drop(rho, u, mu, setup.a[idx], setup.h_c[idx], setup.dx)
        P_raw[idx - 1] = P_raw[idx] - dp

    channel_pressure_loss = P_raw[-1] - P_raw[0]
    starting_fluid_pressure = setup.P0 * (1 + setup.inj_stiffness) + channel_pressure_loss
    return P_raw + starting_fluid_pressure, channel_pressure_loss, starting_fluid_pressure


def assemble_result(setup, T2, T3, T_inf, Q_chan, u_fluid, **extras):
    """The result dict both solvers return, so printing and plotting do not care which one ran.

    T2, T3  : gas-side and coolant-side wall temperature [K]
    T_inf   : coolant bulk temperature [K]
    Q_chan  : heat into the coolant, per channel [W], at every station
    u_fluid : coolant velocity [m/s]
    extras  : anything solver specific (T_wall, history, ...), stored as given
    """
    pitch_hot = 2 * np.pi * setup.r / setup.n_channels     # hot-wall width per channel [m]
    P_chan, loss, start = coolant_pressure_profile(setup, T_inf)

    result = {"T1": np.asarray(setup.T_static), "T2": np.asarray(T2), "T3": np.asarray(T3), #BIG CHANGE HERE 
              "T_inf": np.asarray(T_inf),
              "Q_fluid": np.asarray(Q_chan) / (pitch_hot * setup.dx) / 1e6,    # heat flux [MW/m^2]
              "P_chan": P_chan, "u_fluid": np.asarray(u_fluid),
              "fluid_power": setup.n_channels * float(np.sum(Q_chan)),
              "channel_pressure_loss": loss, "starting_fluid_pressure": start,
              "mdot_chan": setup.mdot_chan}
    result.update(extras)
    return result