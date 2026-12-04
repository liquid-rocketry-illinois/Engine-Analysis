"""
Everything that happens ONCE before any heat transfer solver runs.

    Engine                    the engine inputs (built in main.py)
    build_setup(engine, geo)  -> EngineSetup, every per-station array a solver needs (all SI)
    with_coolant_drops        a copy of a setup with different coolant drops (film holes) - no rebuild
    coolant_pressure_profile  channel pressure at every station, from a coolant temperature profile
    assemble_result           the result dict every steady solver returns (same keys for all)

ASSUMPTIONS
-----------
The contour csv is constant dx
Gas transport properties (and so Pr and the recovery factor) are evaluated once at (T0, P0)
Coolant flows from the exit (x[-1]) to the injector (x[0]), so the arrays are marched with
decreasing index
"""

from dataclasses import dataclass, replace

import numpy as np

from .channel_geometry import calculate_geometry, load_profile
from .combustion import calculate_mu_gas, calculate_k_gas, calculate_cp_gas
from .coolant_props import rho_ipa70, mu_ipa70
from .correlations import pran, T_adiabatic_wall, calc_velocity, channel_pressure_drop
from .isentropic import calculate_parameters, calculate_power


class Engine:
    """The engine inputs. Channel dimensions (t_BW, fin_width, h_c) are a constant [m] or a csv path."""

    def __init__(self, n_channels, c_star, t_BW, P0, T0, contour_file_name,
                 fin_width, h_c, gamma, R, M, T_inf_0, OF, mdot_true, inj_stiffness=0.20,
                 min_wall_thickness=None, mdot_drops=None, film_rows=None, film_params=None,
                 axial_conduction=True, axial_max_iter=100, axial_tol=1e-3,
                 transient=False, n_nodes=10, dt_fine=0.005, dt_coarse=0.02,
                 t_end=5.0, T_wall_init=300.0):
        self.n_channels = n_channels            # number of channels
        self.c_star = c_star                    # m/s
        self.t_BW = t_BW                        # m or csv path - bottom wall thickness
        self.P0 = P0                            # Pa - chamber/stagnation pressure
        self.T0 = T0                            # K - chamber/stagnation temperature
        self.contour_file_name = contour_file_name
        self.fin_width = fin_width              # m or csv path - fin width per DFM or structural requirements
        self.h_c = h_c                          # m or csv path - channel height (AKA b)
        self.gamma = gamma
        self.R = R                              # J/kg K - specific gas constant for our molecular weights
        self.M = M                              # chamber gas mass fractions, {species: Y} from CEA
        self.T_inf_0 = T_inf_0                  # K - coolant temperature entering at the nozzle exit
        self.OF = OF                            # ox to fuel ratio by mass - keep it in step with the CEA
        self.mdot_true = mdot_true              # kg/s - total propellant flow
        self.inj_stiffness = inj_stiffness      # required injector dP as a fraction of P0 (0.15-0.25 typical)
        self.min_wall_thickness = min_wall_thickness  # m - floor on t_BW (checked in channel_geometry.validate)
        self.mdot_drops = mdot_drops if mdot_drops is not None else []  # [(x [m], kg/s removed per channel)]
        self.film_rows = film_rows if film_rows is not None else []
        self.film_params = film_params
        # steady solver
        self.axial_conduction = axial_conduction  # True: solve with axial conduction in the wall
        self.axial_max_iter = axial_max_iter    # iteration cap for the axial conduction solve
        self.axial_tol = axial_tol              # convergence tolerance on both residual norms
        # transient solver
        self.transient = transient
        self.n_nodes = n_nodes                  # wall nodes per station
        self.dt_fine = dt_fine                  # s, time step for the first 20 steps
        self.dt_coarse = dt_coarse              # s, time step after that
        self.t_end = t_end                      # s, simulated burn time
        self.T_wall_init = T_wall_init          # K, uniform wall temperature at t = 0

        if self.transient and self.axial_conduction:
            raise ValueError("Cannot run transient and axial_conduction together. Set one to False.")

    def channel_profiles(self, x):
        """t_BW, fin_width and h_c [m] at every station x, whether they were given as constants or csvs."""
        return {"t_BW": load_profile(self.t_BW, x, "t_BW"),
                "fin_width": load_profile(self.fin_width, x, "fin_width"),
                "h_c": load_profile(self.h_c, x, "h_c")}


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
    T_aw: np.ndarray              # adiabatic wall temperature [K], NO film (film runs use a copy)
    p_gas: np.ndarray             # static gas pressure [Pa]
    mu_gas: float
    k_gas: float
    cp_gas: float
    Pr: float
    # coolant
    mdot_chan: np.ndarray         # per-channel coolant flow at each station [kg/s]
    L: np.ndarray                 # length along the coolant path from the exit, for Hausen [m]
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
    mdot_chan_in: float = None    # per-channel coolant flow entering at the exit, before any drop [kg/s]

    @property
    def N(self):
        return len(self.x)


def load_channel_dims(engine, x):
    """t_BW, fin_width and h_c arrays [m] on the stations x (min_wall_thickness is checked when the
    channel csvs are generated, channel_geometry.validate)."""
    prof = engine.channel_profiles(x)
    return prof["t_BW"], prof["fin_width"], prof["h_c"]


def map_coolant_drops(mdot_drops, x, verbose=True):
    """{station index: coolant removed per channel [kg/s]} - each requested drop lands on the
    nearest station, and drops landing on the same station add up."""
    drop_at = {}
    for x_drop, drop in mdot_drops:
        idx = int(np.argmin(np.abs(x - x_drop)))
        drop_at[idx] = drop_at.get(idx, 0.0) + drop
        if verbose:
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

    mdot_f = engine.mdot_true / (engine.OF + 1)    # all of the fuel goes through the channels
    mdot_f_c = mdot_f / engine.n_channels
    drop_at = map_coolant_drops(engine.mdot_drops, x)
    mdot_chan = per_channel_mdot(x, mdot_f_c, drop_at)

    L = np.cumsum(np.full(N, dx))[::-1]           # L[idx] = (N - idx)*dx, measured from the exit

    output_power = calculate_power(engine.mdot_true, cp_gas, T_static[-1], Mach[-1], engine.gamma, engine.R)

    return EngineSetup(
        x=x, dx=dx, A=np.asarray(A, float), r=np.sqrt(np.asarray(A, float) / np.pi),
        a=a, h_c=h_c, fin=fin, t_BW=t_BW,
        Mach=Mach, T_static=T_static, T_aw=T_aw, p_gas=p_gas,
        mu_gas=mu_gas, k_gas=k_gas, cp_gas=cp_gas, Pr=Pr,
        mdot_chan=mdot_chan, L=L, T_inf_0=engine.T_inf_0,
        n_channels=engine.n_channels, P0=engine.P0, T0=engine.T0, gamma=engine.gamma, R=engine.R,
        c_star=engine.c_star, inj_stiffness=engine.inj_stiffness,
        D_t=chamber_geo["D_t"], A_t=chamber_geo["A_t"], Rc_throat=chamber_geo["Rc_throat_up"],
        mdot_total=engine.mdot_true, output_power=output_power, mdot_chan_in=mdot_f_c)


def with_coolant_drops(setup, mdot_drops):
    """A copy of setup whose channels lose mdot_drops [(x, kg/s per channel)] instead (the
    film hole optimizer moves the holes without rebuilding the setup)."""
    drop_at = map_coolant_drops(mdot_drops, setup.x, verbose=False)
    return replace(setup, mdot_chan=per_channel_mdot(setup.x, setup.mdot_chan_in, drop_at))


def coolant_pressure_profile(setup, T_inf):
    """Channel pressure [Pa] at every station for the coolant temperature profile T_inf.

    The frictional loss of each cell only depends on rho, mu, v and Dh, not on the absolute
    pressure level, so the trace is first built from a placeholder 0 at the exit and then shifted
    so that the coolant arrives at the injector end at P0*(1 + injector stiffness).

    FILM HOLES: where a hole takes coolant out of the channel (setup.mdot_chan drops between station
    i+1 and i, see per_channel_mdot), the flow downstream of the hole slows down. The bled coolant leaves
    sideways carrying the stream's axial momentum, so the momentum balance across the hole gives a static
    pressure RISE of rho * u_after * (u_before - u_after) (side-outlet "regain"). It is applied at the
    hole station on top of the friction (channel_pressure_loss is the net drop, friction minus regain).

    Returns (P_chan, channel_pressure_loss, starting_fluid_pressure).
    """
    N = setup.N
    P_raw = np.zeros(N)
    for idx in range(N - 1, 0, -1):
        rho = rho_ipa70(T_inf[idx])
        mu = mu_ipa70(T_inf[idx])
        u = calc_velocity(setup.mdot_chan[idx], rho, setup.a[idx], setup.h_c[idx])
        dp = channel_pressure_drop(rho, u, mu, setup.a[idx], setup.h_c[idx], setup.dx)
        regain = 0.0
        if idx < N - 1 and setup.mdot_chan[idx] < setup.mdot_chan[idx + 1]:
            u_before = calc_velocity(setup.mdot_chan[idx + 1], rho, setup.a[idx], setup.h_c[idx])
            regain = rho * u * (u_before - u)
        P_raw[idx] += regain
        P_raw[idx - 1] = P_raw[idx] - dp

    channel_pressure_loss = P_raw[-1] - P_raw[0]
    starting_fluid_pressure = setup.P0 * (1 + setup.inj_stiffness) + channel_pressure_loss
    return P_raw + starting_fluid_pressure, channel_pressure_loss, starting_fluid_pressure


def assemble_result(setup, T2, T3, T_inf, Q_chan, u_fluid, **extras):
    """The result dict every steady solver returns, so printing and plotting do not care which one ran.

    T2, T3  : gas-side and coolant-side wall temperature [K]
    T_inf   : coolant bulk temperature [K]
    Q_chan  : heat into the coolant, per channel [W], at every station
    u_fluid : coolant velocity [m/s]
    extras  : anything solver specific (T_wall, history, ...), stored as given

    NOTE: "T1" is the hot-gas STATIC temperature (not T_aw).
    """
    pitch_hot = 2 * np.pi * setup.r / setup.n_channels     # hot-wall width per channel [m]
    P_chan, loss, start = coolant_pressure_profile(setup, T_inf)

    result = {"T1": np.asarray(setup.T_static), "T2": np.asarray(T2), "T3": np.asarray(T3),
              "T_inf": np.asarray(T_inf),
              "Q_fluid": np.asarray(Q_chan) / (pitch_hot * setup.dx) / 1e6,    # heat flux [MW/m^2]
              "P_chan": P_chan, "u_fluid": np.asarray(u_fluid),
              "fluid_power": setup.n_channels * float(np.sum(Q_chan)),
              "channel_pressure_loss": loss, "starting_fluid_pressure": start,
              "mdot_chan": setup.mdot_chan}
    result.update(extras)
    return result
