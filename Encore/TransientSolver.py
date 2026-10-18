from Enginecontourfunc import *
from HeatTransferFunct import *
from scipy.linalg import solve_banded
import numpy as np

RHO_INCO = 8190.0   # kg/m^3, held at the cold value (mass is conserved)


def cp_inco(T):
    """
    Specific heat of Inconel 718 [J/kg-K] at temperature T [K] (scalar or array).

    Source: J. Phys.: Conf. Ser. 1382 (2019) 012175, doi:10.1088/1742-6596/1382/1/012175
            (XXXV Siberian Thermophysical Seminar), Eqs. (1)-(3), fitted in J/(g K), x1000 here.
      298-800 K   : 0.362 + 2.118e-4 T
      800-900 K   : -0.946 + 2.95e-3 T - 1.379e-6 T^2
      1070-1361 K : 0.639 - 3.355e-6 T
    900-1070 K (solid-state phase transformation region, no fit given): linear bridge between
      the end values of Eq.(2) and Eq.(3); the transformation enthalpy is NOT included.
    Clamped to the end values outside 298-1361 K (solidus is 1537.65 K per the paper's Table 1).
    """
    T = np.clip(np.asarray(T, dtype=float), 298.0, 1361.0)

    c1 = lambda t: 1000.0*(0.362 + 2.118e-4*t)
    c2 = lambda t: 1000.0*(-0.946 + 2.95e-3*t - 1.379e-6*t**2)
    c3 = lambda t: 1000.0*(0.639 - 3.355e-6*t)

    c900, c1070 = c2(900.0), c3(1070.0)
    bridge = c900 + (c1070 - c900)*(T - 900.0)/(1070.0 - 900.0)

    cp = np.where(T < 800.0, c1(T),
         np.where(T <= 900.0, c2(T),
         np.where(T < 1070.0, bridge, c3(T))))
    return cp if cp.ndim else float(cp)

def wall_radii(r_hot, t_BW, N):
    """
    Radii of the N+1 nodes across the wall, r[0] = hot face, r[N] = coolant-side face.
    N equal-thickness layers of t_BW/N each.
    """
    return r_hot + np.linspace(0.0, t_BW, N + 1)

def layer_volumes(radii, dx, n_channels):
    """Metal volume of each layer for ONE channel's share of the ring [m^3]."""
    return np.pi * (radii[1:]**2 - radii[:-1]**2) * dx / n_channels

def node_volumes(V_layers):
    """Volume owned by each node: half of each adjacent layer (end nodes own half of one layer)."""
    V_node = np.zeros(len(V_layers) + 1)
    V_node[:-1] += 0.5 * V_layers
    V_node[1:]  += 0.5 * V_layers
    return V_node

def node_capacitances(T_nodes, V_node):
    """C_i = rho * cp(T_i) * V_i  [J/K] for each node."""
    return RHO_INCO * cp_inco(T_nodes) * V_node

def fin_capacitance(T_base, T_cool, h_c, k_wall, finw, h_chan, dx):
    """
    Effective capacitance [J/K] of one channel's fin, to be added to the coolant-side node N.

    T_base, T_cool : fin base temp (node N) and local coolant temp [K]
    h_c            : coolant-side heat transfer coefficient [W/m^2K]
    k_wall         : wall conductivity at the fin temp [W/mK]
    finw, h_chan   : fin width and height (= channel height) [m]
    dx             : axial station length [m]

    phi = tanh(mL)/(mL) is the fraction of the fin mass that follows the base temperature, from
    the same insulated-tip fin solution (m = sqrt(h*P/(k*A))) that RthFin uses.
    """
    m_fin = np.sqrt(h_c * 2.0 / (k_wall * finw))        # P/A = 2*dx / (finw*dx)
    mL = m_fin * h_chan
    phi = np.tanh(mL) / mL
    T_mean = 0.5 * (T_base + T_cool)                    # the fin spans these two temperatures
    return phi * RHO_INCO * cp_inco(T_mean) * finw * h_chan * dx

def station_conductances(T_nodes, T_cool, h_g, h_c, r_hot, t_BW, a, finw, h_chan, dx, n_channels):
    """
    Conductances G = 1/R [W/K] for ONE channel at ONE axial station.

    T_nodes : (N+1,) current wall node temperatures [K], node 0 = hot face
    T_cool  : local coolant temperature [K]
    h_g     : hot-gas coefficient from h_bartz [W/m^2K]
    h_c     : coolant coefficient from hCoolant [W/m^2K]
    r_hot   : hot-gas radius [m],  t_BW : wall thickness [m]
    a, finw, h_chan : channel width, fin width, channel height [m]
    dx      : axial station length [m],  n_channels : number of channels

    returns G_g (scalar), G_layers (N,), G_back (scalar)
    """
    N = len(T_nodes) - 1
    radii = wall_radii(r_hot, t_BW, N)
    dr = t_BW / N

    # gas side: hot-face area belonging to one channel, at r_hot (consistent with RthBW)
    G_g = h_g * (2*np.pi*r_hot*dx / n_channels)

    # wall layers: RthBW applied to each layer, k evaluated at the layer's mean temperature
    G_layers = np.array([
        1.0 / RthBW(calculate_kc(T_nodes[i], T_nodes[i+1]), radii[i], dr, dx, n_channels)
        for i in range(N)
    ])

    # coolant side: channel floor (convection) in parallel with the fin
    k_fin = calculate_kc(T_nodes[-1], T_cool)          # fin conductivity at its mean temperature
    G_back = 1.0 / RthConv(h_c, a, dx) + 1.0 / RthFin(h_c, k_fin, h_chan, finw, dx)

    return G_g, G_layers, G_back


def step_station(T_old, C, G_g, G_layers, G_back, T_aw, T_cool, dt):
    """
    Advance one station's wall nodes by one backward-Euler step.

    T_old    : (N+1,) node temperatures at time n [K]
    C        : (N+1,) node capacitances [J/K]
    G_g, G_layers, G_back : conductances from station_conductances [W/K]
    T_aw, T_cool : gas recovery temp and local coolant temp [K] (fixed during the step)
    dt       : time step [s]

    returns T_new (N+1,), q_cool = heat into the coolant [W]
    """
    n = len(T_old)
    memory = C / dt

    # diagonal: C/dt + every conductance touching the node
    diag = memory.copy()
    diag[0]   += G_g                  # node 0 touches the gas
    diag[:-1] += G_layers             # each node touches the layer on its outer side
    diag[1:]  += G_layers             # ...and the layer on its inner side
    diag[-1]  += G_back               # last node touches the coolant

    # right-hand side: memory of the old temperature + fixed-temperature boundaries
    b = memory * T_old
    b[0]  += G_g * T_aw
    b[-1] += G_back * T_cool

    # tridiagonal matrix in the banded form scipy wants: rows = [upper, main, lower]
    ab = np.zeros((3, n))
    ab[0, 1:]  = -G_layers
    ab[1, :]   = diag
    ab[2, :-1] = -G_layers

    T_new = solve_banded((1, 1), ab, b)
    q_cool = G_back * (T_new[-1] - T_cool)
    return T_new, q_cool

def step_station_nl(T_old, T_aw, T_cool, h_g_func, h_c, geom, dt,
                    tol=1e-6, max_iter=50, relax=1.0):
    """
    One backward-Euler step at one station, iterating until k(T), cp(T), h_g(T_hw) and the fin
    terms are consistent with the new temperatures.

    T_old    : (N+1,) wall node temps at time n [K]
    T_aw     : gas recovery temp [K],  T_cool : local coolant temp [K]
    h_g_func : function(T_hw) -> hot-gas coefficient [W/m^2K]  (wraps h_bartz, see below)
    h_c      : coolant coefficient [W/m^2K] (held fixed within the step)
    geom     : dict with r_hot, t_BW, a, finw, h_chan, dx, n_channels
    relax    : 1.0 = no relaxation; use 0.5-0.7 if the iteration oscillates

    returns T_new, q_cool [W], h_g (final), iterations used
    """
    N = len(T_old) - 1
    VN = node_volumes(layer_volumes(wall_radii(geom["r_hot"], geom["t_BW"], N),
                                    geom["dx"], geom["n_channels"]))
    T_guess = T_old.copy()

    for it in range(1, max_iter + 1):
        h_g = h_g_func(T_guess[0])
        G_g, G_l, G_b = station_conductances(T_guess, T_cool, h_g, h_c,
                                             geom["r_hot"], geom["t_BW"], geom["a"],
                                             geom["finw"], geom["h_chan"], geom["dx"],
                                             geom["n_channels"])
        C = node_capacitances(T_guess, VN)
        k_fin = calculate_kc(T_guess[-1], T_cool)
        C[-1] += fin_capacitance(T_guess[-1], T_cool, h_c, k_fin,
                                 geom["finw"], geom["h_chan"], geom["dx"])

        T_new, q_cool = step_station(T_old, C, G_g, G_l, G_b, T_aw, T_cool, dt)

        err = np.max(np.abs(T_new - T_guess))
        if err < tol:
            return T_new, q_cool, h_g, it
        T_guess = T_guess + relax * (T_new - T_guess)

    raise RuntimeError(f"Station did not converge in {max_iter} iterations (last change {err:.2e} K)")

def march_step(T_wall_old, stations, T_cool_in, P_in, mdot_ch, dt):
    """
    Advance ALL stations by one time step, sweeping along the coolant path.

    T_wall_old : (K, N+1) wall node temps at time n [K]; row k = k-th station in FLOW order
    stations   : list of K dicts: {"geom": {...}, "T_aw": float, "h_g_func": callable}
                 (geom has r_hot, t_BW, a, finw, h_chan, dx, n_channels)
    T_cool_in, P_in : coolant inlet temperature [K] and pressure [Pa]
    mdot_ch    : coolant mass flow through ONE channel [kg/s]
    dt         : time step [s]
    """
    K = len(stations)
    T_wall_new = np.empty_like(T_wall_old)
    T_cool = np.empty(K + 1);  T_cool[0] = T_cool_in     # coolant temp entering station k = T_cool[k]
    P      = np.empty(K + 1);  P[0] = P_in
    q      = np.empty(K)
    h_c_arr = np.empty(K)
    boiling = np.zeros(K, dtype=bool)
    L_cum = 0.0                                          # distance from the channel inlet [m]

    for k, s in enumerate(stations):
        g = s["geom"]
        Tc = T_cool[k]

        # coolant properties and velocity at the station's inlet state
        rho, cp, mu = rho_ipa70(Tc), cp_ipa70(Tc), mu_ipa70(Tc)
        v = calc_velocity(mdot_ch, rho, g["a"], g["h_chan"])
        L_cum += g["dx"]
        h_c = hCoolant(mu, K_COOLANT, cp, rho, v, g["a"], g["h_chan"], L_cum)

        # the wall at this station (step 4)
        T_wall_new[k], q[k], _, _ = step_station_nl(T_wall_old[k], s["T_aw"], Tc,
                                                    s["h_g_func"], h_c, g, dt)

        # hand the coolant on to the next station
        T_cool[k+1] = update_temp(Tc, q[k], mdot_ch, cp)
        P[k+1] = P[k] - channel_pressure_drop(rho, v, mu, g["a"], g["h_chan"], g["dx"])

        h_c_arr[k] = h_c
        boiling[k] = T_wall_new[k, -1] > T_sat_coolant(P[k])   # coolant-side wall above T_sat?

    return T_wall_new, T_cool, P, q, h_c_arr, boiling

K, N = 20, 10
n_ch = 100
r_hot, t_BW, finw, h_chan, dx = 0.017, 0.5e-3, 0.55e-3, 1.5e-3, 5e-3
a = 2*np.pi*(r_hot + t_BW)/n_ch - finw
geom = dict(r_hot=r_hot, t_BW=t_BW, a=a, finw=finw, h_chan=h_chan, dx=dx, n_channels=n_ch)

stations = [dict(geom=geom, T_aw=3000.0,
                 h_g_func=lambda T_hw: 5000.0*(1.0 - 0.15*(T_hw - 300.0)/1000.0)) for _ in range(K)]

mdot_ch = 1.0 / n_ch                  # 1 kg/s of fuel split over 100 channels
T_in, P_in = 300.0, 4.5e6             # placeholder inlet pressure

T_wall = np.full((K, N+1), 300.0)
dt, t = 1e-3, 0.0
for step in range(1, 301):
    T_wall, T_cool, P, q, h_c = march_step(T_wall, stations, T_in, P_in, mdot_ch, dt)
    t += dt
    if step in (1, 10, 50, 100, 300):
        print(f"t={t*1e3:4.0f} ms  max T_hw={T_wall[:,0].max():7.1f} K  T_cool_out={T_cool[-1]:6.2f} K  "
              f"dP={(P[0]-P[-1])/1e3:6.1f} kPa  h_c={h_c[0]:6.0f}->{h_c[-1]:6.0f}  Q_total={q.sum():6.1f} W")