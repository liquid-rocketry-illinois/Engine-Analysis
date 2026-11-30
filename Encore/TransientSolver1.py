"""
Transient wall-temperature solver for a regeneratively cooled engine (standalone, not yet wired
into the Engine class).

Model, per channel, per axial station:
    T_aw --G_g-- N0 --G_1-- N1 -- ... -- N_N --(G_conv + G_fin)-- T_cool
with a thermal capacitance C_i on every wall node (fin mass lumped on the last node).
Backward Euler in time, a tridiagonal solve per station, a fixed point iteration per station for
the temperature dependent properties, and the coolant treated as quasi-steady: at every time step it
is marched from its inlet through the stations in FLOW order.

NOTE on names: here h_c is the COOLANT heat transfer coefficient [W/m^2K] and h_chan is the channel
height [m]. (In the Engine class, h_c is the channel height.)
"""
import numpy as np
from scipy.linalg import solve_banded
from HeatTransferFunct import *     # RthBW, RthFin, RthConv, calculate_kc, hCoolant, coolant properties, ...

RHO_INCO = 8190.0   # kg/m^3, held at the cold value (mass is conserved)


# =====================================================================================================
# Step 1: wall mesh and capacitances
# =====================================================================================================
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
    """Radii of the N+1 nodes across the wall, r[0] = hot face, r[N] = coolant-side face (N equal layers)."""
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
    Effective capacitance [J/K] of one channel's fin, added to the coolant-side node N.
    phi = tanh(mL)/(mL) is the fraction of the fin mass that follows the base temperature (insulated-tip
    fin, the same m = sqrt(h*P/(k*A)) that RthFin uses).
    """
    m_fin = np.sqrt(h_c * 2.0 / (k_wall * finw))        # P/A = 2*dx / (finw*dx)
    mL = m_fin * h_chan
    phi = np.tanh(mL) / mL
    T_mean = 0.5 * (T_base + T_cool)
    return phi * RHO_INCO * cp_inco(T_mean) * finw * h_chan * dx


# =====================================================================================================
# Step 2: conductances
# =====================================================================================================
def station_conductances(T_nodes, T_cool, h_g, h_c, r_hot, t_BW, a, finw, h_chan, dx, n_channels):
    """
    Conductances G = 1/R [W/K] for ONE channel at ONE axial station.
    returns G_g (scalar), G_layers (N,), G_back (scalar)
    """
    N = len(T_nodes) - 1
    radii = wall_radii(r_hot, t_BW, N)
    dr = t_BW / N

    G_g = h_g * (2*np.pi*r_hot*dx / n_channels)

    G_layers = np.array([
        1.0 / RthBW(calculate_kc(T_nodes[i], T_nodes[i+1]), radii[i], dr, dx, n_channels)
        for i in range(N)
    ])

    k_fin = calculate_kc(T_nodes[-1], T_cool)
    G_back = 1.0 / RthConv(h_c, a, dx) + 1.0 / RthFin(h_c, k_fin, h_chan, finw, dx)

    return G_g, G_layers, G_back


# =====================================================================================================
# Step 3: one backward Euler step at one station (properties frozen)
# =====================================================================================================
def step_station(T_old, C, G_g, G_layers, G_back, T_aw, T_cool, dt):
    """
    Advance one station's wall nodes by one backward-Euler step.
    returns T_new (N+1,), q_gas [W] (from the gas into node 0), q_cool [W] (out to the coolant),
            stored [W] (rate of heat storage in the metal, sum C_i (T_new - T_old)/dt)
    """
    n = len(T_old)
    memory = C / dt

    diag = memory.copy()
    diag[0]   += G_g
    diag[:-1] += G_layers
    diag[1:]  += G_layers
    diag[-1]  += G_back

    b = memory * T_old
    b[0]  += G_g * T_aw
    b[-1] += G_back * T_cool

    ab = np.zeros((3, n))
    ab[0, 1:]  = -G_layers
    ab[1, :]   = diag
    ab[2, :-1] = -G_layers

    T_new = solve_banded((1, 1), ab, b)
    q_gas  = G_g * (T_aw - T_new[0])
    q_cool = G_back * (T_new[-1] - T_cool)
    stored = np.sum(C * (T_new - T_old)) / dt
    return T_new, q_gas, q_cool, stored


# =====================================================================================================
# Step 4: property iteration at one station
# =====================================================================================================
def step_station_nl(T_old, T_aw, T_cool, h_g_func, h_c, geom, dt, tol=1e-6, max_iter=50, relax=1.0):
    """
    One backward-Euler step at one station, iterating until k(T), cp(T), h_g(T_hw) and the fin terms
    are consistent with the new temperatures. (G and C come from the guess, the memory term always
    uses T_old.)

    returns T_new, info dict {q_gas, q_cool, stored, h_g, iters}
    """
    N = len(T_old) - 1
    VN = node_volumes(layer_volumes(wall_radii(geom["r_hot"], geom["t_BW"], N),
                                    geom["dx"], geom["n_channels"]))
    T_guess = T_old.copy()
    err = np.inf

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

        T_new, q_gas, q_cool, stored = step_station(T_old, C, G_g, G_l, G_b, T_aw, T_cool, dt)

        err = np.max(np.abs(T_new - T_guess))
        if err < tol:
            return T_new, dict(q_gas=q_gas, q_cool=q_cool, stored=stored, h_g=h_g, iters=it)
        T_guess = T_guess + relax * (T_new - T_guess)

    raise RuntimeError(f"Station did not converge in {max_iter} iterations (last change {err:.2e} K)")


# =====================================================================================================
# Step 5: the coolant march (all stations, one time step)
# =====================================================================================================
def march_step(T_wall_old, stations, T_cool_in, P_in, mdot_ch, dt,
               ramp=1.0, T_ref=300.0, nu_scale=1.0, bartz_scale=1.0):
    """
    Advance ALL stations by one time step, sweeping along the coolant path.

    T_wall_old : (K, N+1) wall node temps at time n; row k = k-th station in FLOW order
    stations   : list of K dicts {"geom": {...}, "T_aw": float, "h_g_func": callable(T_hw)}, FLOW order
    T_cool_in, P_in : coolant inlet temperature [K] and pressure [Pa]
    mdot_ch    : (K,) coolant mass flow through ONE channel at each station [kg/s]
    ramp       : 0..1 gas-side "how far into the startup" factor. h_g scales as ramp^0.8 (h ~ Pc^0.8)
                 and T_aw moves from T_ref to its full value linearly.
    nu_scale, bartz_scale : uncertainty multipliers on the coolant coefficient and on Bartz h
    """
    K = len(stations)
    T_wall_new = np.empty_like(T_wall_old)
    T_cool = np.empty(K + 1);  T_cool[0] = T_cool_in
    P      = np.empty(K + 1);  P[0] = P_in
    q_gas, q_cool, stored = np.empty(K), np.empty(K), np.empty(K)
    h_c_arr, h_g_arr, iters = np.empty(K), np.empty(K), np.empty(K, dtype=int)
    L_cum = 0.0
    hg_mult = bartz_scale * ramp**0.8

    for k, s in enumerate(stations):
        g = s["geom"]
        Tc = T_cool[k]
        mdot = mdot_ch[k]

        rho, cp, mu = rho_ipa70(Tc), cp_ipa70(Tc), mu_ipa70(Tc)
        v = calc_velocity(mdot, rho, g["a"], g["h_chan"])
        L_cum += g["dx"]
        h_c = nu_scale * hCoolant(mu, k_ipa70(Tc), cp, rho, v, g["a"], g["h_chan"], L_cum)

        T_aw_eff = T_ref + ramp * (s["T_aw"] - T_ref)
        h_g_func = lambda T_hw, f=s["h_g_func"]: hg_mult * f(T_hw)

        try:
            Tn, info = step_station_nl(T_wall_old[k], T_aw_eff, Tc, h_g_func, h_c, g, dt)
        except RuntimeError:                                  # oscillating: retry with under-relaxation
            Tn, info = step_station_nl(T_wall_old[k], T_aw_eff, Tc, h_g_func, h_c, g, dt,
                                       relax=0.5, max_iter=200)
        T_wall_new[k] = Tn
        q_gas[k], q_cool[k], stored[k] = info["q_gas"], info["q_cool"], info["stored"]
        h_g_arr[k], iters[k], h_c_arr[k] = info["h_g"], info["iters"], h_c

        T_cool[k+1] = update_temp(Tc, q_cool[k], mdot, cp)
        P[k+1] = P[k] - channel_pressure_drop(rho, v, mu, g["a"], g["h_chan"], g["dx"])

    return dict(T_wall=T_wall_new, T_cool=T_cool, P=P, q_gas=q_gas, q_cool=q_cool, stored=stored,
                h_c=h_c_arr, h_g=h_g_arr, iters=iters)


# =====================================================================================================
# Step 6: building the stations from engine profiles
# =====================================================================================================
def make_h_g_func(T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A):
    """Wraps your h_bartz so the only input left is the hot-wall temperature."""
    return lambda T_hw: h_bartz(T_hw, T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A)

def build_stations(x, r_hot, t_BW, fin_width, h_chan, n_channels, T_aw, h_g_funcs, flow_from_exit=True):
    """
    Turns per-point profiles (all arrays of length K, in x order) into the station list for march_step.

    x, r_hot, t_BW, fin_width, h_chan : contour and channel profiles [m]
    T_aw      : (K,) gas recovery temperature at every point [K]
    h_g_funcs : list of K callables f(T_hw) -> Bartz h [W/m^2K]
    flow_from_exit : True = coolant enters at the nozzle exit and flows toward the injector (the order
                     your solve_insulated uses: last index first). The list is then in FLOW order.

    Channel width comes from n*(a + fin_width) = 2*pi*(r + t_BW), as in the Engine class.
    Returns (stations, order). order[k] = x-index of the k-th station in flow order.
    """
    x = np.asarray(x, float)
    dx = np.abs(np.gradient(x))
    K = len(x)
    order = np.arange(K)[::-1] if flow_from_exit else np.arange(K)
    stations = []
    for i in order:
        a = 2*np.pi*(r_hot[i] + t_BW[i]) / n_channels - fin_width[i]
        if a <= 0:
            raise ValueError(f"Channel width is not positive at x = {x[i]*1000:.1f} mm")
        stations.append(dict(
            geom=dict(r_hot=float(r_hot[i]), t_BW=float(t_BW[i]), a=float(a), finw=float(fin_width[i]),
                      h_chan=float(h_chan[i]), dx=float(dx[i]), n_channels=n_channels),
            T_aw=float(T_aw[i]), h_g_func=h_g_funcs[i], idx=int(i)))
    return stations, order

def to_x_order(arr_flow, order):
    """Re-orders an array (first axis = flow order) back to the contour's x order."""
    out = np.empty_like(arr_flow)
    out[order] = arr_flow
    return out

def inlet_pressure(stations, mdot_ch, T_cool_in, P0, inj_stiffness=0.20):
    """
    Coolant feed pressure: chamber pressure * (1 + injector stiffness) at the injector end, plus the
    channel's own friction loss. The loss is taken from a dry march with the coolant at T_cool_in
    (it varies little with the wall temperature), same rule as run_engine.
    """
    P, T = 1.0e6, T_cool_in
    for k, s in enumerate(stations):
        g = s["geom"]
        rho, mu = rho_ipa70(T), mu_ipa70(T)
        v = calc_velocity(mdot_ch[k], rho, g["a"], g["h_chan"])
        P -= channel_pressure_drop(rho, v, mu, g["a"], g["h_chan"], g["dx"])
    total_drop = 1.0e6 - P
    return P0 * (1.0 + inj_stiffness) + total_drop


# =====================================================================================================
# Step 7: the time loop
# =====================================================================================================
DEFAULT_LIMITS = {"material limit (925 K)": 925.0, "solidus (1537.65 K)": 1537.65}

def run_transient(stations, order, T_cool_in, P_in, mdot_ch, n_nodes=10, T_init=300.0,
                  t_end=2.0, dt_fine=1e-3, t_fine=0.1, dt_coarse=5e-3, t_ramp=0.0,
                  limits=None, stop_at_last_limit=True, steady_rate=0.05,
                  nu_scale=1.0, bartz_scale=1.0, record_every=1, verbose=True):
    """
    Marches the whole engine in time from a uniform wall temperature T_init.

    n_nodes : wall nodes per station (n_nodes - 1 layers). Use >= 9 for 50 um layers on a 0.5 mm wall.
    t_end   : final time [s].  dt_fine until t_fine, dt_coarse afterwards (backward Euler is stable for any dt;
              the fine early steps resolve the steepest gradients).
    t_ramp  : startup ramp time [s] of the gas side (0 = full gas conditions at t = 0, a step input)
    limits  : dict name -> temperature [K] for the hot-face (node 0) temperature. Time of first crossing is
              interpolated between steps and reported with the station location.
    stop_at_last_limit : stop when the highest limit is reached
    steady_rate : also stop if the peak hot-face temperature changes slower than this [K/s] (steady state)

    returns dict: t, T_hw_max, x_hot (index in x order of the hottest station), T_wall_final (x order, (K, n_nodes)),
                  Q_total, T_cool_out, balance_err, hit (limit -> (time, x index)), final arrays, status
    """
    limits = DEFAULT_LIMITS if limits is None else limits
    K = len(stations)
    T_wall = np.full((K, n_nodes), float(T_init))
    n_ch = stations[0]["geom"]["n_channels"]

    hist = dict(t=[0.0], T_hw_max=[T_init], x_hot=[stations[0]["idx"]], Q_total=[0.0],
                T_cool_out=[T_cool_in], balance_err=[0.0],T_wall_hist=[T_wall.copy()])
    hit = {}
    t, step, status = 0.0, 0, "reached t_end"
    prev_max = T_init
    last = None
    top_limit = max(limits.values()) if limits else None

    while t < t_end - 1e-12:
        dt = dt_fine if t < t_fine else dt_coarse
        dt = min(dt, t_end - t)
        t_new = t + dt
        ramp = 1.0 if t_ramp <= 0 else min(1.0, t_new / t_ramp)

        last = march_step(T_wall, stations, T_cool_in, P_in, mdot_ch, dt,
                          ramp=ramp, T_ref=T_init, nu_scale=nu_scale, bartz_scale=bartz_scale)
        T_wall = last["T_wall"]
        step += 1

        T_hw = T_wall[:, 0]
        kmax = int(np.argmax(T_hw))
        cur_max = float(T_hw[kmax])
        q_gas, q_cool, stored = last["q_gas"].sum(), last["q_cool"].sum(), last["stored"].sum()
        bal = (q_gas - q_cool - stored) / max(abs(q_gas), 1e-12)

        for name, Tlim in limits.items():
            if name not in hit and cur_max >= Tlim:
                f = (Tlim - prev_max) / max(cur_max - prev_max, 1e-12)
                hit[name] = (t + f*dt, stations[kmax]["idx"])
                if verbose:
                    print(f"  >> {name}: reached at t = {hit[name][0]*1e3:.1f} ms, x index {stations[kmax]['idx']}")

        rate = (cur_max - prev_max) / dt
        prev_max = cur_max
        t = t_new

        if step % record_every == 0:
            hist["t"].append(t);               hist["T_hw_max"].append(cur_max)
            hist["x_hot"].append(stations[kmax]["idx"]);   hist["Q_total"].append(float(n_ch * q_cool))
            hist["T_cool_out"].append(last["T_cool"][-1]);  hist["balance_err"].append(bal)
            hist["T_wall_hist"].append(T_wall.copy())

        if stop_at_last_limit and top_limit is not None and cur_max >= top_limit:
            status = "hit the highest limit"
            break
        if t > t_ramp + t_fine and abs(rate) < steady_rate and step > 5:
            status = "steady state (peak hot-face temperature stopped changing)"
            break

    out = dict(hist)
    out.update(Q_total=np.array(hist["Q_total"]), t=np.array(hist["t"]), T_hw_max=np.array(hist["T_hw_max"]),
               balance_err=np.array(hist["balance_err"]), T_cool_out=np.array(hist["T_cool_out"]),
               T_wall_hist=np.array(hist["T_wall_hist"]),
               hit=hit, status=status, order=order,
               T_wall_final=to_x_order(T_wall, order),
               T_cool_final=last["T_cool"] if last else None, P_final=last["P"] if last else None,
               q_cool_final=to_x_order(last["q_cool"], order) if last else None,
               h_c_final=to_x_order(last["h_c"], order) if last else None,
               h_g_final=to_x_order(last["h_g"], order) if last else None)
    return out


def boiling_check(result, stations):
    """
    Flags stations where the coolant-side wall node is above the coolant saturation temperature at the
    local channel pressure (run it on the final state; T_sat_coolant is a bisection, so not every step).
    returns a boolean array in x order.
    """
    Tw = result["T_wall_final"][:, -1]
    P_flow = result["P_final"][:-1]
    P_x = to_x_order(P_flow, result["order"])
    T_sat = np.array([T_sat_coolant(p) for p in P_x])
    return Tw > T_sat, T_sat
