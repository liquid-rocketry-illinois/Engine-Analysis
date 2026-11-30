#!/usr/bin/env python3
"""
Heat leaking through an axial crack in the ablative liner and into the casing - 2D version.

Cross-section of the casing wall under one crack:
    x = depth through the wall (0 = hot ID face, L = outer face, insulated)
    y = sideways distance from the crack centerline (symmetric, so only one half is modeled;
        far edge at y = Y_half is insulated)
The hot face is heated ONLY over the strip directly under the crack (|y| < w/2), the rest of the ID is
insulated (protected by the liner). The steel next to the strip now pulls heat away (side losses).

Two cases:
 1) FLOWING crack (choked-capped leak), swept over crack widths 0.01 - 2.00 mm
    Hot gas is pushed chamber -> crack -> backside -> leaking crush seal -> atmosphere.
    Heat into the casing strip under the crack = min(convection limit, energy limit)
 2) STAGNANT crack (backside sealed, no flow)
    Only conduction down the column of gas in the crack + radiation from the chamber
    seen through the crack opening
 Reference: full exposure (WorstCase.py, Bartz on the whole ID, corrected mu)

New vs the 1D version:
 - 2D conduction in the casing (side losses)
 - 304 SS k(T) and cp(T) from Incropera Table A.1
 - Crack gas h uses film-temperature gas properties T_f = (T_aw + T_w)/2 (from a CEA frozen table)
 - Implicit (backward Euler) finite-volume solver: always stable, needed because the cells under a
   0.025 mm crack are tiny (explicit would need ~1e6 time steps)

Remaining assumptions (see write-up):
 - Gas arrives at the casing at T_aw (crack walls heat up to gas temp within ms)
 - All heat delivered by the gas goes into the casing strip under the crack
 - The crack is the only flow restriction (backside gap + seal resistance ignored -> overestimates flow)
 - Slot Nusselt number applied at the crack bottom
 - Each crack treated alone (3 cracks are ~120 deg apart, far further apart than the heat spreads)
 - No melting / phase change modeled

Returns 5 graphs:
 1) stagnant crack:            hot face / mid-wall / outer temps vs time
 2) worst-case crack width:    hot face / mid-wall / outer temps vs time
 3) reasonable crack width:    hot face / mid-wall / outer temps vs time
 4) peak hot face and outer temps vs crack width
 5) 2D temperature maps of the casing cross-section at end of burn: stagnant and worst case
(1-4: temps on the crack centerline = hottest column of the casing)
and two CSVs (stagnant, and the worst plausible crack)
"""
import os
'''SPEED: numpy/scipy's linear algebra library (OpenBLAS) uses every CPU thread by default. For our small
(~1000 node) systems, coordinating 24 threads costs ~50x more than the solve itself.
Force 1 thread. MUST be set before numpy is imported.'''
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solveh_banded
from rocketcea.cea_obj_w_units import CEA_Obj
from rocketcea.cea_obj import add_new_fuel

# =========================== INPUTS ===========================
p_c = 220            # chamber pressure [psi]
r_of = 1.0           # O/F
Dt_in, De_in = 1.399, 2.4        # throat, exit diameter [in]
D_casing_in = 5.0                # closure / casing inner diameter [in]
t_liner_in = 1.0                 # ablative liner thickness [in] = crack depth delta
t_casing_in = 0.25               # casing wall thickness [in]
rc_in = 1.5 * (Dt_in / 2)        # throat radius of curvature (for a rao nozzle) [in]

P_back = 101325.0    # pressure behind the liner / where the crack gas vents [Pa]
                     # atmosphere = crush seal leaking = worst case (biggest delta P)

T_init = 293.0       # initial temperature [K]
t_end, dt = 10.0, 0.01           # end time, output step (CSV rows) [s]
'''Solver time step GROWS during the burn: temperatures change fast in the first ~0.1 s and slowly after,
so start small and lengthen the step. Implicit = always stable, step size only affects accuracy.
Results are interpolated back onto the dt grid above for the CSVs and plots.'''
dt_first = 1e-3                  # first solver step [s]
dt_growth = 1.05                 # each step this much longer than the last
dt_max = 0.05                    # longest solver step [s]
N = 21               # output nodes through the wall along the crack centerline (CSV columns)

rho_steel = 8000.0   # 304 SS density [kg/m^3]
'''304 SS properties vs temperature, Incropera Table A.1 (AISI 304). Held constant past 1500 K'''
T_tab_steel = np.array([300.0, 400.0, 600.0, 800.0, 1000.0, 1200.0, 1500.0])   # K
k_tab_steel = np.array([14.9, 16.6, 19.8, 22.6, 25.4, 28.0, 31.7])            # W/m*K
cp_tab_steel = np.array([477.0, 515.0, 557.0, 582.0, 611.0, 640.0, 682.0])    # J/kg*K
use_k_of_T = True    # False -> k = k_const
use_cp_of_T = True   # False -> cp = cp_const
k_const, cp_const = 14.9, 500.0

Y_half_mm = 30.0     # casing modeled sideways from the crack centerline [mm] (far edge insulated)
n_strip = 4          # grid cells across the half-width of the heated strip
growth = 1.2         # each grid cell is this much bigger than the last moving away from the crack
dx_max_frac = 0.1    # largest cell through the wall, as a fraction of wall thickness
dy_max_mm = 2.0      # largest cell sideways [mm] (far from the crack, temperatures barely change)

'''Crack widths to sweep [mm]. Dense where the physics changes (hairline region and the laminar ->
turbulent switch around 0.12 mm), coarser for wide cracks that are already physically unlikely.
  0.01 - 0.10 mm : hairline, consistent with "went unnoticed" before the hotfire
  0.10 - 0.50 mm : opened up / eroded during firing
  0.50 - 2.00 mm : badly eroded; the leak flow these need is implausible (see leak % printout)'''
w_sweep_mm = np.round(np.concatenate((np.arange(0.010, 0.100, 0.002),
                                      np.arange(0.100, 0.500, 0.005),
                                      np.arange(0.500, 2.000 + 1e-9, 0.025))), 3)
w_reasonable_mm = 0.10  # "most reasonable" crack: upper end of hairline (anything wider would have been seen)
w_stag_mm = 1.00     # stagnant crack width: widest crack sees the most radiation = conservative
n_cracks = 3         # number of axial cracks (one per cast seam)
L_crack_in = 9.0     # crack length = liner length [in]  !! ESTIMATED FROM PHOTO, MEASURE !! (only used for leak %)
max_leak_pct = 10.0  # largest total leak through the cracks (% of engine mass flow) treated as physically
                     # plausible. JUDGMENT CALL: 10% of the propellant torching out of the seals would be
                     # very obvious. Worst case = hottest crack that stays under this limit.
eps_rad = 1.0        # emissivity of chamber gas and casing (blackbody = conservative)
# ==============================================================

IN = 0.0254
PSI = 6894.757
SIGMA = 5.670374e-8          # Stefan-Boltzmann [W/m^2 K^4]
R_U = 8314.462618            # universal gas constant [J/kmol K]
p_c = p_c*PSI
Dt = Dt_in * IN
De = De_in * IN
delta = t_liner_in * IN      # crack depth [m]
L = t_casing_in * IN         # casing wall thickness [m]
Y_half = Y_half_mm * 1e-3

# ---------------- CEA ----------------
card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=62.4
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=37.6
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)
cea = CEA_Obj(oxName='LOX', fuelName='IPA70', cstar_units='m/s',
              pressure_units='Pa', temperature_units='K',
              sonic_velocity_units='m/s', specific_heat_units='J/kg-K',
              viscosity_units='poise', thermal_cond_units='W/cm-degC')

At = np.pi * (Dt/2)**2
Ae = np.pi * (De/2)**2
eps = Ae / At
Tc = cea.get_Tcomb(Pc=p_c, MR=r_of)                               # K
cstar = cea.get_Cstar(Pc=p_c, MR=r_of)                            # m/s
Cp_gas, visc_P, k_Wcm, Pr = cea.get_Chamber_Transport(Pc=p_c, MR=r_of, eps=eps)
'''Unit check (from rocketcea/units.py):
1 poise = 0.1 Pa-s          -> multiply by 0.1  (NOTE: WorstCase.py multiplies by 10, which makes mu 100x too big
                                                 and Bartz h about 100^0.2 = 2.5x too big. Fixed here.)
1 W/cm-K = 100 W/m-K        -> multiply by 100  (rocketcea default for k is mcal/cm-K-s, so units are set explicitly above)
'''
mu = visc_P * 0.1                                                 # poise -> Pa-s
k_g = k_Wcm * 100.0                                               # W/cm-K -> W/m-K
MW, gamma = cea.get_Chamber_MolWt_gamma(Pc=p_c, MR=r_of, eps=eps)
R_gas = R_U / MW                                                  # specific gas constant [J/kg K]

D_gas = (D_casing_in - 2 * t_liner_in)*IN                         # 3 in
A_chamber = np.pi * (D_gas/2) ** 2
AR = A_chamber / At


def mach_subsonic(AR, g):
    lo, hi = 1e-5, 1.0
    f = lambda M: (1 / M) * ((2 / (g + 1)) * (1 + (g - 1) / 2 * M * M)) ** ((g + 1) / (2 * (g - 1)))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > AR else (lo, mid)
    return 0.5 * (lo + hi)

M = mach_subsonic(AR, gamma)
r_rec = Pr ** (1 / 3)
T_aw = Tc * (1 + r_rec * (gamma - 1) / 2 * M ** 2) / (1 + (gamma - 1) / 2 * M ** 2)


def h_bartz(T_hw, T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A):
    '''sigma is Bartz's own film-temperature correction, so Bartz already uses film properties'''
    sigma = 1 / ((0.5 * (T_hw / T_s) * (1 + ((gamma - 1) / 2) * M ** 2) + 0.5) ** 0.68
                 * (1 + ((gamma - 1) / 2) * M ** 2) ** 0.12)
    return ((0.026 / D_star ** 0.2) * ((mu ** 0.2 * cp) / Pr ** 0.6) * (P_c / c_star) ** 0.8
            * (D_star / rad) ** 0.1) * (A_star / A) ** 0.9 * sigma


def h_gas(T_hw):
    return h_bartz(T_hw, Tc, gamma, M, Dt, mu, Cp_gas, Pr, p_c, cstar, rc_in * IN, At, A_chamber)


# ======================= FILM-TEMPERATURE GAS PROPERTIES =======================
'''The gas touching the wall is much cooler than the core, and mu and k drop a lot with temperature.
Standard practice: evaluate mu, k, Pr at the film temperature   T_f = (T_aw + T_w)/2

CEA only reports properties at the chamber / throat / exit. To get them at other temperatures,
hold the chamber composition FROZEN and expand it to a range of area ratios: each exit state is the
same gas at a lower temperature. That gives a table of mu, k, Pr vs T which we interpolate at T_f.
(Frozen = the gas near the cold wall has no time to recombine; this is the usual choice for film properties)
'''
_T, _mu, _k, _Pr = [Tc], [], [], []
_cp0, _mu0, _k0, _Pr0 = cea.get_Chamber_Transport(Pc=p_c, MR=r_of, eps=eps, frozen=1)
_mu.append(_mu0); _k.append(_k0); _Pr.append(_Pr0)
for e in np.geomspace(1.05, 300, 40):
    _T.append(cea.get_Temperatures(Pc=p_c, MR=r_of, eps=e, frozen=1)[2])
    _cpe, _mue, _ke, _Pre = cea.get_Exit_Transport(Pc=p_c, MR=r_of, eps=e, frozen=1)
    _mu.append(_mue); _k.append(_ke); _Pr.append(_Pre)
_order = np.argsort(_T)
T_film_tab = np.array(_T)[_order]
mu_film_tab = np.array(_mu)[_order] * 0.1        # poise -> Pa-s
k_film_tab = np.array(_k)[_order] * 100.0        # W/cm-K -> W/m-K
Pr_film_tab = np.array(_Pr)[_order]


def film_props(T_f):
    return (np.interp(T_f, T_film_tab, mu_film_tab),
            np.interp(T_f, T_film_tab, k_film_tab),
            np.interp(T_f, T_film_tab, Pr_film_tab))


# ======================= FLOWING CRACK PHYSICS =======================
'''Mass flux through the crack G = m_dot / (w*L_c)   [kg/m^2 s]
Everything is per unit crack-opening area, so the crack length L_c cancels out

Viscous (laminar Poiseuille between two plates, isothermal ideal gas, integrated over the crack depth):
    m_dot = w^3*L_c*(P1^2 - P2^2) / (24*mu*R*T*delta)
    G_visc = w^2*(P1^2 - P2^2) / (24*mu*R*T*delta)
    (if the flow is actually turbulent this OVERestimates the flow -> still conservative)
    The flow is set by the BULK gas in the crack (walls are at ~T_aw), so bulk mu here, not film

Choked cap (crack can't pass more than a choked orifice of the same area):
    m_dot_max = P_c*(w*L_c)/c*   ->   G_choke = P_c/c*
    only applies if P_back is below the critical pressure ratio

G = min(G_visc, G_choke)
'''
P_crit = p_c * (2 / (gamma + 1)) ** (gamma / (gamma - 1))   # below this the crack can choke
G_choke = p_c / cstar


def crack_flow(w, T_w):
    G_visc = w ** 2 * (p_c ** 2 - P_back ** 2) / (24 * mu * R_gas * T_aw * delta)
    G = min(G_visc, G_choke) if P_back < P_crit else G_visc
    choked = (P_back < P_crit) and (G_visc >= G_choke)

    '''Convection limit: h the gas in the slot can actually pass to the wall, using FILM properties
    T_f = (T_aw + T_w)/2  ->  mu_f, k_f, Pr_f
    D_h = 2w (two parallel plates), Re = G*D_h/mu_f
    laminar: Nu = 7.54 (parallel plates, constant wall temp)
    turbulent (Re > 2300): Dittus-Boelter Nu = 0.023 Re^0.8 Pr^0.3 (n = 0.3 because the gas is being cooled)
    take the larger of the two so the transition never dips (conservative)
    '''
    mu_f, k_f, Pr_f = film_props(0.5 * (T_aw + np.asarray(T_w, dtype=float)))
    D_h = 2 * w
    Re = G * D_h / mu_f
    Nu = np.where(Re < 2300, 7.54, np.maximum(7.54, 0.023 * Re ** 0.8 * Pr_f ** 0.3))
    h_conv = Nu * k_f / D_h

    '''Energy limit: the gas can't deliver more heat than it carries in
    q = m_dot*cp*(T_aw - T_w) / (w*L_c) = G*cp*(T_aw - T_w)   ->   h_energy = G*cp   (bulk cp)
    '''
    h_energy = G * Cp_gas
    h_eff = np.minimum(h_conv, h_energy)
    return dict(G=G, choked=choked, Re=Re, h_conv=h_conv, h_energy=h_energy, h_eff=h_eff,
                limit=np.where(h_energy < h_conv, "energy", "convection"))


'''Which crack width is worst?  (In 1D it was w*, where h_eff peaks. In 2D it is NOT.)
With side losses, what matters is the heat per unit crack LENGTH going into the steel:
    q' = h_eff * w * (T_aw - T_w)      [W/m]
The steel spreads a thin line of heat sideways, so the peak temp follows q', not h.
  energy limited (very narrow):   h = G*cp, G ~ w^2       ->  q' ~ w^3        (rises fast)
  laminar, convection limited:    h = 7.54*k/(2w)         ->  q' = 3.77*k*dT  (FLAT, independent of w)
  turbulent, choked:              h ~ Re^0.8/w ~ w^-0.2   ->  q' ~ w^0.8      (keeps rising)
So peak temperature keeps rising with width; the worst case is the WIDEST crack you believe can exist.
What bounds it physically is the leak flow: a wide choked crack needs a big fraction of the engine's
mass flow escaping through the seals (printed as leak %), which would have been obvious.
'''
mdot_engine = p_c * At / cstar                             # total engine mass flow [kg/s]


def leak_fraction(w):
    '''total leak through all cracks / engine mass flow'''
    return crack_flow(w, T_init)["G"] * w * (L_crack_in * IN) * n_cracks / mdot_engine


# ======================= 2D CASING CONDUCTION =======================
def k_steel(T):
    return np.interp(T, T_tab_steel, k_tab_steel) if use_k_of_T else np.full_like(T, k_const)


def cp_steel(T):
    return np.interp(T, T_tab_steel, cp_tab_steel) if use_cp_of_T else np.full_like(T, cp_const)


def stretched(total, fine_len, n_fine, growth, d_max):
    '''Grid points from 0 to total: n_fine equal cells up to fine_len, then each cell `growth` times
    bigger than the last (capped at d_max). Fine where the gradients are (under the crack), coarse far away'''
    pts = list(np.linspace(0, fine_len, n_fine + 1))
    d = fine_len / n_fine
    while pts[-1] < total:
        d = min(d * growth, d_max)
        pts.append(pts[-1] + d)
    pts[-1] = total
    if len(pts) > 3 and (pts[-1] - pts[-2]) < 0.3 * (pts[-2] - pts[-3]):
        pts.pop(-2)                                        # don't leave a sliver cell at the edge
    return np.array(pts)


def cv_widths(p):
    '''Each node owns the space halfway to its neighbors (boundary nodes own half a cell)'''
    d = np.diff(p)
    c = np.empty(len(p))
    c[0], c[-1] = d[0] / 2, d[-1] / 2
    c[1:-1] = (d[:-1] + d[1:]) / 2
    return c


steps = int(round(t_end / dt))
t = np.arange(steps + 1) * dt
x_out = np.linspace(0, L, N)                               # output depths (same as the old 1D nodes)

# solver time steps: dt_first, growing by dt_growth, capped at dt_max, last one trimmed to land on t_end
_dts = []
_d = dt_first
while sum(_dts) < t_end - 1e-12:
    _dts.append(min(_d, t_end - sum(_dts)))
    _d = min(_d * dt_growth, dt_max)
dt_steps = np.array(_dts)
t_solve = np.concatenate(([0.0], np.cumsum(dt_steps)))


def solve_2d(w_heat, q_func, uniform=False):
    '''Implicit finite-volume solver for the casing cross-section.

    Energy balance on the little box each node owns (same idea as the ghost node in the 1D code):
        rho*cp*V*(T_new - T_old)/dt = sum over 4 neighbors of C*(T_nb - T_new) + A_heated*q
        C = k_face*(face length)/(distance between nodes)   (thermal conductance to that neighbor)
    Neighbors are taken at the NEW time (backward Euler) -> no stability limit at all.
    All nodes are coupled, so each time step is one linear system  A*T_new = b  (symmetric, banded -> fast)

    Hot face: only nodes under the crack strip get heat. A_heated = how much of each node's face
    lies inside |y| < w/2. The flux is linearized about the old temperature:
        q(T_new) ~ q(T_old) + dq/dT*(T_new - T_old)   (exact for q = h*(Taw - T), since dq/dT = -h)
    k(T), cp(T) and h(T_w) are evaluated at the old time step (lagged)
    All other faces insulated: liner-covered ID, outer face, centerline (symmetry), far edge.

    uniform=True heats the whole ID -> no sideways gradients -> identical to the old 1D slab.
    '''
    a = Y_half if uniform else w_heat / 2                  # heated half-width
    if uniform:
        y = np.array([0.0, Y_half])
        x = stretched(L, L / 80, 1, growth, L * dx_max_frac)
    else:
        y = stretched(Y_half, a, n_strip, growth, dy_max_mm * 1e-3)
        x = stretched(L, a / n_strip, 1, growth, L * dx_max_frac)
    Ny, Nx = len(y), len(x)
    dxn, dyn = np.diff(x), np.diff(y)
    dxc, dyc = cv_widths(x), cv_widths(y)
    V = dyc[:, None] * dxc[None, :]                        # box area per unit axial length

    faces = np.concatenate(([0.0], 0.5 * (y[1:] + y[:-1]), [Y_half]))
    A_face = np.clip(np.minimum(faces[1:], a) - faces[:-1], 0, None)
    jh = np.nonzero(A_face > 0)[0]                         # hot-face nodes under the strip
    Ah = A_face[jh]

    T = np.full((Ny, Nx), T_init)                          # T[j, i]: j = sideways, i = through wall
    center_s = np.empty((len(t_solve), N))                 # centerline temps at the solver times
    center_s[0] = T_init
    q_s = np.zeros(len(t_solve))
    ab = np.zeros((Nx + 1, Ny * Nx))                       # upper banded storage for solveh_banded
    offx = np.zeros((Ny, Nx))
    for n, dts in enumerate(dt_steps):
        k = k_steel(T)
        rcV = rho_steel * cp_steel(T) * V / dts
        Cx = 0.5 * (k[:, :-1] + k[:, 1:]) * dyc[:, None] / dxn[None, :]   # through-wall links
        Cy = 0.5 * (k[:-1, :] + k[1:, :]) * dxc[None, :] / dyn[:, None]   # sideways links
        diag = rcV.copy()
        diag[:, :-1] += Cx
        diag[:, 1:] += Cx
        diag[:-1, :] += Cy
        diag[1:, :] += Cy
        rhs = rcV * T
        Tw = T[jh, 0]
        q, dqdT = q_func(Tw)
        diag[jh, 0] -= Ah * dqdT
        rhs[jh, 0] += Ah * (q - dqdT * Tw)
        q_s[n] = q[0]
        '''node p = j*Nx + i. Neighbor through the wall = p+1, neighbor sideways = p+Nx'''
        ab[Nx] = diag.ravel()
        offx[:, :-1] = -Cx
        ab[Nx - 1, 1:] = offx.ravel()[:-1]
        ab[0, Nx:] = (-Cy).ravel()
        T = solveh_banded(ab, rhs.ravel(), check_finite=False).reshape(Ny, Nx)
        center_s[n + 1] = np.interp(x_out, x, T[0])       # crack centerline (hottest column)
    q_s[-1] = q_func(T[jh, 0])[0][0]

    # back onto the regular output time grid t (every dt) for CSVs / plots
    center = np.column_stack([np.interp(t, t_solve, center_s[:, i]) for i in range(N)])
    return dict(center=center, T_final=T, x=x, y=y, q=np.interp(t, t_solve, q_s), nodes=Ny * Nx,
                edge_rise=T[-1].max() - T_init)


def time_to(Tcol, T_lim):
    idx = np.argmax(Tcol >= T_lim)
    return t[idx] if Tcol[idx] >= T_lim else np.nan


# ======================= CASE 1: FLOWING CRACK SWEEP =======================
'''q = h_eff(T_w)*(T_aw - T_w) on the strip under the crack, dq/dT = -h_eff'''
def q_crack(w):
    def f(Tw):
        h = crack_flow(w, Tw)["h_eff"]
        return h * (T_aw - Tw), -h
    return f


flow = {}
for w_mm in w_sweep_mm:
    flow[w_mm] = solve_2d(w_mm * 1e-3, q_crack(w_mm * 1e-3))
    flow[w_mm].update(crack_flow(w_mm * 1e-3, T_init))
    print(f"  solved w = {w_mm:.3f} mm ({flow[w_mm]['nodes']} nodes)   ", end="\r")
print()

# peak (max over the burn) hot face and outer face temps on the crack centerline, for every width
peak_hot = np.array([flow[w]["center"][:, 0].max() for w in w_sweep_mm])
peak_out = np.array([flow[w]["center"][:, -1].max() for w in w_sweep_mm])
leak_pct = np.array([100 * leak_fraction(w * 1e-3) for w in w_sweep_mm])
plausible = leak_pct <= max_leak_pct
'''Worst case = hottest crack whose leak is still physically plausible
(peak temp keeps rising with width, so without this limit the "worst case" is just the widest crack swept)'''
w_worst = w_sweep_mm[plausible][np.argmax(peak_hot[plausible])]
w_limit = w_sweep_mm[plausible].max()                             # widest plausible crack
w_reas = min(w_sweep_mm, key=lambda kk: abs(kk - w_reasonable_mm))

# ======================= CASE 2: STAGNANT CRACK =======================
'''No flow: gas in the crack is a still column, hot (T_aw) at the chamber end, casing at the bottom
Conduction through the gas column (Fourier), k at the column's mean (film) temperature:
    q_cond = k_f*(T_aw - T_w)/delta
Radiation from the chamber through the crack opening:
    view factor between two directly opposed parallel strips of width w, distance delta apart:
        F = sqrt(1 + (delta/w)^2) - delta/w   (~ w/(2*delta) for a deep thin crack)
    q_rad = F*eps*sigma*(Tc^4 - T_w^4)     (chamber gas at Tc, treated as a blackbody = conservative)
'''
w_stag = w_stag_mm * 1e-3
F_view = np.sqrt(1 + (delta / w_stag) ** 2) - delta / w_stag


def q_stagnant(Tw):
    k_f = film_props(0.5 * (T_aw + Tw))[1]
    q = k_f * (T_aw - Tw) / delta + F_view * eps_rad * SIGMA * (Tc ** 4 - Tw ** 4)
    dqdT = -k_f / delta - 4 * F_view * eps_rad * SIGMA * Tw ** 3
    return q, dqdT

stag = solve_2d(w_stag, q_stagnant)
T_stag = stag["center"]

# ======================= REFERENCE: FULL EXPOSURE (WorstCase.py, corrected mu) =======================
def q_bartz(Tw):
    h = h_gas(Tw)
    return h * (T_aw - Tw), -h

bartz = solve_2d(None, q_bartz, uniform=True)
T_bartz = bartz["center"]


# ---------------- print summary ----------------
mu_f0, k_f0, Pr_f0 = film_props(0.5 * (T_aw + T_init))
print(f"Tc = {Tc:.0f} K, T_aw = {T_aw:.0f} K, M_chamber = {M:.3f}, gamma = {gamma:.3f}, MW = {MW:.2f}")
print(f"bulk: mu = {mu:.3e} Pa-s, k_g = {k_g:.3f} W/m-K, cp = {Cp_gas:.0f} J/kg-K, Pr = {Pr:.3f}")
print(f"film at T_w = T_init (T_f = {0.5*(T_aw+T_init):.0f} K): mu = {mu_f0:.3e} Pa-s, k = {k_f0:.3f} W/m-K, Pr = {Pr_f0:.3f}")
print(f"P_back = {P_back:.0f} Pa, P_crit = {P_crit:.0f} Pa, G_choke = Pc/c* = {G_choke:.0f} kg/m^2-s")
print(f"Engine mass flow = {mdot_engine:.3f} kg/s; leak % assumes {n_cracks} cracks x {L_crack_in} in long")
print(f"Bartz h at T_init = {h_gas(T_init):.0f} W/m^2-K (full exposure reference)")
print(f"Stagnant (w = {w_stag_mm} mm): F = {F_view:.4f}")
print(f"Largest temperature rise at the far edge (y = {Y_half_mm} mm): "
      f"{max(r['edge_rise'] for r in flow.values()):.1f} K  (should be ~0 if the domain is wide enough)")
print()
print("Peak temps on the crack centerline over the burn. Flow columns at the start of the burn (T_w = T_init).")
print(f"{'w [mm]':>8} {'G':>6} {'Re':>7} {'choked':>7} {'limit':>11} {'h_eff':>8} {'q/L [kW/m]':>11} "
      f"{'leak %':>7} {'T_hot max':>10} {'T_out max':>10}")
for w_mm, Th, To in zip(w_sweep_mm, peak_hot, peak_out):
    f = flow[w_mm]
    qL = float(f['h_eff']) * w_mm * 1e-3 * (T_aw - T_init) / 1e3
    print(f"{w_mm:8.3f} {f['G']:6.0f} {float(f['Re']):7.0f} {str(f['choked']):>7} {str(f['limit']):>11} "
          f"{float(f['h_eff']):8.0f} {qL:11.2f} {100*leak_fraction(w_mm*1e-3):7.2f} {Th:10.0f} {To:10.0f}")
print(f"{'stagnant':>8} {'':>6} {'':>7} {'':>7} {'':>11} {'':>8} {'':>11} {'':>7} "
      f"{T_stag[:,0].max():10.0f} {T_stag[:,-1].max():10.0f}")
print(f"{'Bartz':>8} {'':>6} {'':>7} {'':>7} {'':>11} {'':>8} {'':>11} {'':>7} "
      f"{T_bartz[:,0].max():10.0f} {T_bartz[:,-1].max():10.0f}")
print()
print(f"Reasonable crack w = {w_reas:.3f} mm: hot face {flow[w_reas]['center'][:,0].max():.0f} K, "
      f"outer {flow[w_reas]['center'][:,-1].max():.0f} K, leak {100*leak_fraction(w_reas*1e-3):.1f}% of engine flow")
iw = list(w_sweep_mm).index(w_worst)
print(f"Worst plausible crack (leak <= {max_leak_pct:.0f}%) w = {w_worst:.3f} mm: hot face {peak_hot[iw]:.0f} K, "
      f"outer {peak_out[iw]:.0f} K, leak {leak_pct[iw]:.1f}% of engine flow")
print(f"Widest crack swept w = {w_sweep_mm[-1]:.3f} mm: hot face {peak_hot[-1]:.0f} K, "
      f"outer {peak_out[-1]:.0f} K, leak {leak_pct[-1]:.0f}% of engine flow (not physical)")


# ---------------- CSVs ----------------
node_hdr = ",".join(f"T_center_{xi*1e3:.3f}mm" for xi in x_out)

# stagnant: same format as casing_temps.csv (time, then one column per depth on the crack centerline)
np.savetxt("stagnant_casing_temps.csv", np.column_stack((t, T_stag)), delimiter=",",
           header="time_s," + node_hdr, comments="", fmt="%.6g")

# worst plausible flowing crack: same format
np.savetxt("worst_case_casing_temps.csv", np.column_stack((t, flow[w_worst]["center"])), delimiter=",",
           header="time_s," + node_hdr, comments="", fmt="%.6g")


# ---------------- plots ----------------
'''Plots 1-3 share the same axes (scaled to the worst case) so they can be compared side by side'''
y_top = flow[w_worst]["center"][:, 0].max() + 50


fig1, ax1 = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
for a, Tc_hist, title in (
        (ax1[0], T_stag, f"Stagnant crack (sealed, w = {w_stag_mm:.2f} mm)"),
        (ax1[1], flow[w_reas]["center"],
         f"Reasonable: w = {w_reas:.3f} mm (leak {100*leak_fraction(w_reas*1e-3):.1f}%)"),
        (ax1[2], flow[w_worst]["center"],
         f"Worst plausible: w = {w_worst:.3f} mm (leak {100*leak_fraction(w_worst*1e-3):.0f}%)")):
    for col, lab, i in (("C3", "hot face (casing ID)", 0),
                        ("C1", "mid-wall", N // 2),
                        ("C0", "outer face (casing OD)", -1)):
        a.plot(t, Tc_hist[:, i], color=col, label=lab)
    a.set_ylim(T_init - 50, y_top)
    a.set_xlim(0, t_end)
    a.set_xlabel("time [s]")
    a.set_title(title)
    a.grid(alpha=0.3)
ax1[0].set_ylabel("temperature on crack centerline [K]")
ax1[0].legend()
fig1.suptitle("Casing temperature under the crack vs time (leak = % of engine mass flow)")
fig1.tight_layout()

fig4, a4 = plt.subplots(figsize=(8, 5))
a4.plot(w_sweep_mm, peak_hot, color="C3", label="hot face (casing ID)")
a4.plot(w_sweep_mm, peak_out, color="C0", label="outer face (casing OD)")
a4.axhline(T_bartz[:, 0].max(), color="C3", ls="-.", lw=1, label="full exposure (Bartz): hot face")
a4.axhline(T_bartz[:, -1].max(), color="C0", ls="-.", lw=1, label="full exposure (Bartz): outer face")
a4.axvline(w_reas, color="gray", ls="--", lw=1, label=f"reasonable crack ({w_reas:.2f} mm)")
a4.axvline(w_worst, color="k", ls="--", lw=1, label=f"worst plausible crack ({w_worst:.3f} mm)")
a4.axvspan(w_limit, w_sweep_mm[-1], color="gray", alpha=0.15,
           label=f"leak > {max_leak_pct:.0f}% of engine flow (implausible)")
a4.set_xscale("log")
a4.set_xlim(w_sweep_mm[0], w_sweep_mm[-1])
a4.set_ylim(T_init - 50, max(peak_hot.max(), T_bartz[:, 0].max()) + 100)
a4.set_xlabel("crack width [mm]")
a4.set_ylabel(f"peak temperature during {t_end:.0f} s burn [K]")
a4.set_title("Peak casing temperature under a flowing crack vs crack width")
a4.grid(alpha=0.3, which="both")
a4.legend(fontsize=9)
fig4.tight_layout()

'''2D temperature map of the casing cross-section at the end of the burn, mirrored about the crack
centerline (only half is solved). Hot face (casing ID) at the top, crack at x = 0.'''
fig5, ax5 = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
for a5, r, title in ((ax5[0], stag, f"Stagnant crack (w = {w_stag_mm:.2f} mm)"),
                     (ax5[1], flow[w_worst], f"Worst plausible flowing crack (w = {w_worst:.3f} mm)")):
    yf = np.concatenate((-r["y"][::-1], r["y"][1:])) * 1e3
    Tf = np.concatenate((r["T_final"][::-1], r["T_final"][1:]), axis=0)
    cs = a5.contourf(yf, r["x"] * 1e3, Tf.T, levels=40, cmap="inferno")   # own color scale per map
    a5.set_xlim(-15, 15)
    a5.set_xlabel("distance from crack centerline [mm]")
    a5.set_title(f"{title} at t = {t_end:.0f} s")
    fig5.colorbar(cs, ax=a5, label="T [K]")
ax5[0].invert_yaxis()
ax5[0].set_ylabel("depth from casing ID [mm]")
fig5.tight_layout()

# save figures next to the CSVs (folder the script is run from)
fig1.savefig("temps_vs_time.png", dpi=200, bbox_inches="tight")
fig4.savefig("peak_temp_vs_crack_width.png", dpi=200, bbox_inches="tight")
fig5.savefig("casing_2D_maps.png", dpi=200, bbox_inches="tight")

plt.show()
