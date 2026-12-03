"""
The purpose of this module is to solve the regen channel heat transfer WITH axial conduction in the
chamber wall, by coupling the mid-wall node of every station to its neighbours.

THE METHOD
----------
Every station is collapsed to the simplified conductance network (see thermal_network.py):

    T_aw --G1-- T_wall --G2-- T_inf          and          T_wall(i) --Gax-- T_wall(i+1)

The unknown at each station is the mid-wall temperature T_wall (T_{3i-1} in the write-up). The gas
node T_aw is fixed by the flow, and the coolant bulk node T_inf is held at its current value for
the wall solve; T_inf itself is found by marching the coolant (the R2 residual and the fixed
point iteration below take care of it).

Energy balance at each wall node:

    G1 (T_aw - T_w) + G2 (T_inf - T_w) + Gax_left (T_w,left - T_w) + Gax_right (T_w,right - T_w) = 0

which is the tridiagonal system  K T = b  with

    D_i      = G1_i + G2_i + Gax_{i-1} + Gax_i              (diagonal)
    K_i,i+1  = K_i+1,i = -Gax_i                             (off diagonals)
    b_i      = G1_i T_aw,i + G2_i T_inf,i
    Gax = 0 at both ends (adiabatic ends)

Residuals (both turned into scalars with the Euclidean norm, kept UNSCALED):

    R1   = K T - b                                      energy balance at every wall node [W]
    R2_i = T_inf,i-1 - T_inf,i - q_i / (mdot_i cp_i)    coolant marching, every step      [K]

with q_i = G2_i (T_w,i - T_inf,i) the heat into the coolant bulk. Index i-1 is DOWNSTREAM in the
coolant (towards the injector). One residual can be zero while the other is not, so both must be
below the tolerance.

SOLUTION PROCEDURE
------------------
Initialize : take the axially insulated solution (T2, T3, T_inf) as the guess, T_wall = (T2+T3)/2,
             build the conductances, compute the residuals (iteration 0).
Update     : 1. solve K T = b with everything else held at its current value
             2. heat into the coolant from the new T_wall, march T_inf from the exit to the injector
             3. re-expand the network (T2_hw, T3_cw) from the new T_wall
             4. recompute everything temperature dependent: Bartz h, coolant properties, wall k, G
             5. compute the residuals
Repeat     : until r1 < tol and r2 < tol, or max_iter is reached.

INPUTS
------
setup      : engine_setup.EngineSetup
insulated  : the result dict of the axially insulated solve (the initial guess)
nu_scale, bartz_scale : the uncertainty-case multipliers
max_iter, tol         : iteration cap and tolerance, applied to both r1 and r2
axial_scale           : multiplies the axial conductances. 1 = the real model, 0 turns axial
                        conduction off (a test knob - the answer must collapse onto the insulated one)

OUTPUTS
-------
The result dict of engine_setup.assemble_result, plus:
T_wall (mid-wall temperature), history {"r1", "r2"} (index 0 is the insulated guess),
converged (bool), iterations

ASSUMPTIONS
-----------
Axial conduction path = the full pitch of one channel plus one fin, times the wall thickness
Gax between two stations is the two half-cells in series, each with its own k, pitch and thickness,
which is k*(a + fin)*t_BW/dx wherever those are uniform
"""

from dataclasses import dataclass

import numpy as np

from .coolant_props import cp_ipa70
from .engine_setup import assemble_result
from .thermal_network import coolant_state, bartz_h, wall_network



@dataclass
class Conductances:
    """Everything that depends on temperature, per station (arrays of length N, Gax length N-1)."""
    G1: np.ndarray       # gas side conductance [W/K]
    G2: np.ndarray       # coolant side conductance [W/K]
    Gax: np.ndarray      # axial conductance between station i and i+1 [W/K]
    kc: np.ndarray       # wall conductivity [W/m-K]
    R_gas: np.ndarray    # R_conv1, used to re-expand T2_hw
    R_half: np.ndarray   # R_bw / 2, used to re-expand T3_cw
    cp: np.ndarray       # coolant cp at the bulk temperature [J/kg-K]
    u: np.ndarray        # coolant velocity [m/s]


# ------------------------------------------------------------------------------------------
# Conductances
# ------------------------------------------------------------------------------------------
def axial_conductance(setup, kc):
    """Axial conduction conductance [W/K] between every pair of neighbouring wall nodes (N-1 values).

    The wall cross-section is (channel width + fin width) * t_BW. Each node owns half a cell
    on either side of the face between two stations, and the two halves are in series:
        Gax_i = 1 / ( dx/(2 k_i A_i) + dx/(2 k_i+1 A_i+1) ),  A = (a + fin) * t_BW
    """
    area = (setup.a + setup.fin) * setup.t_BW
    R_half_cell = setup.dx / (2 * kc * area)
    return 1 / (R_half_cell[:-1] + R_half_cell[1:])


def compute_conductances(setup, T2, T3, T_inf, nu_scale=1.0, bartz_scale=1.0, axial_scale=1.0):
    """G1, G2 and Gax at every station from the current temperatures: T2 sets the Bartz h, (T2, T3)
    set the wall k, and T_inf sets the coolant properties."""
    N = setup.N
    G1, G2, kc = np.empty(N), np.empty(N), np.empty(N)
    R_gas, R_half, cp, u = np.empty(N), np.empty(N), np.empty(N), np.empty(N)

    for i in range(N):
        fl = coolant_state(setup, i, T_inf[i], nu_scale)
        h1 = bartz_h(setup, i, T2[i], bartz_scale)
        net = wall_network(setup, i, T2[i], T3[i], h1, fl.h2)
        G1[i], G2[i], kc[i] = net.G1, net.G2, net.kc
        R_gas[i], R_half[i] = net.R_conv1, 0.5 * net.R_bw
        cp[i], u[i] = fl.cp, fl.u

    Gax = axial_scale * axial_conductance(setup, kc)
    return Conductances(G1, G2, Gax, kc, R_gas, R_half, cp, u)


# ------------------------------------------------------------------------------------------
# The tridiagonal system  K T = b
# ------------------------------------------------------------------------------------------
def assemble_system(cond, T_aw, T_inf):
    """(lower, diag, upper, rhs) of K T = b. Adiabatic ends: no axial term past either end."""
    G_left = np.concatenate(([0.0], cond.Gax))     # axial conductance to the station before
    G_right = np.concatenate((cond.Gax, [0.0]))    # axial conductance to the station after
    diag = cond.G1 + cond.G2 + G_left + G_right
    rhs = cond.G1 * T_aw + cond.G2 * T_inf
    return -cond.Gax, diag, -cond.Gax, rhs


def tridiagonal_solve(lower, diag, upper, rhs):
    """Thomas algorithm for a tridiagonal system. lower and upper have N-1 entries (K is symmetric
    here so they are equal). K is diagonally dominant, so no pivoting is needed."""
    n = len(diag)
    c = np.empty(n - 1)
    d = np.empty(n)
    c[0] = upper[0] / diag[0]
    d[0] = rhs[0] / diag[0]
    for i in range(1, n):
        denom = diag[i] - lower[i - 1] * c[i - 1]
        if i < n - 1:
            c[i] = upper[i] / denom
        d[i] = (rhs[i] - lower[i - 1] * d[i - 1]) / denom

    T = np.empty(n)
    T[-1] = d[-1]
    for i in range(n - 2, -1, -1):
        T[i] = d[i] - c[i] * T[i + 1]
    return T


def tridiagonal_matvec(lower, diag, upper, T):
    out = diag * T
    out[:-1] += upper * T[1:]
    out[1:] += lower * T[:-1]
    return out


# ------------------------------------------------------------------------------------------
# Coolant march
# ------------------------------------------------------------------------------------------
def march_coolant(setup, T_wall, G2):
    """Marches the coolant bulk temperature from the exit (index N-1, at T_inf_0) to the injector
    (index 0), using the heat into the coolant q = G2 (T_wall - T_inf) at each station.

    Returns (T_inf, q) with q the heat into the coolant per channel [W] at every station.
    """
    N = setup.N
    T_inf = np.empty(N)
    q = np.empty(N)
    T_inf[-1] = setup.T_inf_0
    for idx in range(N - 1, -1, -1):
        q[idx] = G2[idx] * (T_wall[idx] - T_inf[idx])
        if idx > 0:
            T_inf[idx - 1] = T_inf[idx] + q[idx] / (setup.mdot_chan[idx] * cp_ipa70(T_inf[idx]))
    return T_inf, q


# ------------------------------------------------------------------------------------------
# Re-expansion of the simplified network
# ------------------------------------------------------------------------------------------
def expand_network(setup, cond, T_wall, T_inf):
    """Goes back from the simplified network to the full resistance network.

    Heat through R1 and R2.25 is G1 (T_aw - T_w); heat through R2.75 into the coolant is
    G2 (T_w - T_inf). Returns (T2_hw, T3_cw, q_coolant), the two wall face temperatures and the
    heat into the coolant per channel [W].
    """
    q_gas = cond.G1 * (setup.T_aw - T_wall)
    q_cool = cond.G2 * (T_wall - T_inf)
    T2 = setup.T_aw - q_gas * cond.R_gas
    T3 = T_wall - q_cool * cond.R_half
    return T2, T3, q_cool


# ------------------------------------------------------------------------------------------
# Residuals
# ------------------------------------------------------------------------------------------
def wall_residual(cond, T_aw, T_inf, T_wall):
    """R1 = K T - b, the energy balance at every wall node [W]."""
    lower, diag, upper, rhs = assemble_system(cond, T_aw, T_inf)
    return tridiagonal_matvec(lower, diag, upper, T_wall) - rhs


def coolant_residual(setup, cond, T_wall, T_inf):
    """R2_i = T_inf,i-1 - T_inf,i - q_i/(mdot_i cp_i) for the N-1 marching steps [K]."""
    q = cond.G2 * (T_wall - T_inf)
    return T_inf[:-1] - T_inf[1:] - q[1:] / (setup.mdot_chan[1:] * cond.cp[1:])


def residual_norms(setup, cond, T_wall, T_inf):
    """(r1, r2): the Euclidean norms of R1 [W] and R2 [K]. Unscaled."""
    r1 = np.linalg.norm(wall_residual(cond, setup.T_aw, T_inf, T_wall))
    r2 = np.linalg.norm(coolant_residual(setup, cond, T_wall, T_inf))
    return float(r1), float(r2)


# ------------------------------------------------------------------------------------------
# The fixed point iteration
# ------------------------------------------------------------------------------------------
def solve_axial(setup, insulated, nu_scale=1.0, bartz_scale=1.0, max_iter=100, tol=1e-3,
                axial_scale=1.0):
    """Solves one uncertainty case with axial conduction. See the module docstring."""
    # ---- initialization: the axially insulated solution is the guess ----
    T2, T3, T_inf = insulated["T2"].copy(), insulated["T3"].copy(), insulated["T_inf"].copy()
    T_wall = 0.5 * (T2 + T3)
    cond = compute_conductances(setup, T2, T3, T_inf, nu_scale, bartz_scale, axial_scale)

    r1, r2 = residual_norms(setup, cond, T_wall, T_inf)
    history = {"r1": [r1], "r2": [r2]}
    converged = r1 < tol and r2 < tol

    # ---- update, until both residuals converge ----
    iterations = 0
    while not converged and iterations < max_iter:
        iterations += 1

        lower, diag, upper, rhs = assemble_system(cond, setup.T_aw, T_inf)
        T_wall = tridiagonal_solve(lower, diag, upper, rhs)               # 1. wall temperatures
        T_inf, _ = march_coolant(setup, T_wall, cond.G2)                  # 2. coolant march
        T2, T3, _ = expand_network(setup, cond, T_wall, T_inf)            # 3. wall face temperatures
        cond = compute_conductances(setup, T2, T3, T_inf,                 # 4. refresh properties
                                    nu_scale, bartz_scale, axial_scale)

        r1, r2 = residual_norms(setup, cond, T_wall, T_inf)               # 5. residuals
        history["r1"].append(r1)
        history["r2"].append(r2)
        converged = r1 < tol and r2 < tol

    if not converged:
        print(f"WARNING: axial conduction solve did NOT converge in {max_iter} iterations "
              f"(r1 = {r1:.3e} W, r2 = {r2:.3e} K, tolerance {tol:.1e})")

    # ---- re-expand the converged simplified network to the full one ----
    T2, T3, q = expand_network(setup, cond, T_wall, T_inf)

    history = {k: np.array(v) for k, v in history.items()}
    return assemble_result(setup, T2, T3, T_inf, q, cond.u, T_wall=T_wall, history=history,
                           converged=converged, iterations=iterations)