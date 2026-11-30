#!/usr/bin/env python3
"""
Assuming thin slab of closure is taking all of the heat from the chamber, using bartz

Casing heating with a finite-thickness slab model (Robin boundary on the hot face,
insulated back face).

Euler based iterative solver with checks for stability over N nodes through casing wall
Returns graph of high and low temp over time as well as matrix of all temps over time
"""
import numpy as np
import matplotlib.pyplot as plt
from rocketcea.cea_obj_w_units import CEA_Obj
from rocketcea.cea_obj import add_new_fuel

# =========================== INPUTS ===========================
p_c = 220            # chamber pressure [psi]
r_of = 1.0           # O/F
Dt_in, De_in = 1.399, 2.4        # throat, exit diameter [in]
D_casing_in = 5.0                # closure / casing inner diameter [in]
t_liner_in = 1.0                 # ablative liner thickness [in] (sets the 3 in gas diameter)
t_casing_in = 0.25               # casing wall thickness [in]
rc_in = 1.5 * (Dt_in / 2)        # throat radius of curvature (for a rao nozzle) [in]

T_init = 293.0       # initial temperature [K]
t_end, dt = 10.0, 0.01           # [s]
N = 21               # nodes through the casing wall

k_steel, rho_steel, cp_steel = 14.9, 8000.0, 500.0     # 304 SS: W/m*K, kg/m^3, J/kg*K
# ==============================================================

IN = 0.0254
PSI = 6894.757
p_c = p_c*PSI
Dt = Dt_in * IN
De = De_in * IN

# ---------------- CEA ----------------
card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=62.4
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=37.6
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)
cea = CEA_Obj(oxName='LOX', fuelName='IPA70',cstar_units='m/s',
               pressure_units='Pa', temperature_units='K',
               sonic_velocity_units='m/s', specific_heat_units='J/kg-K',viscosity_units='poise')   # default units: psia, degR, ft/s, BTU/lbm-R, millipoise

At = np.pi * (Dt/2)**2
Ae = np.pi * (De/2)**2
eps = Ae / At
Tc = cea.get_Tcomb(Pc=p_c, MR=r_of)                               # K
cstar = cea.get_Cstar(Pc=p_c, MR=r_of)                            # m/s
Cp_gas, visc_mp, k_g, Pr = cea.get_Chamber_Transport(Pc=p_c, MR=r_of, eps=eps)
mu = visc_mp * 0.1                                                 # poise to Pa-s
gamma = cea.get_Chamber_MolWt_gamma(Pc=p_c, MR=r_of, eps=eps)[1]


D_gas = (D_casing_in - 2 * t_liner_in)*IN                          # 3 in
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
#https://www.epj-conferences.org/articles/epjconf/pdf/2017/28/epjconf_avtfg2017_00030.pdf 
#shows that adiabatic wall temp is lower than Tstag bc of boundary layers
r_rec = Pr ** (1 / 3)
T_aw = Tc * (1 + r_rec * (gamma - 1) / 2 * M ** 2) / (1 + (gamma - 1) / 2 * M ** 2)


def h_bartz(T_hw, T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A):
    sigma = 1 / ((0.5 * (T_hw / T_s) * (1 + ((gamma - 1) / 2) * M ** 2) + 0.5) ** 0.68
                 * (1 + ((gamma - 1) / 2) * M ** 2) ** 0.12)
    return ((0.026 / D_star ** 0.2) * ((mu ** 0.2 * cp) / Pr ** 0.6) * (P_c / c_star) ** 0.8
            * (D_star / rad) ** 0.1) * (A_star / A) ** 0.9 * sigma


def h_gas(T_hw):
    return h_bartz(T_hw, Tc, gamma, M, Dt, mu, Cp_gas, Pr, p_c, cstar, rc_in * IN, At, A_chamber)


# ---------------- finite slab, Robin BC on hot face ----------------
L = t_casing_in * IN                  # wall thickness [m]
dx = L / (N - 1)                      # node spacing [m]
alpha = k_steel / (rho_steel * cp_steel)
Fo = alpha * dt / dx ** 2             # Fourier number of each node
steps = int(round(t_end / dt))

T = np.full((steps + 1, N), T_init)   # T[n, i]: time step n, node i (i=0 hot face, i=N-1 back face) prepopulate to T_init
h_hist = np.zeros(steps)
q_hist = np.zeros(steps)
stab_max = 0.0

for n in range(steps):
    Told = T[n]                       # Temp vector at timestep n
    h = h_gas(Told[0])                # Bartz h from the current hot-face temperature
    Bi_dx = h * dx / k_steel          # cell Biot number (NOT the whole-wall Biot number)
    '''
    Since solver is a weighted average, we need non-negative weights on each term (Ti, Ti-1 and T1+1) 
    to make sure new value is between the old values

    '''

    stab = 2 * Fo * (1 + Bi_dx)
    stab_max = max(stab_max, stab)
    if stab > 1:
        raise RuntimeError(f"Unstable: 2*Fo*(1+Bi_dx) = {stab:.2f} > 1. Reduce N or dt.")

    Tn = Told.copy()

    '''dT/dt = alpha*d2T/dx2
    T(n+1)-T(n)/dt = alpha*(T(i-1)-2*T(i)+T(i+1))/dx2
    Fo = alpha*dt/dx2
    T(n+1) {next time step} = T(n) {current time step} + Fo*(T(i-1)-2*T(i)+T(i+1))'''
    
    Tn[1:-1] = Told[1:-1] + Fo * (Told[:-2] - 2 * Told[1:-1] + Told[2:])                     # interior

    '''No neighbors to calculate, must use boundary conditions
    T(-1) = hypothetical node before the wall st heat transfer into the wall equals convection h
    dT/dx at T(0) = (T(1) - T(-1))/2*dx
    -k* dT/dx at T(0) = h*(Taw-T(0))    Energy balance, convert convection into conduction
    Solve for T(-1) = T(1) + 2*dx*h/k *(Taw-T(0))
    substitute Bi = h*dx/k
    substitute T(-1) into previous interior model
    T{next time step at wall} = T{current time step at wall (aka T(0))} + Fo*([T(1) + 2*Bi*(Taw-T(0))]-2*T(0)+T(1))
    Simplify: T(n+1) = T(0) + 2*Fo*(T(1)-T(0)) + 2*Fo*Bi*(Taw-T(0))    
    '''
    Tn[0] = Told[0] + 2 * Fo * (Told[1] - Told[0]) + 2 * Fo * Bi_dx * (T_aw - Told[0])       # Robin (gas)

    '''Similar method but insulating therefor hypothetical node mirrors node (no dT no heat transfer)
    T(N+1)-T(N-1)/2*dx = 0    
    T(N+1) = T(N-1)
    substitute into interior model
    T{next time step at N} = T(n) {current time step at N} + Fo*(T(i-1)-2*T(i)+T(i-1))
    '''
    Tn[-1] = Told[-1] + 2 * Fo * (Told[-2] - Told[-1])                                        # insulated
    T[n + 1] = Tn                                                                             # update T with new temps
    h_hist[n] = h
    q_hist[n] = h * (T_aw - Told[0])                                                          # Newtons law of cooling

print(stab_max)
t = np.arange(steps + 1) * dt
x = np.linspace(0, L, N)

# CSV: first column is time, then one column per node (header gives node depth from the ID)
header = "time_s," + ",".join(f"T_node{i}_{xi*1e3:.3f}mm" for i, xi in enumerate(x))
np.savetxt("casing_temps.csv", np.column_stack((t, T)), delimiter=",", header=header, comments="")


# ---------------- plots ----------------
fig,ax = plt.subplots(1,3)

ax[0].plot(t, T[:, 0], label="casing ID (hot face)")
ax[0].plot(t, T[:, N // 2], label="mid-wall")
ax[0].plot(t, T[:, -1], label="casing OD (insulated)")
ax[0].set_xlabel("time [s]")
ax[0].set_ylabel("temperature [K]")
ax[0].set_title("Casing temperatures vs time")
ax[0].legend()

ax[1].plot(t[1:],q_hist)
ax[1].set_xlabel("time [s]")
ax[1].set_ylabel("Heat flux [W/m^2]")
ax[1].set_title("Heat Flux vs time")

ax[2].plot(t[1:],h_hist)
ax[2].set_xlabel("time [s]")
ax[2].set_ylabel("Heat Transfer Coeff [W/m^2 K]")
ax[2].set_title("HTC vs time")



plt.show()