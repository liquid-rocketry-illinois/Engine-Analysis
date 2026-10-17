# code for running thermals across the entire run box 

import numpy as np 
from HeatTransferFunct import rho_ipa70, mu_ipa70, calc_velocity, channel_pressure_drop
from scipy.optimize import root
from main import ofratio, m_dot, chamber_pressure, inj_stiffness, eta_c_star, exit_pressure
from rocketcea.cea_obj_w_units import CEA_Obj
from contour_parser import parse_contour
import os
import matplotlib.pyplot as plt
from engine_setup import build_setup
import main

# start with allowable 

to_Pa = 6894.75729

# parameters to define 

# NOW NEED FUNCTIONS TO ACTUALLY CALCULATE THE CORRECT TANK PRESS FOR THIS ENGINE !!!!!!!!!!!!!!!!!!

ox_tp_nom = 675 * to_Pa
ox_tp_tol = 0.05 # +- x%

f_tp_nom = 650 * to_Pa
f_tp_tol = 0.05 # +- x%

resolution = 5

Pto_vals = np.linspace(ox_tp_nom*(1-ox_tp_tol), ox_tp_nom*(1+ox_tp_tol), resolution)
Ptf_vals = np.linspace(f_tp_nom*(1-f_tp_tol),  f_tp_nom*(1+f_tp_tol),  resolution)

# now define OF and chamber pressure as a function of ox tp and f tp

# start with OF 

# need the mass flow for both 

# set up 3 equations for mdot --------------------------------------------------------------------------------------------------

def calc_pc1(mdf, mdo, cstar, At):

    pc1 = ((mdo+mdf)*cstar) / At

    return pc1 

def calc_pc2(Ptf, dp_chan, dp_feed, dp_inj): # input fuel line dps

    pc2 = Ptf - (dp_chan + dp_feed + dp_inj)

    return pc2

def calc_pc3(Pto, dp_feed, dp_inj): # input ox line dps

    pc3 = Pto - (dp_feed + dp_inj)

    return pc3

def calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff):
    """
    design mdot
    design injector cd
    density of fuel or ox
    design chamber pressure 
    injector stiffness 

    area of injector at these parameters 
    """
    Ainj = (md_nom) / (Cd*(2*rho*(stiff*Pc_design))**0.5)

    return Ainj*Cd

def get_dp_feed_ox(md): # jsut a guess for now 

    # define these inside the function only [SI]
    rho = 1140
    A = 2.81 / 10000
    Dh = 2.81 / 10000
    f = 0.023 # FIX ME
    L = 0.5 # meter 

    dp = (md / (rho*A))**2 * (f) * ((rho*L) / (2*Dh))

    return dp

def get_dp_feed_f(md): # jsut a guess for now 

    # define these inside the function only [SI]
        rho = 786
        A = 2.81 / 10000
        Dh = 2.81 / 10000
        f = 0.023 # FIX ME
        L = 1 # meter 
    
        dp = (md / (rho*A))**2 * (f) * ((rho*L) / (2*Dh))
    
        return dp


def get_dp_inj_f(md):

    rho = 785
    md_nom = m_dot  / (1 + ofratio)
    Cd = 0.7 
    Pc_design = chamber_pressure
    stiff = inj_stiffness

    CdA = calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff)

    dp = (1/(2*rho)) * (md / CdA)**2

    return dp

def get_dp_inj_ox(md):

    rho = 1140
    md_nom = ofratio * m_dot / (1 + ofratio)
    Cd = 0.7 
    Pc_design = chamber_pressure
    stiff = inj_stiffness

    CdA = calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff)

    dp = (1/(2*rho)) * (md / CdA)**2

    return dp

def calc_cstar(Pc, mdf, mdo):

    rcea = CEA_Obj(oxName = 'LOX',fuelName = 'IPA70',cstar_units='m/s',pressure_units='Pa',temperature_units='K',sonic_velocity_units='m/s',specific_heat_units='kJ/kg-K')

    cstar = rcea.get_Cstar(Pc, (mdo/mdf))
    c_star_adjusted = eta_c_star * cstar

    return c_star_adjusted


# Claude dp in channels --------------------------------------------------------------------------------------------------

def _single_flow(mdot_total, setup, T_inf):
    """Cumulative drop [Pa] at every station for ONE total mass flow."""
    N = setup.N
    mdot_chan = mdot_total / setup.n_channels
    dp_cum = np.zeros(N)
    for idx in range(N - 1, 0, -1):
        rho = rho_ipa70(T_inf[idx])
        mu = mu_ipa70(T_inf[idx])
        u = calc_velocity(mdot_chan, rho, setup.a[idx], setup.h_c[idx])
        dp = channel_pressure_drop(rho, u, mu, setup.a[idx], setup.h_c[idx], setup.dx)
        dp_cum[idx - 1] = dp_cum[idx] + dp
    return dp_cum
 

def get_dp_chans(mdot_total, setup, T_inf=None, return_profile=False): # input total fuel mdot
    """Frictional pressure drop across the regen channels [Pa] at the given coolant mass flow."""
    N = setup.N
    if T_inf is None:
        T_inf = setup.T_inf_0
    T_inf = np.broadcast_to(np.asarray(T_inf, float), (N,))
 
    mdot_arr = np.asarray(mdot_total, float)
    if np.any(mdot_arr <= 0):
        raise ValueError("mdot_total must be positive")
 
    if mdot_arr.ndim == 0:
        profile = _single_flow(float(mdot_arr), setup, T_inf)
        dp = float(profile[0])
    else:
        profile = np.array([_single_flow(float(m), setup, T_inf) for m in mdot_arr])
        dp = profile[:, 0]
 
    return (dp, profile) if return_profile else dp


# solving the system --------------------------------------------------------------------------------------------------

Pc_s, mdf_s, mdo_s = 2.0e6, 0.1, 0.3   # rough magnitudes

At = parse_contour("engine_contour.csv")["A_t"]

here = os.path.dirname(os.path.abspath(__file__))
geo = parse_contour(os.path.join(here, main.contour_file_name))
setup = build_setup(main.Encore, geo)

def residuals(u, Ptf, Pto):
    Pc, mdf, mdo = u[0]*Pc_s, u[1]*mdf_s, u[2]*mdo_s

    cstar = calc_cstar(Pc, mdf, mdo)

    pc1 = calc_pc1(mdf, mdo, cstar, At)
    pc2 = calc_pc2(Ptf, get_dp_chans(mdf, setup), get_dp_feed_f(mdf), get_dp_inj_f(mdf))
    pc3 = calc_pc3(Pto, get_dp_feed_ox(mdo), get_dp_inj_ox(mdo))

    # normalized so all residuals are O(1)
    return [(Pc - pc1)/Pc_s,
            (Pc - pc2)/Pc_s,
            (Pc - pc3)/Pc_s]

u0 = [1.0, 1.0, 1.0]                      # initial guess in scaled units
#sol = root(residuals, u0, method='hybr')

Pc_s, mdf_s, mdo_s = 2.0e6, 0.1, 0.3  
scales = np.array([Pc_s, mdf_s, mdo_s])

'''
print(sol.success, sol.message)
print(f"Pc={Pc:.4g} Pa, mdf={mdf:.4g} kg/s, mdo={mdo:.4g} kg/s")
print("residuals:", residuals(sol.x))
'''

def solve_point(Ptf, Pto, u0):
    sol = root(residuals, u0, args=(Ptf, Pto), method='hybr')
    ok = sol.success and np.allclose(residuals(sol.x, Ptf, Pto), 0, atol=1e-8) and np.all(sol.x > 0)
    return sol.x, ok

# Ploting and using functions -----------------------------------------------------------------------------------------------------------------------------

# ---------------- sweep ----------------
shape = (len(Pto_vals), len(Ptf_vals))        # rows = Pto (y), cols = Ptf (x)
Pc_grid  = np.full(shape, np.nan)
mdot_grid = np.full(shape, np.nan)
OF_grid  = np.full(shape, np.nan)

u_row_start = np.array([1.0, 1.0, 1.0])       # initial guess for first point
for i, Pto in enumerate(Pto_vals):
    u_guess = u_row_start.copy()
    for j, Ptf in enumerate(Ptf_vals):
        u, ok = solve_point(Ptf, Pto, u_guess)
        if not ok:                             # retry from the default guess
            u, ok = solve_point(Ptf, Pto, np.array([1.0, 1.0, 1.0]))
        if ok:
            Pc, mdf, mdo = u * scales
            Pc_grid[i, j]   = Pc
            mdot_grid[i, j] = mdf + mdo
            OF_grid[i, j]   = mdo / mdf
            u_guess = u                        # warm start next point in the row
            if j == 0:
                u_row_start = u                # warm start next row
        else:
            print(f"No convergence at Ptf={Ptf/to_Pa:.1f} psi, Pto={Pto/to_Pa:.1f} psi")

# ---------------- plot ----------------
X, Y = np.meshgrid(Ptf_vals / to_Pa, Pto_vals / to_Pa)   # plot axes in psi

fig, axs = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)

x_nom = f_tp_nom / to_Pa     # Ptf nominal [psi]
y_nom = ox_tp_nom / to_Pa    # Pto nominal [psi]

panels = [
    (axs[0, 0], Pc_grid / to_Pa, "Chamber pressure Pc [psi]", "viridis"),
    (axs[0, 1], mdot_grid,       "Total mass flow [kg/s]",    "plasma"),
    (axs[1, 0], OF_grid,         "O/F ratio (mdo/mdf)",       "cividis"),
]
for ax, Z, title, cmap in panels:
    cf = ax.contourf(X, Y, Z, levels=20, cmap=cmap)
    ax.contour(X, Y, Z, levels=10, colors='k', linewidths=0.4, alpha=0.5)
    fig.colorbar(cf, ax=ax)

    # nominal operating point
    ax.plot(x_nom, y_nom, marker='o', markersize=9, markerfacecolor='red',
            markeredgecolor='white', markeredgewidth=1.5, linestyle='none',
            label='Nominal')

    ax.set_title(title)
    ax.set_xlabel("Fuel tank pressure Ptf [psi]")
    ax.set_ylabel("Ox tank pressure Pto [psi]")
    ax.legend(loc='upper left')

axs[1, 1].axis('off')        # blank for now
plt.show()