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
from run_box_funcs import *
from run_box_funcs import calc_nom_ox_tp

#Parameters

to_Pa = 6894.75729
# Check the Cd value in run_box_funcs!!

# defien setup HERE
At = parse_contour("engine_contour.csv")["A_t"] # getting throat area of current engine 
here = os.path.dirname(os.path.abspath(__file__))
geo = parse_contour(os.path.join(here, main.contour_file_name))
setup = build_setup(main.Encore, geo)

# Calc the nominal mdots of each side 
md_f_nom = m_dot / (1 + ofratio)
md_ox_nom = ofratio * m_dot / (1 + ofratio)

# nom is tank set press 
ox_tp_nom = calc_nom_ox_tp(chamber_pressure, md_ox_nom)
ox_tp_tol = 0.05 # +- x%

f_tp_nom = calc_nom_f_tp(chamber_pressure, md_f_nom, setup)
f_tp_tol = 0.05 # +- x%

resolution = 5

Pto_vals = np.linspace(ox_tp_nom*(1-ox_tp_tol), ox_tp_nom*(1+ox_tp_tol), resolution)
Ptf_vals = np.linspace(f_tp_nom*(1-f_tp_tol),  f_tp_nom*(1+f_tp_tol),  resolution)

# now define OF and chamber pressure as a function of ox tp and f tp

# start with OF 

# need the mass flow for both 

# solving the system --------------------------------------------------------------------------------------------------

Pc_s, mdf_s, mdo_s = 2.0e6, 0.1, 0.3   # rough magnitudes

u0 = [1.0, 1.0, 1.0]                      # initial guess in scaled units
#sol = root(residuals, u0, method='hybr')

Pc_s, mdf_s, mdo_s = 2.0e6, 0.1, 0.3  
scales = np.array([Pc_s, mdf_s, mdo_s])

'''
print(sol.success, sol.message)
print(f"Pc={Pc:.4g} Pa, mdf={mdf:.4g} kg/s, mdo={mdo:.4g} kg/s")
print("residuals:", residuals(sol.x))
'''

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
thrust_grid = np.full(shape, np.nan)  

u_row_start = np.array([1.0, 1.0, 1.0])       # initial guess for first point
for i, Pto in enumerate(Pto_vals):
    u_guess = u_row_start.copy()
    for j, Ptf in enumerate(Ptf_vals):
        u, ok = solve_point(Ptf, Pto, u_guess)
        if not ok:                             # retry from the default guess
            u, ok = solve_point(Ptf, Pto, np.array([1.0, 1.0, 1.0]))
        if ok:
            Pc, mdf, mdo = u * scales
            mdot = mdf + mdo
            OF = mdo / mdf
            Pc_grid[i, j]     = Pc
            mdot_grid[i, j]   = mdot
            OF_grid[i, j]     = OF
            thrust_grid[i, j] = calc_thrust(Pc, OF, mdot)    # Pc in Pa, as your function expects
            u_guess = u
            if j == 0:
                u_row_start = u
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
    (axs[1, 1], thrust_grid,     "Thrust [N]",                "OrRd"),
]

for ax, Z, title, cmap in panels:
    cf = ax.contourf(X, Y, Z, levels=20, cmap=cmap)
    ax.contour(X, Y, Z, levels=10, colors='k', linewidths=0.4, alpha=0.5)
    fig.colorbar(cf, ax=ax)

    ax.plot(x_nom, y_nom, marker='o', markersize=9, markerfacecolor='red',
            markeredgecolor='white', markeredgewidth=1.5, linestyle='none',
            label='Nominal')

    ax.set_title(title)
    ax.set_xlabel("Fuel tank pressure Ptf [psi]")
    ax.set_ylabel("Ox tank pressure Pto [psi]")
    ax.legend(loc='upper left')

plt.show()