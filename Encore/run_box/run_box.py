# code for running thermals across the entire run box
#     python run_box/run_box.py        (from the Encore folder, or run it from anywhere)
# Uses the engine_contour.csv and channel_csvs/ that main.py last wrote, so run main.py first.
# The film cooling design, the thrust model and the injector sizing are main.py's (see run_box_funcs.py).
# The plots are saved in run_box/plots/ (and shown if main.SHOW_PLOTS):
#     run_box_performance.png     chamber pressure, total flow, sea-level thrust, overall and core O/F
#     run_box_safety_factor.png   minimum safety factor for the worst / nominal / best cases

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENCORE = os.path.dirname(HERE)
sys.path.insert(0, ENCORE)                     # main.py and the encore/ package live one folder up
sys.path.insert(0, HERE)                       # run_box_funcs.py, whatever the working folder
PLOT_DIR = os.path.join(HERE, "plots")

import numpy as np
from scipy.optimize import root
import matplotlib.pyplot as plt

import main
from main import ofratio, m_dot, chamber_pressure
from encore.contour_parser import parse_contour
from encore.engine_setup import build_setup
from encore.plotting import save_figure
from run_box_funcs import *

#Parameters

to_Pa = 6894.75729
# Check the Cd value in run_box_funcs!!
CASES_SF = ("worst", "nominal", "best")

# defien setup HERE
geo = parse_contour(main.CONTOUR_PATH)
At = geo["A_t"] # getting throat area of current engine
setup = build_setup(main.make_engine(main.run_cea()), geo)

# Calc the nominal mdots of each side (main.py's: all the fuel incl. the film, and the oxidizer)
md_f_nom = MD_F_NOM
md_ox_nom = MD_OX_NOM

# nom is tank set press
ox_tp_nom = calc_nom_ox_tp(chamber_pressure, md_ox_nom)
ox_tp_tol = 0.05 # +- x%

f_tp_nom = calc_nom_f_tp(chamber_pressure, md_f_nom, setup)
f_tp_tol = 0.05 # +- x%

resolution = 5

Pto_vals = np.linspace(ox_tp_nom*(1-ox_tp_tol), ox_tp_nom*(1+ox_tp_tol), resolution)
Ptf_vals = np.linspace(f_tp_nom*(1-f_tp_tol),  f_tp_nom*(1+f_tp_tol),  resolution)

# solving the system --------------------------------------------------------------------------------------------------

Pc_s, mdf_s, mdo_s = 2.0e6, 0.1, 0.3   # rough magnitudes
scales = np.array([Pc_s, mdf_s, mdo_s])

# The unknowns are solved as u = ln(value / scale), so Pc and both flows stay positive however far the
# root finder steps (it used to try a negative fuel flow and crash in get_dp_chans).
def residuals(u, Ptf, Pto):
    Pc, mdf, mdo = np.exp(u) * scales

    cstar = calc_cstar(Pc, mdf, mdo)

    pc1 = calc_pc1(mdf, mdo, cstar, At)
    pc2 = calc_pc2(Ptf, get_dp_chans(mdf, setup), get_dp_feed_f(mdf), get_dp_inj_f(mdf))
    pc3 = calc_pc3(Pto, get_dp_feed_ox(mdo), get_dp_inj_ox(mdo))

    # normalized so all residuals are O(1)
    return [(Pc - pc1)/Pc_s,
            (Pc - pc2)/Pc_s,
            (Pc - pc3)/Pc_s]

def solve_point(Ptf, Pto, u0):
    # CEA's c* is rounded table output, so the residuals cannot go to machine zero: accept the point
    # when every residual is below 1e-6 of the 2 MPa scale (2 Pa), whatever hybr reports.
    sol = root(residuals, u0, args=(Ptf, Pto), method='hybr')
    ok = np.allclose(residuals(sol.x, Ptf, Pto), 0, atol=1e-6)
    return sol.x, ok

u_nominal = np.log([chamber_pressure / Pc_s, md_f_nom / mdf_s, md_ox_nom / mdo_s])   # design point

# ---- design point check: the run box solved at the nominal tank pressures must give main.py's engine ----
def print_design_point():
    u, ok = solve_point(f_tp_nom, ox_tp_nom, u_nominal)
    Pc, mdf, mdo = np.exp(u) * scales
    perf = calc_performance(Pc, mdf, mdo)
    print(f"Design point (tank pressures fuel {f_tp_nom/to_Pa:.1f} psi, ox {ox_tp_nom/to_Pa:.1f} psi): "
          f"{'converged' if ok else 'NOT converged'}")
    print(f"  Pc {Pc/to_Pa:.2f} psi (design {chamber_pressure/to_Pa:.2f}), fuel {mdf:.4f} kg/s (design {md_f_nom:.4f}), "
          f"ox {mdo:.4f} kg/s (design {md_ox_nom:.4f})")
    print(f"  film {100*F_FILM:.2f} % of the fuel ({100*F_HOLES:.2f} % holes, {100*F_INJ:.2f} % injector), "
          f"core O/F {core_of(mdf, mdo):.3f}")
    print(f"  thrust: vacuum {perf['F_vac']:.1f} N, sea level {perf['F_sl']:.1f} N (Isp {perf['Isp_sl']:.1f} s)")
    print(f"  fuel side: channels {get_dp_chans(mdf, setup)/to_Pa:.1f} psi, feed {get_dp_feed_f(mdf)/to_Pa:.1f} psi, "
          f"injector {get_dp_inj_f(mdf)/to_Pa:.1f} psi ({100*get_dp_inj_f(mdf)/Pc:.1f} % stiffness)")

# ---------------- sweep ----------------
shape = (len(Pto_vals), len(Ptf_vals))        # rows = Pto (y), cols = Ptf (x)
Pc_grid  = np.full(shape, np.nan)
mdot_grid = np.full(shape, np.nan)
OF_grid  = np.full(shape, np.nan)
core_OF_grid = np.full(shape, np.nan)   # O/F of the core gas (film fuel left out)
thrust_grid = np.full(shape, np.nan)
sf_grids = {c: np.full(shape, np.nan) for c in CASES_SF}     # minimum safety factor per case

print_design_point()
u_row_start = u_nominal.copy()                # initial guess for first point (log of scaled values)
for i, Pto in enumerate(Pto_vals):
    u_guess = u_row_start.copy()
    for j, Ptf in enumerate(Ptf_vals):
        u, ok = solve_point(Ptf, Pto, u_guess)
        if not ok:                             # retry from the default guess
            u, ok = solve_point(Ptf, Pto, u_nominal)
        if ok:
            Pc, mdf, mdo = np.exp(u) * scales
            Pc_grid[i, j]     = Pc
            mdot_grid[i, j]   = mdf + mdo
            OF_grid[i, j]     = mdo / mdf
            core_OF_grid[i, j] = core_of(mdf, mdo)
            thrust_grid[i, j] = calc_thrust(Pc, mdf, mdo)    # sea-level thrust [N], film cooled
            sfs = calc_min_sf_cases(Pc, mdf, mdo, CASES_SF)    # min SF per case, every channel kind
            for c in CASES_SF:
                sf_grids[c][i, j] = sfs[c][0]
            print(f"  Ptf {Ptf/to_Pa:6.1f} psi, Pto {Pto/to_Pa:6.1f} psi: Pc {Pc/to_Pa:6.1f} psi, "
                  f"F_sl {thrust_grid[i, j]:6.0f} N, min SF " +
                  ", ".join(f"{c} {sfs[c][0]:.3f} (x = {sfs[c][1]*1e3:.0f} mm)" for c in CASES_SF))
            u_guess = u
            if j == 0:
                u_row_start = u
        else:
                print(f"No convergence at Ptf={Ptf/to_Pa:.1f} psi, Pto={Pto/to_Pa:.1f} psi")

# ---------------- plots ----------------
X, Y = np.meshgrid(Ptf_vals / to_Pa, Pto_vals / to_Pa)   # plot axes in psi
x_nom = f_tp_nom / to_Pa     # Ptf nominal [psi]
y_nom = ox_tp_nom / to_Pa    # Pto nominal [psi]


def draw_panel(fig, ax, Z, title, cmap):
    cf = ax.contourf(X, Y, Z, levels=20, cmap=cmap)
    ax.contour(X, Y, Z, levels=10, colors='k', linewidths=0.4, alpha=0.5)
    fig.colorbar(cf, ax=ax)
    ax.plot(x_nom, y_nom, marker='o', markersize=9, markerfacecolor='red',
            markeredgecolor='white', markeredgewidth=1.5, linestyle='none', label='Nominal')
    ax.set_title(title)
    ax.set_xlabel("Fuel tank pressure Ptf [psi]")
    ax.set_ylabel("Ox tank pressure Pto [psi]")
    ax.legend(loc='upper left')


# performance
fig_perf, axs = plt.subplots(2, 3, figsize=(18, 9), constrained_layout=True)
for ax, Z, title, cmap in [
    (axs[0, 0], Pc_grid / to_Pa, "Chamber pressure Pc [psi]", "viridis"),
    (axs[0, 1], mdot_grid,       "Total mass flow [kg/s]",    "plasma"),
    (axs[0, 2], thrust_grid,     "Sea-level thrust [N] (film cooled, eta_c* applied)", "OrRd"),
    (axs[1, 0], OF_grid,         "Overall O/F ratio (mdo/mdf, film fuel included)", "cividis"),
    (axs[1, 1], core_OF_grid,    "Core O/F ratio (mdo / fuel burned in the core)", "cividis"),
]:
    draw_panel(fig_perf, ax, Z, title, cmap)
axs[1, 2].axis("off")
fig_perf.suptitle("Run box: performance")

# safety factor, worst / nominal / best
fig_sf, axs = plt.subplots(1, 3, figsize=(18, 5.5), constrained_layout=True)
labels = {"worst": "Worst case (Bartz x1.3, Nu x0.9)", "nominal": "Nominal", "best": "Best case (Bartz x0.7, Nu x1.1)"}
for ax, c in zip(axs, CASES_SF):
    Z = sf_grids[c]
    draw_panel(fig_sf, ax, Z, f"{labels[c]}: min SF", "RdYlGn")
    # yield and the required safety factors (main.py SF_FALLBACK / SF_TARGET) where they fall in the box
    for level, style in ((1.0, ':'), (main.SF_FALLBACK, '--'), (main.SF_TARGET, '-')):
        if np.nanmin(Z) < level < np.nanmax(Z):
            cs = ax.contour(X, Y, Z, levels=[level], colors='k', linewidths=1.8, linestyles=style)
            ax.clabel(cs, fmt=f'SF {level}', fontsize=9)
fig_sf.suptitle("Run box: minimum safety factor (yield / von Mises, hot and cold wall, every channel kind)")

for name, fig in (("run_box_performance", fig_perf), ("run_box_safety_factor", fig_sf)):
    save_figure(fig, os.path.join(PLOT_DIR, f"{name}.png"))

if main.SHOW_PLOTS:
    plt.show()
else:
    plt.close("all")
