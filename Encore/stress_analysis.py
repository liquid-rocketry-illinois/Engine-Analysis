import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# CHANGE THIS to the name of the file that holds your stress functions (no .py)
from stress_funcs import *

"""
The purpose of this script is to plot (local yield strength) / (combined von Mises stress) against
axial position x for the hot inner wall (gas side, T2) and the cold wall (coolant side, T3), for the
worst, nominal and best thermal cases.

INPUTS
------
case_dir   : folder holding results_worst.csv, results_nominal.csv, results_best.csv
             (written by save_case_csvs in EncoreHeatTransfer.py, one row per station)
n_channels : number of channels around the circumference
t_closure  : closure thickness [m] - a variable defined in main.py

PER STATION (SI units)
----------------------
dp        = P_chan - p_gas                         (coolant minus local hot-gas static pressure)
s_bend    = calc_bending_stress(t_BW, a, dp)
s_therm   = calc_thermal_stress_inco(T)            T = T2 (hot wall) or T3 (cold wall)
s_axial   = calc_axial_stress(p_gas, pi r^2, r, t_BW, h_c, fin, n_channels, t_closure)
combined  = calc_combined_stress(s_bend, s_therm, s_axial, hw=True/False)
yield     = get_inco_yield(T)                      same T as the thermal stress
ratio     = yield / combined                       below 1.0 means yielding

ASSUMPTIONS
-----------
Fin height = channel height h_c
Wall thickness = t_BW at that station
The axial stress is the same for both walls (it does not depend on wall temperature)
"""

CASE_ORDER = ("worst", "nominal", "best")
NOMINAL_COLOR = "#1f4e79"
BOUND_COLOR = "gray"


def load_case(case_dir, name):
    path = os.path.join(case_dir, f"results_{name}.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found - run run_engine first (it writes the case csvs)")
    return pd.read_csv(path)

# THIS IS THE ACTUALLY IMPORTSNT FUCNTION - actually writeen by me ;)
def stress_ratios(df, n_channels, t_closure):
    """Yield / combined stress at every station, for the hot wall and the cold wall."""
    n = len(df)
    ratio_hot, ratio_cold = np.empty(n), np.empty(n)

    for i in range(n):
        r = df["r"][i]
        t_BW, a = df["t_BW"][i], df["a"][i]
        dp = df["P_chan"][i] - df["p_gas"][i]
        thw = df["T2"][i]
        tcw = df["T3"][i]

        ri = r
        ro = ri + t_BW

        #leave this 
        s_axial = calc_axial_stress(df["p_gas"][i], np.pi * r**2, r, t_BW,
                                    df["h_c"][i], df["fin_width"][i], n_channels, t_closure)

        s_bend_h, s_bend_c = calc_bending_stress_sharp(t_BW, a, dp, thw, tcw, num_cells=30) # correct signs, hot + and cold -
        radiali, hoopi, radialo, hoopo = calc_thermal_stress_inco_sharp(thw, tcw, ri, ro) # radial inner is zero, both hoop neg, radial inner outer neg
        # correct signs for all 

        #print(f"Inner Bending Stress: {s_bend_h / 6800} psi")
        #print(f"Inner Thermal Hoop: { hoopi / 6800} psi")
        #print('/n')
    
        #Arg #1: [stth, ..., ...]
        #Stress element hot/inner: 
        stth = hoopi # + s_bend_h # FIX THIS !!!!!
        srrh = radiali
        szzh = s_axial
        hot_lis = [srrh, stth, szzh]
    
        #Arg #2: [sttx, ..., ...]
        #Stress element cold/outer: 
        sttc = s_bend_c + hoopo
        srrc = radialo
        szzc = s_axial
        cold_lis = [srrc, sttc, szzc]

        hot_comb, cold_comb = calc_combined_stress(hot_lis, cold_lis)

        sy_hot = get_inco_yield(thw) #inner
        sy_cold = get_inco_yield(tcw) #outer 

        ratio_hot[i] = sy_hot / hot_comb  
        ratio_cold[i] = sy_cold / cold_comb

    return ratio_hot, ratio_cold


def plot_ratio(x, r, ratios, title):
    """One figure: the ratio for the worst, nominal and best cases, with the contour behind."""
    x_mm = x * 1e3
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(x_mm, ratios["worst"], lw=1.6, color=BOUND_COLOR, ls="-", label="Worst case")
    ax.plot(x_mm, ratios["best"], lw=1.6, color=BOUND_COLOR, ls="--", label="Best case")
    ax.plot(x_mm, ratios["nominal"], lw=2, color=NOMINAL_COLOR, label="Nominal")
    ax.axhline(1.0, color="red", ls="--", label="Yield (ratio = 1)")

    # contour behind on its own hidden axis, same trick as the heat transfer plots
    ax_r = ax.twinx()
    ax_r.plot(x_mm, r * 1e3, color="gray", lw=0.8, alpha=0.35, ls=":")
    ax_r.fill_between(x_mm, r * 1e3, 0, color="lightgray", alpha=0.08)
    ax_r.set_ylim(0, r.max() * 1e3 * 2)
    ax_r.set_yticks([])
    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)

    ax.set_xlabel("Axial position x [mm]")
    ax.set_ylabel("Yield strength / combined stress")
    ax.set_title(title)
    ax.set_ylim(bottom=0)
    ax.grid(True, lw=0.5, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def run_stress(n_channels, t_closure, case_dir=None, show=True):
    """Loads the three case csvs, computes the ratios and makes the two plots."""
    if case_dir is None:
        case_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "case_csvs")

    hot, cold = {}, {}
    for name in CASE_ORDER:
        df = load_case(case_dir, name)
        hot[name], cold[name] = stress_ratios(df, n_channels, t_closure)
        print(f"[{name:>7}]  min yield/stress  hot wall {hot[name].min():6.2f} "
              f"(x = {df['x'][int(np.argmin(hot[name]))]*1e3:6.1f} mm)   "
              f"cold wall {cold[name].min():6.2f} (x = {df['x'][int(np.argmin(cold[name]))]*1e3:6.1f} mm)")

    x, r = df["x"].to_numpy(), df["r"].to_numpy()   # same stations in every case
    plot_ratio(x, r, hot, "Hot wall (gas side, T2): yield strength / combined stress")
    plot_ratio(x, r, cold, "Cold wall (coolant side, T3): yield strength / combined stress")

    if show:
        plt.show()
    return hot, cold # use to find max stresses max([abs(max(hot[nominal])), abs(min(hot[nominal]))])

'''
if __name__ == "__main__":
    # standalone: set these to match main.py
    run_stress(n_channels=100, t_closure=1.0 / 1000)
'''

