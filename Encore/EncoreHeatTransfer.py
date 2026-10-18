import numpy as np
import os
import sys
from contour_parser import parse_contour
from channel_dims import load_profile
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from HeatTransferFunct import *
from engine_setup import build_setup, assemble_result
from thermal_network import solve_station_insulated
from axial_conduction import solve_axial
import pandas as pd

"""
The purpose of this script is to analyze the heat transfer of our regeneratively cooled engine, Encore

Two solvers are available, and run_engine runs both:
    solve_insulated : every station on its own, no axial conduction in the wall. The coolant is marched
                      from the exit to the injector. This is the fast baseline and the initial guess.
    solve_axial     : axial conduction in the wall, the tridiagonal wall solve coupled to the coolant
                      march by a fixed point iteration (see axial_conduction.py).
Set axial_conduction = False on the Engine to run only the insulated baseline.

The analysis is run THREE times to bracket the uncertainty in the two correlations:
    - Bartz (hot-gas side) heat transfer coefficient: +-30 %
    - Coolant-side Nusselt number:                    +-10 %
    nominal : both correlations as-is
    worst   : hotter wall  -> Bartz h scaled UP,   coolant Nu scaled DOWN
    best    : cooler wall  -> Bartz h scaled DOWN, coolant Nu scaled UP
Edit CASES below to change the scale factors.

INPUTS
----------
        n_channels: number of regen channels in an axial cross-section
        c_star: characteristic velocity of the propellant combination
        t_BW: thickness of the bottom wall [m] - a constant, or the path to a channel_dimensions csv
              (x, value) so it varies along the axis
        P0: stagnation pressure [Pa]
        T0: stagnation temperature [K]
        contour_file_name: the name of the csv file containing the contour of the engine
        fin_width: fin width [m] - a constant, or a csv path (varies along the axis)
        h_c: channel height [m] - a constant, or a csv path (varies along the axis)
        gamma: ratio of specific heats
        R: specific gas constant [J/kg-K]
        M: mass fractions of: CO, CO2, H20, O, OH, O2, in that order
        T_inf_0: initial temperature of the coolant fluid [K]
        min_wall_thickness: optional [m]; run_engine raises an error if t_BW drops below it anywhere
        axial_conduction: True to solve with axial conduction, False for the insulated baseline only
        axial_max_iter: iteration cap of the axial conduction fixed point iteration
        axial_tol: convergence tolerance, applied to BOTH residual norms r1 [W] and r2 [K]

        NOTE: the channel width is not an input. It is derived at every station from the
        circumference: n_channels*(a + fin_width) = 2*pi*(r + t_BW).

        NOTE: the coolant's starting (inlet) pressure is no longer a required input - it is
        calculated in run_engine() as chamber_pressure*1.2 + the channel's own frictional
        pressure loss, so the fluid always arrives at the injector end with a 20% margin over
        chamber pressure.

OUTPUTS
-------
    T2, T3, T_inf  (for each of the three cases)
    with axial conduction also T_wall (mid-wall) and the residual history of the iteration

ASSUMPTIONS
-----------
The csv file is a CONSTANT DX file showing radius vs x as defined by the contour_parser file

"""
# ---------------------------------------------------------------------------------------------
# Uncertainty cases: multipliers applied to the coolant-side Nusselt number and the Bartz h.
# Worst case for the wall = MORE heat in from the gas (Bartz up) and LESS heat out to the coolant
# (Nu down). Best case is the mirror image.
# ---------------------------------------------------------------------------------------------
NU_UNCERTAINTY = 0.10
BARTZ_UNCERTAINTY = 0.30
CASES = {
    "worst":   {"nu_scale": 1 - NU_UNCERTAINTY, "bartz_scale": 1 + BARTZ_UNCERTAINTY},
    "nominal": {"nu_scale": 1.0,                "bartz_scale": 1.0},
    "best":    {"nu_scale": 1 + NU_UNCERTAINTY, "bartz_scale": 1 - BARTZ_UNCERTAINTY},
}
CASE_ORDER = ("worst", "nominal", "best")

NOMINAL_COLOR = "#1f4e79"
BOUND_COLOR = "gray"


class Engine:
    def __init__(self, n_channels, c_star, t_BW, P0, T0, contour_file_name,
             fin_width, h_c, gamma, R, M, T_inf_0, OF, coolant, mdot_true, inj_stiffness=0.20,
             min_wall_thickness=None, mdot_drops=None,
             axial_conduction=True, axial_max_iter=100, axial_tol=1e-3):
        self.n_channels = n_channels            # number of channels
        self.c_star = c_star
        self.t_BW = t_BW                        # m or csv path - bottom wall thickness
        self.P0 = P0                            # Pa - chamber/stagnation pressure
        self.T0 = T0                            # K - chamber/stagnation temperature
        self.contour_file_name = contour_file_name
        self.fin_width = fin_width              # m or csv path - fin width per DFM or structural requirements
        self.h_c = h_c                          # m or csv path - channel height (AKA b)
        self.gamma = gamma
        self.R = R                              # J/kg K - specific gas constant for our molecular weights
        self.M = M                              # Mass fractions of: CO, CO2, H20, O, OH, O2, in that order
        self.T_inf_0 = T_inf_0                  # K - initial temperature of the coolant fluid
        self.OF = OF                            # OF - ox to fuel ratio by mass - make sure it is up to date with the CEA
        self.coolant = coolant                  # The coolant fluid that is run thru the channels (str) ex:"IPA"
        self.inj_stiffness = inj_stiffness      # required injector dP as a fraction of P0 (0.15-0.25 typical)
        self.min_wall_thickness = min_wall_thickness  # m - hard floor on t_BW, None to skip
        self.mdot_drops = mdot_drops if mdot_drops is not None else [] #mdot_drops: optional list of (x [m], drop [kg/s per channel]) - at the station nearest each x,the coolant flow in every channel is reduced by `drop`
        self.axial_conduction = axial_conduction  # True: solve with axial conduction in the wall, False: insulated baseline only
        self.axial_max_iter = axial_max_iter    # iteration cap for the axial conduction solve
        self.axial_tol = axial_tol              # convergence tolerance on both residual norms, r1 [W] and r2 [K]
        self.mdot_true = mdot_true

    def channel_profiles(self, x):
        """t_BW, fin_width and h_c [m] at every station x, whether they were given as constants or csvs."""
        return {"t_BW": load_profile(self.t_BW, x, "t_BW"),
                "fin_width": load_profile(self.fin_width, x, "fin_width"),
                "h_c": load_profile(self.h_c, x, "h_c")}

##Claude CSV overlay
def overlay_contour_on_axes(axes, x, A):
    r = np.sqrt(A / np.pi)
    r_max = r.max()
    for ax in np.ravel(axes):
        ax_r = ax.twinx()
        ax_r.plot(x, r, color="gray", linewidth=0.8, alpha=0.35, linestyle=":")
        ax_r.fill_between(x, r, 0, color="lightgray", alpha=0.08)
        ax_r.set_ylim(0, r_max * 2)
        ax_r.set_yticks([])
        ax_r.spines["right"].set_visible(False)


def run_graphs(cases, x, p_gas, A=None, T_sat=None, OF=None, mdot=None, n_channels=None, h_c=None):
    """Plot temperature, heat, pressure and velocity profiles on a 3x3 grid.

    cases : dict with keys "worst", "nominal", "best"; each a dict of arrays
            (T1, T2, T3, T_inf, Q_fluid, P_chan, u_fluid). Nominal is drawn dark blue,
            worst and best are drawn grey.
    """
    psi = 6894.76

    def arrays(c):
        return {
            "T1": c["T1"], "T2": c["T2"], "T3": c["T3"], "T_inf": c["T_inf"],
            "Q": c["Q_fluid"],
            "dP": (c["P_chan"] - p_gas) / psi,
            "P_chan": c["P_chan"] / psi,
            "u": c["u_fluid"],
            "p_gas": p_gas / psi,
        }

    plot_data = {name: arrays(c) for name, c in cases.items()}

    series = [
        ("T1", "T1 - hot gas", "Temperature [K]"),
        ("T2", "T2 - wall (gas side)", "Temperature [K]"),
        ("T3", "T3 - wall (coolant side)", "Temperature [K]"),
        ("T_inf", "T_inf - coolant bulk", "Temperature [K]"),
        ("Q", "Heat flux to fluid", "q [MW/m²]"),
        ("dP", "Channel - chamber pressure diff", "ΔP [psi]"),
        ("P_chan", "Channel pressure", "P [psi]"),
        ("u", "Coolant velocity", "u [m/s]"),
        ("p_gas", "Chamber (hot-gas) pressure", "P [psi]"),
    ]

    print("\n")
    print("Max Temp Values:")
    for name in ("worst", "nominal", "best"):
        c = cases[name]
        print(f"  [{name:>7}]  T2 wall (gas) {np.max(c['T2']):7.1f} K   "
              f"T3 wall (fluid) {np.max(c['T3']):7.1f} K   T_inf coolant {np.max(c['T_inf']):7.1f} K")

    material_limit_K = 925

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)

    for ax, (key, title, ylabel) in zip(axes.flat, series):
        # grey bounds first so the nominal line sits on top of them
        ax.plot(x, plot_data["worst"][key], linewidth=1.6, color=BOUND_COLOR, linestyle="-")
        ax.plot(x, plot_data["best"][key], linewidth=1.6, color=BOUND_COLOR, linestyle="--")
        ax.plot(x, plot_data["nominal"][key], linewidth=2, color=NOMINAL_COLOR)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, linewidth=0.5, alpha=0.3)

    line_limit = axes.flat[1].axhline(material_limit_K, color="red", linestyle="--", label="Material limit (925 K)")
    axes.flat[2].axhline(material_limit_K, color="red", linestyle="--")
    handles = [
        plt.Line2D([], [], color=NOMINAL_COLOR, linewidth=2, label="Nominal"),
        plt.Line2D([], [], color=BOUND_COLOR, linewidth=1.6, linestyle="-", label="Worst case"),
        plt.Line2D([], [], color=BOUND_COLOR, linewidth=1.6, linestyle="--", label="Best case"),
        line_limit,
    ]
    if T_sat is not None:
        line_boil = axes.flat[3].plot(x, T_sat, color="orange", linestyle="--", label="Coolant saturation temp (local pressure)")[0]
        axes.flat[2].plot(x, T_sat, color="orange", linestyle="--")
        handles.append(line_boil)

    if A is not None:
        overlay_contour_on_axes(axes, x, A)

    for ax in axes[-1, :]:
        ax.set_xlabel("x [m]")

    info_bits = []
    if OF is not None:
        info_bits.append(f"O/F = {OF:.2f}")
    if mdot is not None:
        info_bits.append(f"ṁ = {mdot:.3f} kg/s")
    if n_channels is not None:
        info_bits.append(f"n_channels = {n_channels}")
    if h_c is not None:
        h_mm = np.asarray(h_c) * 1000
        info_bits.append(f"h_c = {h_mm.min():.2f} mm" if np.ptp(h_mm) < 1e-9
                         else f"h_c = {h_mm.min():.2f}-{h_mm.max():.2f} mm")
    w, b = CASES["worst"], CASES["best"]
    info_bits.append(f"worst: Nu x{w['nu_scale']:.2f}, Bartz x{w['bartz_scale']:.2f}  |  "
                     f"best: Nu x{b['nu_scale']:.2f}, Bartz x{b['bartz_scale']:.2f}")
    subtitle = "   |   ".join(info_bits)

    title = "Engine Thermal, Pressure, and Velocity Profiles Along Contour"
    if subtitle:
        title += f"\n{subtitle}"
    fig.suptitle(title)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout()
    plt.show()


def plot_convergence(cases, tol=None, save_path=None):
    """Convergence of the axial conduction iteration: the two residual norms against iteration.

    cases : dict with keys "worst", "nominal", "best"; each a result dict from solve_axial (its
            "history" holds r1 and r2, index 0 being the axially insulated guess).
    tol   : tolerance, drawn as a dashed line on both panels
    The residuals are unscaled, so they sit on two panels: r1 is in W, r2 is in K.
    Returns the figure; the caller shows it (run_graphs does the plt.show()).
    """
    styles = {"worst": (BOUND_COLOR, "-", 1.6, "Worst case"),
              "best": (BOUND_COLOR, "--", 1.6, "Best case"),
              "nominal": (NOMINAL_COLOR, "-", 2.0, "Nominal")}   # nominal last so it sits on top
    panels = (("r1", "r1 = ||K T - b||   [W]", "R1: energy balance at the wall nodes"),
              ("r2", "r2 = ||R2||   [K]", "R2: coolant march"))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for ax, (key, ylabel, title) in zip(axes, panels):
        for name in ("worst", "best", "nominal"):
            if name not in cases:
                continue
            color, ls, lw, label = styles[name]
            r = np.maximum(cases[name]["history"][key], 1e-16)   # an exact zero cannot go on a log axis
            ax.semilogy(np.arange(len(r)), r, color=color, linestyle=ls, linewidth=lw,
                        marker="o", markersize=3, label=label)
        if tol is not None:
            ax.axhline(tol, color="red", linestyle=":", linewidth=1.2, label=f"Tolerance ({tol:g})")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", linewidth=0.5, alpha=0.3)
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Iteration (0 = axially insulated solution)")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Axial conduction solve: residual convergence")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def solve_insulated(setup, nu_scale=1.0, bartz_scale=1.0):
    """The axially insulated solve for ONE (nu_scale, bartz_scale) pair: every station on its own,
    with the coolant marched from the exit back to the injector. Returns the result dict."""
    N = setup.N
    T2, T3 = np.empty(N), np.empty(N) # new empty array
    T_inf = np.full(N, setup.T_inf_0, dtype=float)
    Q_chan, u_fluid = np.empty(N), np.empty(N)

    for idx in range(N - 1, -1, -1):
        sol = solve_station_insulated(setup, idx, T_inf[idx], nu_scale, bartz_scale)
        T2[idx], T3[idx] = sol.T2, sol.T3
        Q_chan[idx], u_fluid[idx] = sol.Q_fluid, sol.u_fluid
        if idx > 0:   # the coolant leaving this station is what the next one (towards the injector) sees
            T_inf[idx - 1] = T_inf[idx] + sol.Q_fluid / (setup.mdot_chan[idx] * sol.cp_fluid)

    return assemble_result(setup, T2, T3, T_inf, Q_chan, u_fluid)


def solve_all_cases(setup, solver, **kwargs):
    """Runs `solver(setup, nu_scale=..., bartz_scale=..., **kwargs)` for worst, nominal and best."""
    return {name: solver(setup, nu_scale=CASES[name]["nu_scale"], bartz_scale=CASES[name]["bartz_scale"],
                         **kwargs) for name in CASE_ORDER}


def print_results(results, setup, engine, title):
    """Power to the coolant and the coolant pressures for each case."""
    psi = 6894.76
    print(f"\n==================== {title} ====================")
    for name in CASE_ORDER:
        r_ = results[name]
        s = CASES[name]
        print(f"\n--- {name.upper()} case (Nu x{s['nu_scale']:.2f}, Bartz x{s['bartz_scale']:.2f}) ---")
        print(f"Power to Fluid =     {r_['fluid_power']/1e6:.4f} MW")
        print(f"Pct power to fluid = {100*r_['fluid_power']/setup.output_power:.4f} %") # FIX ME !!
        print(f"Required Coolant Starting Pressure:   {r_['starting_fluid_pressure']/psi:.2f} psi  "
              f"(= chamber P + {100*engine.inj_stiffness:.0f}% injector dP + channel pressure loss)")
        print(f"Total Pressure Drop In Each Channel:  {r_['channel_pressure_loss']/psi:.2f} psi")
        if "history" in r_:
            h = r_["history"]
            status = "converged" if r_["converged"] else "NOT converged"
            print(f"Axial conduction: {status} in {r_['iterations']} iterations "
                  f"(r1 = {h['r1'][-1]:.3e} W, r2 = {h['r2'][-1]:.3e} K)")


def print_axial_effect(insulated, axial):
    """How much axial conduction moved the peak wall temperatures."""
    print("\n--- Effect of axial conduction (axial minus insulated, peak over the engine) ---")
    for name in CASE_ORDER:
        d2 = np.max(axial[name]["T2"]) - np.max(insulated[name]["T2"])
        d3 = np.max(axial[name]["T3"]) - np.max(insulated[name]["T3"])
        dq = np.max(np.abs(axial[name]["Q_fluid"] - insulated[name]["Q_fluid"]))
        print(f"  [{name:>7}]  peak T2 {d2:+7.2f} K   peak T3 {d3:+7.2f} K   "
              f"max change in heat flux to fluid {dq:6.3f} MW/m^2")


def run_engine(engine):
    #Parsing the given contour and turning it into A(x)
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, engine.contour_file_name)
    chamber_geo = parse_contour(path)

    # everything that is computed once: per-station geometry, gas state, coolant flow
    setup = build_setup(engine, chamber_geo)
    x = setup.x

    # ---- axially insulated baseline, once per uncertainty case (also the initial guess below) ----
    insulated = solve_all_cases(setup, solve_insulated)

    # ---- axial conduction, once per uncertainty case ----
    results = insulated
    if engine.axial_conduction:
        results = {name: solve_axial(setup, insulated[name], nu_scale=CASES[name]["nu_scale"],
                                     bartz_scale=CASES[name]["bartz_scale"],
                                     max_iter=engine.axial_max_iter, tol=engine.axial_tol)
                   for name in CASE_ORDER}

    psi = 6894.76
    print(f"Chamber Pressure:  {engine.P0/psi:.2f} psi")
    print(f"Total power =      {setup.output_power/1e6:.4f} MW")
    if engine.axial_conduction:
        print_results(insulated, setup, engine, "AXIALLY INSULATED (baseline)")
        print_results(results, setup, engine, "WITH AXIAL CONDUCTION")
        print_axial_effect(insulated, results)
    else:
        print_results(results, setup, engine, "AXIALLY INSULATED")

    # --- Check: coolant-side wall vs. coolant boiling point (after P_chan is shifted to real values) ---
    # Channel pressure does not depend on the heat transfer coefficients, so T_sat is the same for all cases.
    T_sat = np.array([T_sat_coolant(p) for p in results["nominal"]["P_chan"]])
    for name in CASE_ORDER:
        T3_c, Tinf_c = results[name]["T3"], results[name]["T_inf"]
        boiling = T3_c > T_sat
        if boiling.any():
            xs = x[boiling]
            print(f"WARNING [{name}]: T3 above coolant saturation temp at {boiling.sum()} of {len(x)} stations "
                  f"(x = {xs.min()*1000:.1f} to {xs.max()*1000:.1f} mm; worst by {np.max(T3_c - T_sat):.0f} K)")
        if (Tinf_c > T_sat).any():
            print(f"WARNING [{name}]: coolant BULK temperature exceeds saturation - bulk boiling in the channels.")

    #save this shiz
    save_case_csvs(results, setup, os.path.join(here, "case_csvs"))

    # figures are only created here; run_graphs shows all of them with its plt.show()
    if engine.axial_conduction:
        plot_convergence(results, tol=engine.axial_tol)
    run_graphs(results, x, setup.p_gas, setup.A, T_sat=T_sat,
               OF=engine.OF, mdot=setup.mdot_total, n_channels=engine.n_channels, h_c=setup.h_c)


#------------------------------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------

def save_case_csvs(results, setup, out_dir):
    """One csv per case (results_worst.csv, ...), one row per station, all SI."""
    os.makedirs(out_dir, exist_ok=True)
    for name, res in results.items():
        pd.DataFrame({
            "x": setup.x, "r": setup.r,
            "t_BW": setup.t_BW, "fin_width": setup.fin, "h_c": setup.h_c, "a": setup.a,
            "T1": res["T1"], "T2": res["T2"], "T3": res["T3"], "T_inf": res["T_inf"],
            "Q_fluid_MW_m2": res["Q_fluid"], "P_chan": res["P_chan"],
            "p_gas": setup.p_gas, "u_fluid": res["u_fluid"],
        }).to_csv(os.path.join(out_dir, f"results_{name}.csv"), index=False, float_format="%.8g")