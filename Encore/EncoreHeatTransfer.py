import numpy as np
import os
import sys
import pandas as pd
import matplotlib.cm as cm
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from contour_parser import parse_contour
from channel_dims import load_profile
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from HeatTransferFunct import *
from TransientSolver1 import *
from engine_setup import build_setup, assemble_result
from thermal_network import solve_station_insulated
from axial_conduction import solve_axial
import pandas as pd
from film_heat_transfer import solve_with_film, size_film_holes, print_film_summary, plot_film, row_spacing_sweep
from film_holes import print_hole_table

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
"""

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
                 min_wall_thickness=None, mdot_drops=None, film_rows=None, film_params=None,
                 axial_conduction=True, axial_max_iter=100, axial_tol=1e-3, transient=False, n_nodes = 10, dt_fine=0.005, dt_coarse=0.02):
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
        self.film_rows = film_rows if film_rows is not None else []
        self.film_params = film_params
        self.min_wall_thickness = min_wall_thickness  # m - hard floor on t_BW, None to skip
        self.mdot_drops = mdot_drops if mdot_drops is not None else [] # mdot_drops: optional list of (x [m], drop [kg/s per channel])
        self.axial_conduction = axial_conduction  # True: solve with axial conduction in the wall
        self.axial_max_iter = axial_max_iter    # iteration cap for the axial conduction solve
        self.axial_tol = axial_tol              # convergence tolerance on both residual norms
        self.mdot_true = mdot_true
        self.transient = transient
        self.n_nodes = n_nodes
        self.dt_fine = dt_fine
        self.dt_coarse = dt_coarse

        if self.transient and self.axial_conduction:
            raise ValueError("Cannot run transient and axial_conduction together. Set one to False.")

    def channel_profiles(self, x):
        """t_BW, fin_width and h_c [m] at every station x, whether they were given as constants or csvs."""
        return {"t_BW": load_profile(self.t_BW, x, "t_BW"),
                "fin_width": load_profile(self.fin_width, x, "fin_width"),
                "h_c": load_profile(self.h_c, x, "h_c")}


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


def plot_transient(result, engine_name="Engine"):
    """Plots the maximum hot-wall temperature over time."""
    plt.figure(figsize=(8, 5))
    plt.plot(result["t"] * 1000, result["T_hw_max"], color="#1f4e79", linewidth=2)
    
    colors = ["red", "orange", "purple"]
    for i, (limit_name, (time_hit, idx)) in enumerate(result.get("hit", {}).items()):
        plt.axvline(time_hit * 1000, color=colors[i % len(colors)], linestyle="--", label=f"{limit_name} reached")
        
    plt.title(f"{engine_name} Transient: Max Hot-Wall Temp vs Time")
    plt.xlabel("Time [ms]")
    plt.ylabel("Max Wall Temperature [K]")
    plt.grid(True, alpha=0.3)
    if result.get("hit"):
        plt.legend()
    plt.tight_layout()
    plt.show()


def run_graphs(cases, x, p_gas, A=None, T_sat=None, OF=None, mdot=None, n_channels=None, h_c=None):
    psi = 6894.76

    def arrays(c):
        return {
            "T1": c["T1"], "T2": c["T2"], "T3": c["T3"], "T_inf": c["T_inf"], # M not T1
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
    styles = {"worst": (BOUND_COLOR, "-", 1.6, "Worst case"),
              "best": (BOUND_COLOR, "--", 1.6, "Best case"),
              "nominal": (NOMINAL_COLOR, "-", 2.0, "Nominal")}
    panels = (("r1", "r1 = ||K T - b||   [W]", "R1: energy balance at the wall nodes"),
              ("r2", "r2 = ||R2||   [K]", "R2: coolant march"))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for ax, (key, ylabel, title) in zip(axes, panels):
        for name in ("worst", "best", "nominal"):
            if name not in cases:
                continue
            color, ls, lw, label = styles[name]
            r = np.maximum(cases[name]["history"][key], 1e-16)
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
    N = setup.N
    T2, T3 = np.empty(N), np.empty(N)
    T_inf = np.full(N, setup.T_inf_0, dtype=float)
    Q_chan, u_fluid = np.empty(N), np.empty(N)

    for idx in range(N - 1, -1, -1):
        sol = solve_station_insulated(setup, idx, T_inf[idx], nu_scale, bartz_scale)
        T2[idx], T3[idx] = sol.T2, sol.T3
        Q_chan[idx], u_fluid[idx] = sol.Q_fluid, sol.u_fluid
        if idx > 0:
            T_inf[idx - 1] = T_inf[idx] + sol.Q_fluid / (setup.mdot_chan[idx] * sol.cp_fluid)

    return assemble_result(setup, T2, T3, T_inf, Q_chan, u_fluid)


def solve_all_cases(setup, solver, **kwargs):
    return {name: solver(setup, nu_scale=CASES[name]["nu_scale"], bartz_scale=CASES[name]["bartz_scale"],
                         **kwargs) for name in CASE_ORDER}


def print_results(results, setup, engine, title):
    psi = 6894.76
    print(f"\n==================== {title} ====================")
    for name in CASE_ORDER:
        r_ = results[name]
        s = CASES[name]
        print(f"\n--- {name.upper()} case (Nu x{s['nu_scale']:.2f}, Bartz x{s['bartz_scale']:.2f}) ---")
        print(f"Power to Fluid =     {r_['fluid_power']/1e6:.4f} MW")
        print(f"Pct power to fluid = {100*r_['fluid_power']/setup.output_power:.4f} %")
        print(f"Required Coolant Starting Pressure:   {r_['starting_fluid_pressure']/psi:.2f} psi  "
              f"(= chamber P + {100*engine.inj_stiffness:.0f}% injector dP + channel pressure loss)")
        print(f"Total Pressure Drop In Each Channel:  {r_['channel_pressure_loss']/psi:.2f} psi")
        if "history" in r_:
            h = r_["history"]
            status = "converged" if r_["converged"] else "NOT converged"
            print(f"Axial conduction: {status} in {r_['iterations']} iterations "
                  f"(r1 = {h['r1'][-1]:.3e} W, r2 = {h['r2'][-1]:.3e} K)")


def print_axial_effect(insulated, axial):
    print("\n--- Effect of axial conduction (axial minus insulated, peak over the engine) ---")
    for name in CASE_ORDER:
        d2 = np.max(axial[name]["T2"]) - np.max(insulated[name]["T2"])
        d3 = np.max(axial[name]["T3"]) - np.max(insulated[name]["T3"])
        dq = np.max(np.abs(axial[name]["Q_fluid"] - insulated[name]["Q_fluid"]))
        print(f"  [{name:>7}]  peak T2 {d2:+7.2f} K   peak T3 {d3:+7.2f} K   "
              f"max change in heat flux to fluid {dq:6.3f} MW/m^2")


def run_engine(engine):
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, engine.contour_file_name)
    chamber_geo = parse_contour(path)

    setup = build_setup(engine, chamber_geo)

    if engine.film_rows:
        film, film_nom = solve_with_film(setup, engine.film_rows, solve_insulated, params=engine.film_params)
        print_film_summary(film)
        print_hole_table(size_film_holes(setup, film_nom, engine.film_rows))
        row_spacing_sweep(setup, engine.film_rows[0].x, [0.2e-3, 0.4e-3, 0.8e-3],
                          engine.film_rows[0].n_holes, eta_min=0.5)
        plot_film(setup, film); plt.show()

    x = setup.x
    psi = 6894.76

    if engine.transient:
        print("Running TRANSIENT solver...")
        h_g_funcs = [
            make_h_g_func(
                setup.T0, engine.gamma, setup.Mach[i], setup.D_t, #FIXED!!!!!!!
                setup.mu_gas, setup.cp_gas, setup.Pr, setup.P0,
                setup.c_star, setup.Rc_throat, setup.A_t, setup.A[i]
            ) 
            for i in range(len(x))
        ]

        stations, order = build_stations(x, setup.r, setup.t_BW, setup.fin, setup.h_c, 
                                                setup.n_channels, setup.T_aw, h_g_funcs, flow_from_exit=True)
        
        P_in = inlet_pressure(stations, setup.mdot_chan, engine.T_inf_0, engine.P0, engine.inj_stiffness)
        
        
        result = run_transient(
            stations, order, engine.T_inf_0, P_in, setup.mdot_chan, 
            n_nodes=engine.n_nodes, 
            T_init=300.0, 
            t_end=5,
            t_fine=engine.dt_fine*20,         
            dt_fine=engine.dt_fine,       
            dt_coarse=engine.dt_coarse      
        )
                               
        print(f"Transient Status: {result['status']}")
        plot_transient(result)
        

        T_wall_hist = result["T_wall_hist"]  # Shape: (time_steps, stations, nodes)
        t_array = result["t"]
        n_steps, n_stations, n_nodes = T_wall_hist.shape

        # 1. Flatten the 3D data and save to CSV
        records = []
        for i_t, t_val in enumerate(t_array):
            for i_x, x_val in enumerate(x):
                # Row format: [Time, Station, x_position, Node_0 ... Node_N]
                row = [t_val, i_x, x_val] + list(T_wall_hist[i_t, i_x, :])
                records.append(row)

        cols = ["Time_s", "Station_Idx", "x_position_m"] + [f"Node_{n}" for n in range(n_nodes)]
        df = pd.DataFrame(records, columns=cols)
        csv_filename = "transient_full_history.csv"
        df.to_csv(csv_filename, index=False)
        print(f"Saved full transient history ({len(df)} rows) to: {csv_filename}")

        # 2. Create 2D Spatio-Temporal Animation
        fig, ax = plt.subplots(figsize=(10, 6))

        # Create a normalized grid where the Y-axis represents the Node index (Depth)
        X_grid, Y_grid = np.meshgrid(x, np.arange(n_nodes))

        T_min = np.min(T_wall_hist)
        T_max = np.max(T_wall_hist)
        limit = 925.0

        T_current = T_wall_hist[0].T

        # Base heatmap (Inferno colormap for safe temperatures < 925K)
        T_base = np.ma.masked_where(T_current >= limit, T_current)
        pmesh_base = ax.pcolormesh(X_grid, Y_grid, T_base, cmap="inferno", 
                                   vmin=T_min, vmax=limit, shading='auto')
        
        # Overlay heatmap (Cool colormap for melted temperatures >= 925K)
        T_over = np.ma.masked_where(T_current < limit, T_current)
        pmesh_over = ax.pcolormesh(X_grid, Y_grid, T_over, cmap="cool", 
                                   vmin=limit, vmax=max(T_max, limit + 1), shading='auto')

        # Add dual colorbars to show the switch
        cbar1 = fig.colorbar(pmesh_base, ax=ax, pad=0.01)
        cbar1.set_label("Safe Temperature (K)")
        
        cbar2 = fig.colorbar(pmesh_over, ax=ax, pad=0.02)
        cbar2.set_label("Structrual Integrity Limit Exceeded (>925 K)")

        # Overlay the engine contour on a secondary axis
        ax_r = ax.twinx()
        r_contour = np.sqrt(setup.A / np.pi)

        x = x.min() + x.max() - x
        
        # Use the exact same 'x' array so the heatmap and contour align perfectly
        ax_r.plot(x, r_contour, color="gray", linewidth=1.5, alpha=0.5, linestyle=":")
        ax_r.fill_between(x, r_contour, 0, color="lightgray", alpha=0.15)
        
        ax_r.set_ylim(0, r_contour.max() * 2)
        ax_r.set_yticks([])  # Hide the ticks so it doesn't clutter
        ax_r.spines["right"].set_visible(False)

        # Formatting the main axis
        ax.set_xlabel("Axial Position, x (m)")
        ax.set_ylabel("Wall Depth (0 = Hot Gas, Top = Coolant)")
        ax.set_yticks([0, n_nodes - 1])
        ax.set_yticklabels(["Hot-Gas Face", "Coolant Face"])
        
        # Flip the entire graph properly using the axis property
        ax.invert_xaxis()

        # Animation update function
        def update(frame):
            T_current = T_wall_hist[frame].T
            
            # Update title
            ax.set_title(f"Engine Wall Temperature - Time: {t_array[frame]*1000:.1f} ms", pad=15)
            
            # Update base mesh (< 925K)
            T_base = np.ma.masked_where(T_current >= limit, T_current)
            pmesh_base.set_array(T_base.ravel())
            
            # Update overlay mesh (>= 925K)
            T_over = np.ma.masked_where(T_current < limit, T_current)
            pmesh_over.set_array(T_over.ravel())
                
            return pmesh_base, pmesh_over

        # Compile the animation
        ani = animation.FuncAnimation(fig, update, frames=n_steps, interval=50, blit=False)

        # Reserve top space so the title does not get cut off
        plt.tight_layout(rect=[0, 0, 1, 0.95])

        gif_filename = "engine_transient_temperature.gif"
        print(f"Saving animation to {gif_filename}...")
        ani.save(gif_filename, writer="pillow", fps=20)

        plt.show()
        #flip back
        ax.invert_xaxis()


    # ---- Steady State Solvers ----
    
    insulated = solve_all_cases(setup, solve_insulated)
    results = insulated
    if engine.axial_conduction:
        results = {name: solve_axial(setup, insulated[name], nu_scale=CASES[name]["nu_scale"],
                                     bartz_scale=CASES[name]["bartz_scale"],
                                     max_iter=engine.axial_max_iter, tol=engine.axial_tol)
                   for name in CASE_ORDER}

    print(f"Chamber Pressure:  {engine.P0/psi:.2f} psi")
    print(f"Total power =      {setup.output_power/1e6:.4f} MW")
    if engine.axial_conduction:
        print_results(insulated, setup, engine, "AXIALLY INSULATED (baseline)")
        print_results(results, setup, engine, "WITH AXIAL CONDUCTION")
        print_axial_effect(insulated, results)
    else:
        print_results(results, setup, engine, "AXIALLY INSULATED")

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
            "p_gas": setup.p_gas, "u_fluid": res["u_fluid"], "M" : setup.Mach,
        }).to_csv(os.path.join(out_dir, f"results_{name}.csv"), index=False, float_format="%.8g")