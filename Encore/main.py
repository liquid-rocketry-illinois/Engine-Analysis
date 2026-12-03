"""
Encore regen engine analysis. Edit the INPUTS, then run:   python main.py

PIPELINE (see main() at the bottom; each step is a call into the encore/ package)
    1. CEA performance and chamber gas composition        encore/combustion.py
    2. Engine contour -> engine_contour.csv / .dxf        encore/contour_design.py
    3. Regen channel dimensions -> channel_csvs/          encore/channel_geometry.py
    4. Film cooling (lowers the hot-gas T_aw)             encore/film_cooling.py, film_model.py
    5. Transient wall temperatures (if transient=True)    encore/transient_solver.py
    6. Steady heat transfer, worst / nominal / best       encore/heat_transfer.py -> case_csvs/
    7. Wall stress margins                                encore/stress.py

Every figure is saved as a PNG in plots/ (numbered in pipeline order) and then shown if SHOW_PLOTS.
"""

import os

import matplotlib.pyplot as plt

from encore.channel_geometry import generate as generate_channel_csvs
from encore.combustion import CEA_numbers
from encore.constants import PSI_TO_PA, IN_TO_M
from encore.contour_design import throat_goat, full_engine_contour, export_csv, export_dxf_analytic
from encore.contour_parser import parse_contour
from encore.engine_setup import Engine, build_setup
from encore.film_cooling import run_film_cooling, rows_to_mdot_drops, print_coolant_budget
from encore.film_model import FilmRow, FilmParams
from encore.heat_transfer import (solve_steady, check_saturation, print_max_temps, save_case_csvs,
                                  run_transient_analysis, save_transient_history)
from encore.plotting import (save_figure, plot_full_contour, plot_channel_dimensions, plot_film,
                             plot_thermal_profiles, plot_convergence, plot_transient, animate_transient,
                             plot_stress_ratio)
from encore.stress import run_stress

HERE = os.path.dirname(os.path.abspath(__file__))

# =====================================================================================================
# INPUTS
# =====================================================================================================
## Sizing
m_dot = 2                               # kg/s, total propellant flow
ofratio = 1                             # O/F by mass
eta_c_star = 0.90                       # C* efficiency used for throat sizing
exit_pressure = 101325                  # Pa = 1 atm
ambient_pressure = 101325               # Pa = 1 atm
chamber_pressure = 150 * PSI_TO_PA      # Pa
L_star = 1.0                            # m (changed from 1.2)
g0 = 9.81                               # m/s^2

## Contour design
theta_n_deg = 23                # deg, from Rao tables
theta_e_deg = 13                # deg, from Rao tables
contraction_ratio = 5           # free design choice, how stubby you want this bitch
conv_half_angle_deg = 35        # deg, wall angle between the start of the throat and the entry arc
length_pct = 0.8                # current agreed upon value
cone_half_angle_deg = 15        # deg
Ru_over_Rt = 1.5                # how gently the converging section blends into the throat
Rd_over_Rt = 0.382              # curvature after the throat, can't really change this cause Rao said so
stations_bell = 100             # fidelity of the bell
station_throat_up = 100         # upward section of the throat before the proper bell
stations_throat_down = 100      # fidelity downstream of the throat
dxf_units = "mm"                # units written into the dxf

## Regen channels
n_channels = 150
t_closure = 0.25 * IN_TO_M      # m, closure (outer jacket) thickness, for the axial stress
T_inf_0 = 300                   # K, coolant temperature entering at the nozzle exit
inj_stiffness = 0.20            # injector dP as a fraction of chamber pressure
min_wall_thickness = 0.4 / 1000 # m - the check against it is switched off for now

# Wall thickness, fin width and channel height vary along the engine (all in m): constant along the
# chamber barrel, linear down to the throat value where the wall starts to converge, then linear
# out to the exit value. Channel width is NOT an input - it is derived from the circumference:
# n_channels*(a + fin_width) = 2*pi*(r + t_BW). See encore/channel_geometry.py
channel_zone_values = {
    #               chamber            throat            exit
    "t_BW":      {"chamber": 0.4/1000, "throat": 0.4/1000, "exit": 0.55/1000},
    "fin_width": {"chamber": 0.8/1000, "throat": 0.4/1000, "exit": 0.60/1000},  # min per DFM
    "h_c":       {"chamber": 0.85/1000, "throat": 0.4/1000, "exit": 0.4/1000},
}

## Film cooling - coolant bled out of the channels through holes
# NOTE: hole_Cd and holes_per_channel are NOT used yet: the hole sizing uses Cd = 0.61
# (encore/film_holes.py CD_SHARP_EDGE) with one hole per channel.
hole_Cd = 0.65                  # sharp-edged orifice discharge coefficient
holes_per_channel = 1           # identical holes per channel at each x
film_rows = [
    FilmRow(x=-0.01, mdot_hole=0.12e-3, n_holes=n_channels//2),
    FilmRow(x=0.0, mdot_hole=0.12e-3, n_holes=n_channels//2),   # row 2: even channels
    FilmRow(x=0.01, mdot_hole=0.12e-3, n_holes=n_channels//2),
]
film_params = FilmParams(entrain_eff=0.6)
film_sweep_mdot_holes = [0.2e-3, 0.4e-3, 0.8e-3]    # kg/s per hole, row spacing sweep of the first row
film_sweep_eta_min = 0.5                            # next row goes where eta drops below this

## Solver modes
axial_conduction = False        # wall axial conduction in the steady solve (must be False when transient)
axial_max_iter = 100            # iteration cap of the axial conduction fixed point iteration
axial_tol = 1e-8                # tolerance on BOTH residual norms: r1 [W] (wall nodes) and r2 [K] (coolant)
transient = False               # also run the transient solver
n_nodes = 30                    # transient: wall nodes per station
dt_fine = 0.005                 # s, transient time step for the first 20 steps
dt_coarse = 0.02                # s, transient time step after that
t_end = 5.0                     # s, transient burn time
T_wall_init = 300.0             # K, transient wall temperature at t = 0

## Output
SHOW_PLOTS = True               # False: only save the PNGs (no windows)
contour_file_name = "engine_contour.csv"
CONTOUR_PATH = os.path.join(HERE, contour_file_name)
DXF_PATH = os.path.join(HERE, "engine_contour.dxf")
CHANNEL_CSV_DIR = os.path.join(HERE, "channel_csvs")
CASE_CSV_DIR = os.path.join(HERE, "case_csvs")
PLOT_DIR = os.path.join(HERE, "plots")
TRANSIENT_CSV = os.path.join(HERE, "transient_full_history.csv")
TRANSIENT_GIF = os.path.join(HERE, "engine_transient_temperature.gif")


# =====================================================================================================
# PIPELINE
# =====================================================================================================
def run_cea():
    """CEA at the design point. Returns what the rest of the pipeline needs, in SI."""
    (eps, chamber_temp, cp, gamma, gamma_throat, gamma_exit, ISPU, ISP, exit_mach, Thrust,
     c_star, MW_chamber, Y_chamber) = CEA_numbers(chamber_pressure, ofratio, exit_pressure, m_dot)
    return {"eps": eps, "chamber_temp": chamber_temp, "cp": cp * 1000, "gamma": gamma, "isp": ISP,
            "c_star": c_star, "R_spec": 8314.46 / MW_chamber, "Y_chamber": Y_chamber}


def make_engine(cea):
    """The Engine the heat transfer runs on (needs the channel csvs and the contour csv on disk)."""
    return Engine(
        n_channels=n_channels,
        c_star=cea["c_star"],
        t_BW=os.path.join(CHANNEL_CSV_DIR, "t_BW.csv"),
        P0=chamber_pressure,
        T0=cea["chamber_temp"],
        contour_file_name=CONTOUR_PATH,
        fin_width=os.path.join(CHANNEL_CSV_DIR, "fin_width.csv"),
        h_c=os.path.join(CHANNEL_CSV_DIR, "channel_height.csv"),
        gamma=cea["gamma"],
        R=cea["R_spec"],
        M=cea["Y_chamber"],
        T_inf_0=T_inf_0,
        OF=ofratio,
        mdot_true=m_dot,
        inj_stiffness=inj_stiffness,
        min_wall_thickness=min_wall_thickness,
        mdot_drops=rows_to_mdot_drops(film_rows, n_channels),
        film_rows=film_rows,
        film_params=film_params,
        axial_conduction=axial_conduction,
        axial_max_iter=axial_max_iter,
        axial_tol=axial_tol,
        transient=transient,
        n_nodes=n_nodes,
        dt_fine=dt_fine,
        dt_coarse=dt_coarse,
        t_end=t_end,
        T_wall_init=T_wall_init,
    )


def save_and_show(figures):
    """Save every figure as plots/<name>.png, then show them (or close them if not SHOW_PLOTS)."""
    for name, fig in figures.items():
        save_figure(fig, os.path.join(PLOT_DIR, f"{name}.png"))
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close("all")


def main():
    # ---- 1. CEA ----
    cea = run_cea()
    c_star_adjusted = eta_c_star * cea["c_star"]

    # ---- 2. Contour ----
    area_throat, Rt = throat_goat(m_dot, c_star_adjusted, chamber_pressure)
    x, y, info = full_engine_contour(Rt, cea["eps"], theta_n_deg, theta_e_deg, contraction_ratio, L_star,
                                     conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt,
                                     Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down)

    # performance: ideal CEA vacuum Isp; the efficiency only changes the geometry.
    # The ambient pressure correction assumes attached nozzle flow.
    area_exit = cea["eps"] * area_throat
    vacuum_isp = cea["isp"]
    vacuum_thrust = vacuum_isp * m_dot * g0
    sea_level_thrust = vacuum_thrust - area_exit * ambient_pressure
    sea_level_isp = sea_level_thrust / (m_dot * g0)
    print(f"Adjusted C*: {c_star_adjusted:.2f} m/s (efficiency = {eta_c_star:.3f})")
    print(f"CEA ideal vacuum thrust: {vacuum_thrust:.2f} N")
    print(f"CEA ideal vacuum Isp: {vacuum_isp:.2f} s")
    print(f"Sea-level thrust: {sea_level_thrust:.2f} N")
    print(f"Sea-level Isp: {sea_level_isp:.2f} s")

    fig = plot_full_contour(x, y, info)
    save_figure(fig, os.path.join(HERE, "engine_contour.png"))
    save_and_show({"01_engine_contour": fig})

    export_csv(x, y, filepath=CONTOUR_PATH)
    export_dxf_analytic(info, info["x_chamber_start"], conv_half_angle_deg, theta_n_deg,
                        filepath=DXF_PATH, mirror=False, units=dxf_units)

    # ---- 3. Channel dimensions ----
    geo, prof, breaks = generate_channel_csvs(CONTOUR_PATH, n_channels=n_channels,
                                              zone_values_m=channel_zone_values, out_dir=CHANNEL_CSV_DIR,
                                              min_wall_m=min_wall_thickness)
    fig = plot_channel_dimensions(geo, prof, breaks)
    save_figure(fig, os.path.join(CHANNEL_CSV_DIR, "channel_dimensions.png"))
    save_and_show({"02_channel_dimensions": fig})

    # ---- heat transfer setup: everything per station, computed once ----
    engine = make_engine(cea)
    setup = build_setup(engine, parse_contour(CONTOUR_PATH))

    # ---- 4. Film cooling: from here on setup.T_aw is the film cooled one ----
    if film_rows:
        film, film_nominal = run_film_cooling(setup, film_rows, film_params,
                                              film_sweep_mdot_holes, film_sweep_eta_min)
        save_and_show({"03_film_cooling": plot_film(setup, film)})

    # ---- 5. Transient ----
    if engine.transient:
        tr = run_transient_analysis(engine, setup)
        save_and_show({"04_transient_max_wall_temp": plot_transient(tr)})
        save_transient_history(tr, setup.x, TRANSIENT_CSV)
        fig, ani = animate_transient(tr, setup.x, setup.A)
        print(f"Saving animation to {TRANSIENT_GIF}...")
        ani.save(TRANSIENT_GIF, writer="pillow", fps=20)
        save_and_show({"05_transient_wall_temperature": fig})

    # ---- 6. Steady heat transfer ----
    insulated, results = solve_steady(engine, setup)
    T_sat = check_saturation(results, setup.x)
    save_case_csvs(results, setup, CASE_CSV_DIR)

    figures = {}
    if engine.axial_conduction:
        figures["06_axial_convergence"] = plot_convergence(results, tol=engine.axial_tol)
    print_max_temps(results)
    figures["07_thermal_profiles"] = plot_thermal_profiles(
        results, setup.x, setup.p_gas, setup.A, T_sat=T_sat, OF=engine.OF, mdot=setup.mdot_total,
        n_channels=engine.n_channels, h_c=setup.h_c)
    save_and_show(figures)

    print_coolant_budget(m_dot, ofratio, film_rows, n_channels)

    # ---- 7. Stress ----
    hot, cold, x_st, r_st = run_stress(n_channels=n_channels, t_closure=t_closure, case_dir=CASE_CSV_DIR)
    save_and_show({
        "08_stress_hot_wall": plot_stress_ratio(x_st, r_st, hot, "Hot wall (gas side, T2): yield strength / combined stress"),
        "09_stress_cold_wall": plot_stress_ratio(x_st, r_st, cold, "Cold wall (coolant side, T3): yield strength / combined stress"),
    })

    # Channel cross-section plots (encore/plotting.py), e.g.
    #   plot_channel_cross_section(parse_contour(CONTOUR_PATH), engine)               # at the throat
    #   plot_channel_cross_section(parse_contour(CONTOUR_PATH), engine, x_station=0.0)
    #   plot_channel_cross_section_unrolled(parse_contour(CONTOUR_PATH), engine)      # flat strip view


if __name__ == "__main__":
    main()
