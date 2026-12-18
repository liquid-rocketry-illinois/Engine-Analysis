"""
Encore regen engine analysis. Edit the INPUTS, then run:   python main.py

PIPELINE (see main() at the bottom; each step is a call into the encore/ package)
    1. CEA performance (overall O/F) and core gas (core O/F) encore/combustion.py
    2. Engine contour -> engine_contour.csv / .dxf        encore/contour_design.py
    3. Regen channel dimensions -> channel_csvs/          encore/channel_geometry.py
    4. Film hole row positions (if OPTIMIZE_FILM_ROWS)    encore/film_layout.py
    5. Steady heat transfer with the film, worst / nominal / best -> case_csvs/
                                                          encore/heat_transfer.py, film_cooling.py, film_model.py
    6. Transient wall temperatures (if transient=True)    encore/transient_solver.py
    7. Wall stress margins                                encore/stress.py

Every figure is saved as a PNG in plots/ (numbered in pipeline order) and then shown if SHOW_PLOTS.
"""

import os

import matplotlib.pyplot as plt

from encore.channel_geometry import generate as generate_channel_csvs
from encore.combustion import CEA_numbers, cea_object
from encore.constants import PSI_TO_PA, IN_TO_M
from encore.contour_design import throat_goat, full_engine_contour, export_csv, export_dxf_analytic
from encore.contour_parser import parse_contour
from encore.engine_setup import Engine, build_setup, with_coolant_drops
from encore.thermal_network import solve_insulated
from encore.film_cooling import (make_film_rows, film_flows, rows_to_mdot_drops, size_film_holes,
                                 print_film_summary, print_coolant_budget, print_channel_pressure_check,
                                 assign_channels, channel_kinds, solve_with_film, manifold_flow_split,
                                 print_manifold_split)
from encore.film_holes import print_hole_table, save_hole_layout, save_hole_cad, print_hole_cad_summary
from encore.film_layout import design_film, optimize_row_positions, save_film_design, load_film_design
from encore.film_model import FilmParams
from encore.heat_transfer import (solve_steady, check_saturation, print_max_temps, save_case_csvs,
                                  run_transient_analysis, save_transient_history)
from encore.plotting import (save_figure, plot_full_contour, plot_channel_dimensions, plot_film,
                             plot_thermal_profiles, plot_convergence, plot_transient, animate_transient,
                             plot_stress_ratio)
from encore.performance import engine_performance, print_performance
from encore.stress import run_stress

HERE = os.path.dirname(os.path.abspath(__file__))

# =====================================================================================================
# INPUTS
# =====================================================================================================
## Sizing
m_dot = 2                               # kg/s, total propellant flow (film coolant included)
ofratio = 1                             # O/F by mass (CORE O/F if ofratio_is_core, see film cooling)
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
min_wall_thickness = 0.4 / 1000 # m - smallest t_BW allowed (channel generation stops if it is thinner)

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

## Film cooling - NASA SP-8124 liquid film model (encore/film_model.py)
# Two film sources, each set as a % of the FUEL flow:
#   injector : a wall film sprayed at the injector face, fed from the injector manifold AFTER the regen
#              (the channels keep all of it)
#   hole rows: rows of holes through the hot wall, bled out of the regen channels (the channels lose
#              that coolant between the hole and the injector). Any number of rows, each with its own %.
# Film fuel does not burn in the core. ofratio_is_core = True keeps the core at O/F = ofratio and adds
# the film fuel on top (overall O/F = ofratio*(1 - film fraction)); False takes the film out of the
# core fuel instead, so the core runs oxidizer richer and HOTTER (core O/F = ofratio/(1 - film fraction)).
ofratio_is_core = True
# The film design in use comes from film_design.json (written by DESIGN_FILM) when USE_SAVED_FILM_DESIGN
# is True and the file exists; otherwise from film_pct_injector / film_hole_rows below.
USE_SAVED_FILM_DESIGN = True
FILM_DESIGN_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "film_design.json")
film_pct_injector = 5.0         # % of the fuel as the injector wall film
film_hole_rows = [              # (x [m] contour x, throat at 0 / injector at -0.242; % of the fuel; holes)
    (-0.0569, 3.33, 50),
    (-0.0279, 3.33, 50),
    (-0.0109, 3.34, 50),
]
film_holes_per_row = 30         # holes in a row that does not give its own count (30 = every 5th channel)
# Each row's holes go in channels spread evenly round the engine; up to n_channels holes every hole has its
# own channel, past that channels share and the bleed is balanced (channel numbers: film_hole_layout.csv).
film_injector_orifices = 60     # injector film orifices (only the per-orifice flow printed depends on it)
film_params = FilmParams()      # SP-8124 constants; defaults psi_L = 0.06, delta = 1.6 (the conservative ends)
film_channel = "worst"          # solved channel: "worst" (the hole that bleeds most over the longest run) or "average"
hole_angle_deg = 30             # holes point DOWNSTREAM at this angle to the wall (SP-8124: 25-35 deg)
film_design_rows = 5            # DESIGN_FILM: rows of holes it places (5 rows x 30 holes = one hole per channel)
hole_Cd = 0.65                  # discharge coefficient of the wall holes (short drilled hole)
min_hole_diameter = 0.38e-3     # m, smallest practical hole (SP-8124: < 0.015 in clogs / hard to make)
SF_TARGET = 1.2                 # required worst case safety factor (yield / von Mises), hot and cold wall
SF_FALLBACK = 1.1               # DESIGN_FILM settles for this if SF_TARGET cannot be reached
PLOT_NO_FILM = True             # also solve the same engine with NO film cooling (same core O/F, all the fuel
                                # burns) and save its plots: plots/10-12_no_film_*.png, case_csvs/no_film/
DESIGN_FILM = False             # True: search the rows and every flow (and the injector film) so the worst
                                # case SF >= SF_TARGET everywhere with as little fuel as it finds (tens of
                                # minutes), then SAVE it to film_design.json for every later run
OPTIMIZE_FILM_ROWS = False      # True: keep the flows, move the rows to maximize the worst case min SF

film_design_source = "film_pct_injector / film_hole_rows in main.py"
if USE_SAVED_FILM_DESIGN and os.path.isfile(FILM_DESIGN_FILE):
    film_pct_injector, film_hole_rows, _saved = load_film_design(FILM_DESIGN_FILE)
    film_design_source = (f"{os.path.basename(FILM_DESIGN_FILE)} (saved {_saved.get('saved', '?')}, "
                          f"worst case min SF {_saved.get('worst_case_min_sf')})")
film_pct_total = film_pct_injector + sum(r[1] for r in film_hole_rows)
mdot_fuel, core_OF, overall_OF = film_flows(m_dot, ofratio, film_pct_total, ofratio_is_core)
film_rows = make_film_rows(mdot_fuel, film_pct_injector, film_hole_rows, film_holes_per_row,
                           film_injector_orifices)

## Solver modes
axial_conduction = False        # wall axial conduction in the steady solve (must be False when transient)
axial_max_iter = 100            # iteration cap of the axial conduction fixed point iteration
axial_tol = 1e-8                # tolerance on BOTH residual norms: r1 [W] (wall nodes) and r2 [K] (coolant)
transient = True               # also run the transient solver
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
HOLE_LAYOUT_CSV = os.path.join(HERE, "film_hole_layout.csv")
HOLE_CAD_CSV = os.path.join(HERE, "film_holes_cad.csv")
TRANSIENT_GIF = os.path.join(HERE, "engine_transient_temperature.gif")


# =====================================================================================================
# PIPELINE
# =====================================================================================================
def run_cea(of=None, pc=None):
    """CEA at O/F = of (default ofratio) and chamber pressure pc (default chamber_pressure). Returns what
    the rest of the pipeline needs, in SI."""
    (eps, chamber_temp, cp, gamma, gamma_throat, gamma_exit, ISPU, ISP, exit_mach, Thrust,
     c_star, MW_chamber, Y_chamber) = CEA_numbers(chamber_pressure if pc is None else pc,
                                                  ofratio if of is None else of, exit_pressure, m_dot)
    return {"eps": eps, "chamber_temp": chamber_temp, "cp": cp * 1000, "gamma": gamma, "isp": ISP,
            "c_star": c_star, "R_spec": 8314.46 / MW_chamber, "Y_chamber": Y_chamber}


def make_engine(cea, rows=None, of_overall=None, drops=None):
    """The Engine the heat transfer runs on (needs the channel csvs and the contour csv on disk).
    cea: the CORE gas (run_cea(core_OF)). rows: the film rows (default film_rows).
    of_overall: overall O/F, sets the fuel flow into the channels (default overall_OF).
    drops: the solved channel's holes [(x, kg/s)] (default: rows_to_mdot_drops, the worst by bleed moment)."""
    rows = film_rows if rows is None else rows
    of_overall = overall_OF if of_overall is None else of_overall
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
        OF=of_overall,                  # fuel into the channels = m_dot / (1 + overall O/F)
        mdot_true=m_dot,
        inj_stiffness=inj_stiffness,
        min_wall_thickness=min_wall_thickness,
        mdot_drops=(rows_to_mdot_drops(rows, n_channels, film_channel, parse_contour(CONTOUR_PATH)["x"][0])
                    if drops is None else drops),
        film_rows=rows,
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
    # ---- 1. CEA at the design O/F (sets the geometry) ----
    cea = run_cea()
    c_star_adjusted = eta_c_star * cea["c_star"]

    # ---- 2. Contour ----
    area_throat, Rt = throat_goat(m_dot, c_star_adjusted, chamber_pressure)
    x, y, info = full_engine_contour(Rt, cea["eps"], theta_n_deg, theta_e_deg, contraction_ratio, L_star,
                                     conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt,
                                     Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down)

    # thrust and Isp are printed after the heat transfer, once the film is known (encore/performance.py)
    area_exit = cea["eps"] * area_throat
    print(f"Adjusted C*: {c_star_adjusted:.2f} m/s (efficiency = {eta_c_star:.3f})")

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

    # ---- heat transfer setup: everything per station, computed once, on the CORE gas ----
    rows, pct_inj, hole_rows = film_rows, film_pct_injector, film_hole_rows
    if not DESIGN_FILM:
        print(f"\nFilm design: {film_design_source}: injector {pct_inj:.2f} %, {len(hole_rows)} rows of holes, "
              f"{pct_inj + sum(r[1] for r in hole_rows):.2f} % of the fuel")
    fuel, of_core, of_overall = mdot_fuel, core_OF, overall_OF
    cea_core = cea
    if abs(of_core - ofratio) > 1e-9:
        print(f"\n--- CEA at the core mixture ratio O/F = {of_core:.3f} ---")
        cea_core = run_cea(of_core)
        print(f"Core chamber temperature {cea_core['chamber_temp']:.0f} K "
              f"(O/F {ofratio}: {cea['chamber_temp']:.0f} K)")
    geo = parse_contour(CONTOUR_PATH)

    # ---- 4. Film design: rows, positions and flows ----
    if DESIGN_FILM or (OPTIMIZE_FILM_ROWS and hole_rows):
        base = build_setup(make_engine(cea_core, rows=[]), geo)            # no drops, no film
    if DESIGN_FILM:
        if not ofratio_is_core:
            print("WARNING: DESIGN_FILM holds the core gas at the current core O/F; with ofratio_is_core = "
                  "False the core gets hotter as the film grows, so re-run with the printed film")
        d = None
        for target in (SF_TARGET, SF_FALLBACK):
            print(f"\nDesigning the film (nozzle exit -> injector) for a worst case SF >= {target} everywhere...")
            d = design_film(base, film_params, n_channels, t_closure, target, m_dot, ofratio, ofratio_is_core,
                            n_rows=film_design_rows, holes_per_row=film_holes_per_row, channel=film_channel)
            if d["feasible"]:
                break
        pct_inj, hole_rows = d["pct_injector"], d["hole_rows"]
        fuel, of_core, of_overall = film_flows(m_dot, ofratio, pct_inj + sum(r[1] for r in hole_rows),
                                               ofratio_is_core)
        rows = make_film_rows(fuel, pct_inj, hole_rows, film_holes_per_row, film_injector_orifices)
        print(f"{f'Film design for SF {target}' if d['feasible'] else 'Best film found (target NOT reached)'}: "
              f"worst case min SF {d['min_sf']:.3f}, {d['total_pct']:.2f} % of the fuel")
        save_film_design(FILM_DESIGN_FILE, pct_inj, hole_rows, d["min_sf"], target,
                         note="written by main.py DESIGN_FILM")
    if OPTIMIZE_FILM_ROWS and hole_rows:
        print("\nSearching the film hole row positions (worst case, maximize the minimum SF)...")
        rows, score, _ = optimize_row_positions(base, rows, film_params, n_channels, t_closure,
                                                channel=film_channel)
        hole_rows = [(r.x, 100 * r.mdot_row / fuel, r.n_holes) for r in rows if r.from_channels]
        print(f"Best positions: worst case min SF {score[0]:.3f}")
        save_film_design(FILM_DESIGN_FILE, pct_inj, hole_rows, score[0], None,
                         note="written by main.py OPTIMIZE_FILM_ROWS")

    # ---- the channel to solve: every kind of channel, fed from shared manifolds, the lowest SF wins ----
    split, drops = None, None
    if any(r.from_channels for r in rows) and film_channel == "worst":
        print("\nChecking every kind of channel (shared inlet / injector manifolds)...")
        base0 = build_setup(make_engine(cea_core, rows=[], of_overall=of_overall), geo)
        split = manifold_flow_split(base0, rows, film_params, n_channels, t_closure, fuel)
        worst_kind = min(split, key=lambda r: min(r["worst"][0], r["worst"][2]))
        drops = dict((k[0], k[2]) for k in channel_kinds(rows, n_channels, geo["x"][0]))[worst_kind["kind"]]
        print(f"Solving the hottest channel: {worst_kind['kind']} (worst case min SF "
              f"{min(worst_kind['worst'][0], worst_kind['worst'][2]):.3f})")

    engine = make_engine(cea_core, rows, of_overall, drops)
    setup = build_setup(engine, geo)

    # ---- 5. Steady heat transfer, each case with its own film ----
    steady = solve_steady(engine, setup)
    insulated, results = steady.insulated, steady.results
    T_sat = check_saturation(results, setup.x)
    save_case_csvs(results, setup, CASE_CSV_DIR)

    if steady.films:
        for name in ("worst", "nominal"):
            print_film_summary(steady.films[name], f"({name} case) ")
        holes, channels = size_film_holes(setup, rows, film_params, Cd=hole_Cd)
        print_hole_table(holes, min_diameter=min_hole_diameter, angle_deg=hole_angle_deg, setup=setup)
        hole_channels = assign_channels(rows, n_channels, setup.x[0])
        save_hole_layout(holes, hole_channels, hole_angle_deg, setup, HOLE_LAYOUT_CSV)
        print_hole_cad_summary(holes, hole_angle_deg, setup)
        save_hole_cad(holes, hole_channels, hole_angle_deg, setup, n_channels, HOLE_CAD_CSV)
        no_hole = solve_with_film(with_coolant_drops(setup, []), rows, solve_insulated, film_params)
        print_channel_pressure_check(channels, PSI_TO_PA, no_hole=(no_hole[0], no_hole[2]))
        if split is not None:
            print_manifold_split(split, fuel, n_channels, PSI_TO_PA)
        save_and_show({"03_film_cooling": plot_film(setup, steady.films)})

    # ---- 6. Transient (nominal case, film cooled) ----
    if engine.transient:
        tr = run_transient_analysis(engine, steady.setups["nominal"])
        save_and_show({"04_transient_max_wall_temp": plot_transient(tr)})
        save_transient_history(tr, setup.x, TRANSIENT_CSV)
        fig, ani = animate_transient(tr, setup.x, setup.A)
        print(f"Saving animation to {TRANSIENT_GIF}...")
        ani.save(TRANSIENT_GIF, writer="pillow", fps=20)
        save_and_show({"05_transient_wall_temperature": fig})

    figures = {}
    if engine.axial_conduction:
        figures["06_axial_convergence"] = plot_convergence(results, tol=engine.axial_tol)
    print_max_temps(results)
    figures["07_thermal_profiles"] = plot_thermal_profiles(
        results, setup.x, setup.p_gas, setup.A, T_sat=T_sat, OF=engine.OF, mdot=setup.mdot_total,
        n_channels=engine.n_channels, h_c=setup.h_c)
    save_and_show(figures)

    print_coolant_budget(m_dot, fuel, rows, n_channels)

    # ---- performance: two streams (core + unburned film), c* efficiency applied ----
    m_film = sum(r.mdot_row for r in rows)
    film_T = [(r["row"].mdot_row, r["T_if"]) for r in steady.films["nominal"]["rows"]] if steady.films else []
    T_film = sum(m * T for m, T in film_T) / m_film if m_film > 0 else 0.0
    perf = engine_performance(cea_object(), chamber_pressure, cea["eps"], area_exit, ambient_pressure,
                              m_dot, of_core, of_overall, m_film, T_film, eta_c_star, g0)
    print_performance(perf)

    # ---- 7. Stress ----
    hot, cold, x_st, r_st = run_stress(n_channels=n_channels, t_closure=t_closure, case_dir=CASE_CSV_DIR)
    print(f"Worst case minimum SF: hot wall {hot['worst'].min():.3f}, cold wall {cold['worst'].min():.3f} "
          f"(target {SF_TARGET})")
    save_and_show({
        "08_stress_hot_wall": plot_stress_ratio(x_st, r_st, hot, "Hot wall (gas side, T2): yield strength / combined stress", SF_TARGET),
        "09_stress_cold_wall": plot_stress_ratio(x_st, r_st, cold, "Cold wall (coolant side, T3): yield strength / combined stress", SF_TARGET),
    })

    # ---- 8. The same engine with no film cooling, for comparison ----
    if PLOT_NO_FILM and rows:
        print("\n==================== SAME ENGINE, NO FILM COOLING ====================")
        print(f"Core O/F {ofratio} (all the fuel burns), fuel {m_dot/(1+ofratio):.4f} kg/s through the channels, "
              "no holes")
        engine0 = make_engine(cea, rows=[], of_overall=ofratio, drops=[])
        setup0 = build_setup(engine0, geo)
        steady0 = solve_steady(engine0, setup0)
        T_sat0 = check_saturation(steady0.results, setup0.x)
        no_film_dir = os.path.join(CASE_CSV_DIR, "no_film")
        save_case_csvs(steady0.results, setup0, no_film_dir)
        print_max_temps(steady0.results)
        hot0, cold0, _, _ = run_stress(n_channels=n_channels, t_closure=t_closure, case_dir=no_film_dir)
        print(f"NO FILM worst case minimum SF: hot wall {hot0['worst'].min():.3f}, cold wall {cold0['worst'].min():.3f} "
              f"(with the film: hot {hot['worst'].min():.3f}, cold {cold['worst'].min():.3f})")
        save_and_show({
            "10_no_film_thermal_profiles": plot_thermal_profiles(
                steady0.results, setup0.x, setup0.p_gas, setup0.A, T_sat=T_sat0, OF=engine0.OF,
                mdot=setup0.mdot_total, n_channels=n_channels, h_c=setup0.h_c,
                title="NO FILM COOLING - Engine Thermal, Pressure, and Velocity Profiles Along Contour"),
            "11_no_film_stress_hot_wall": plot_stress_ratio(x_st, r_st, hot0, "NO FILM COOLING - Hot wall (gas side, T2): yield strength / combined stress", SF_TARGET),
            "12_no_film_stress_cold_wall": plot_stress_ratio(x_st, r_st, cold0, "NO FILM COOLING - Cold wall (coolant side, T3): yield strength / combined stress", SF_TARGET),
        })

    # Channel cross-section plots (encore/plotting.py), e.g.
    #   plot_channel_cross_section(parse_contour(CONTOUR_PATH), engine)               # at the throat
    #   plot_channel_cross_section(parse_contour(CONTOUR_PATH), engine, x_station=0.0)
    #   plot_channel_cross_section_unrolled(parse_contour(CONTOUR_PATH), engine)      # flat strip view


if __name__ == "__main__":
    main()
