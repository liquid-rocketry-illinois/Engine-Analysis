"""
Runs the regen heat transfer solvers on an EngineSetup and reports the results.

STEADY  solve_steady(engine, setup) -> Steady(insulated, results, films, setups)
    solve_insulated : every station on its own, no axial conduction in the wall. The coolant is marched
                      from the exit to the injector. This is the fast baseline and the initial guess.
    solve_axial     : axial conduction in the wall, the tridiagonal wall solve coupled to the coolant
                      march by a fixed point iteration (see axial_conduction.py).
    Engine.axial_conduction = False runs only the insulated baseline.

    FILM COOLING (engine.film_rows) is computed separately for every case: how fast the liquid film
    boils off depends on that case's Bartz h, and the coolant temperature fed to each row on that case's
    solve (film_cooling.solve_with_film). setup.T_aw stays the no-film value; setups[case] is a copy
    holding that case's film cooled T_aw, and films[case] the film model output.

    The analysis is run THREE times to bracket the uncertainty in the two correlations:
        - Bartz (hot-gas side) heat transfer coefficient: +-30 %
        - Coolant-side Nusselt number:                    +-10 %
        nominal : both correlations as-is
        worst   : hotter wall  -> Bartz h scaled UP,   coolant Nu scaled DOWN
        best    : cooler wall  -> Bartz h scaled DOWN, coolant Nu scaled UP
    Edit NU_UNCERTAINTY / BARTZ_UNCERTAINTY below to change the scale factors.

TRANSIENT  run_transient_analysis(engine, setup), save_transient_history(...)

REPORTING  check_saturation, print_max_temps, save_case_csvs (one csv per case, read by stress.py)
"""

import os
from collections import namedtuple

import numpy as np
import pandas as pd

from .axial_conduction import solve_axial
from .constants import PSI_TO_PA
from .coolant_props import T_sat_coolant
from .film_cooling import solve_with_film
from .thermal_network import solve_insulated
from .transient_solver import make_h_g_func, build_stations, inlet_pressure, run_transient

NU_UNCERTAINTY = 0.10
BARTZ_UNCERTAINTY = 0.30
CASES = {
    "worst":   {"nu_scale": 1 - NU_UNCERTAINTY, "bartz_scale": 1 + BARTZ_UNCERTAINTY},
    "nominal": {"nu_scale": 1.0,                "bartz_scale": 1.0},
    "best":    {"nu_scale": 1 + NU_UNCERTAINTY, "bartz_scale": 1 - BARTZ_UNCERTAINTY},
}
CASE_ORDER = ("worst", "nominal", "best")

Steady = namedtuple("Steady", "insulated results films setups")


# =====================================================================================================
# Steady state
# =====================================================================================================
def solve_case_insulated(engine, setup, name):
    """One case, axially insulated, with the film if there is one. Returns (case_setup, film, result);
    film is None and case_setup is setup when there is no film."""
    s = CASES[name]
    if engine.film_rows:
        return solve_with_film(setup, engine.film_rows, solve_insulated, engine.film_params,
                               nu_scale=s["nu_scale"], bartz_scale=s["bartz_scale"])
    return setup, None, solve_insulated(setup, nu_scale=s["nu_scale"], bartz_scale=s["bartz_scale"])


def solve_steady(engine, setup):
    """All three cases, axially insulated and (if engine.axial_conduction) with axial conduction, each
    with its own film. Prints the results. Returns Steady(insulated, results, films, setups); results is
    the axial one when it ran."""
    setups, films, insulated = {}, {}, {}
    for name in CASE_ORDER:
        setups[name], films[name], insulated[name] = solve_case_insulated(engine, setup, name)
    results = insulated
    if engine.axial_conduction:
        results = {name: solve_axial(setups[name], insulated[name], nu_scale=CASES[name]["nu_scale"],
                                     bartz_scale=CASES[name]["bartz_scale"],
                                     max_iter=engine.axial_max_iter, tol=engine.axial_tol)
                   for name in CASE_ORDER}

    print(f"Chamber Pressure:  {engine.P0/PSI_TO_PA:.2f} psi")
    print(f"Total power =      {setup.output_power/1e6:.4f} MW")
    if engine.axial_conduction:
        print_results(insulated, setup, engine, "AXIALLY INSULATED (baseline)")
        print_results(results, setup, engine, "WITH AXIAL CONDUCTION")
        print_axial_effect(insulated, results)
    else:
        print_results(results, setup, engine, "AXIALLY INSULATED")
    return Steady(insulated, results, films if engine.film_rows else {}, setups)


def print_results(results, setup, engine, title):
    psi = PSI_TO_PA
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


def check_saturation(results, x):
    """Coolant saturation temperature at the (nominal) channel pressure, with a warning wherever the
    coolant-side wall or the coolant bulk is above it. Returns T_sat on the stations."""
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
    return T_sat


def print_max_temps(results):
    print("\n")
    print("Max Temp Values:")
    for name in ("worst", "nominal", "best"):
        c = results[name]
        print(f"  [{name:>7}]  T2 wall (gas) {np.max(c['T2']):7.1f} K   "
              f"T3 wall (fluid) {np.max(c['T3']):7.1f} K   T_inf coolant {np.max(c['T_inf']):7.1f} K")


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


# =====================================================================================================
# Transient
# =====================================================================================================
def run_transient_analysis(engine, setup):
    """Wall temperatures in time from a uniform engine.T_wall_init, nominal case, with whatever
    setup.T_aw holds (pass the nominal film setup, Steady.setups["nominal"], for the film cooled engine).
    Returns the run_transient dict."""
    print("Running TRANSIENT solver...")
    x = setup.x
    h_g_funcs = [
        make_h_g_func(
            setup.T0, engine.gamma, setup.Mach[i], setup.D_t,
            setup.mu_gas, setup.cp_gas, setup.Pr, setup.P0,
            setup.c_star, setup.Rc_throat, setup.A_t, setup.A[i]
        )
        for i in range(len(x))
    ]

    stations, order = build_stations(x, setup.r, setup.t_BW, setup.fin, setup.h_c,
                                     setup.n_channels, setup.T_aw, h_g_funcs, flow_from_exit=True)

    mdot_flow = np.asarray(setup.mdot_chan)[order]      # the stations are in coolant FLOW order
    P_in = inlet_pressure(stations, mdot_flow, engine.T_inf_0, engine.P0, engine.inj_stiffness)

    result = run_transient(
        stations, order, engine.T_inf_0, P_in, mdot_flow,
        n_nodes=engine.n_nodes,
        T_init=engine.T_wall_init,
        t_end=engine.t_end,
        t_fine=engine.dt_fine*20,
        dt_fine=engine.dt_fine,
        dt_coarse=engine.dt_coarse
    )

    print(f"Transient Status: {result['status']}")
    return result


def save_transient_history(result, x, csv_path):
    """Every recorded time step, every station, every wall node: one row per (time, station), in x order
    (Station_Idx = index into x). result["T_wall_hist"] is in coolant FLOW order (exit -> injector) and
    is put back in x order here."""
    T_flow = result["T_wall_hist"]  # Shape: (time_steps, stations, nodes), flow order
    T_wall_hist = np.empty_like(T_flow)
    T_wall_hist[:, result["order"], :] = T_flow
    t_array = result["t"]
    n_steps, n_stations, n_nodes = T_wall_hist.shape

    records = []
    for i_t, t_val in enumerate(t_array):
        for i_x, x_val in enumerate(x):
            # Row format: [Time, Station, x_position, Node_0 ... Node_N]
            row = [t_val, i_x, x_val] + list(T_wall_hist[i_t, i_x, :])
            records.append(row)

    cols = ["Time_s", "Station_Idx", "x_position_m"] + [f"Node_{n}" for n in range(n_nodes)]
    df = pd.DataFrame(records, columns=cols)
    df.to_csv(csv_path, index=False)
    print(f"Saved full transient history ({len(df)} rows) to: {csv_path}")
