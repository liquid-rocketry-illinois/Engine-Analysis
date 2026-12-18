"""
Wall stresses and yield margins.

    run_stress(n_channels, t_closure, case_dir)   (local yield strength) / (von Mises stress) at every
                                                  station, hot wall (T2) and cold wall (T3), for the
                                                  worst / nominal / best case csvs. Plots: plotting.plot_stress_ratio
    stress_ratios_from_result(setup, result, ...) the same ratios from a solver result in memory

The case csvs (results_worst.csv, ...) are written by heat_transfer.save_case_csvs, one row per station.

PER STATION (SI units)
----------------------
dp       = P_chan - p_gas                      (coolant minus local hot-gas static pressure)
bending  = calc_bending_stress_sharp           modulus weighted, simply supported wall between fins
thermal  = calc_thermal_stress_inco_sharp      hollow cylinder with a linear radial temperature gradient
axial    = calc_axial_stress                   chamber pressure load over the wall + fins + closure
combined = von Mises of (radial, hoop, axial) on each face
ratio    = get_inco_yield(T) / combined        below 1.0 means yielding

ASSUMPTIONS
-----------
Fin height = channel height h_c, wall thickness = t_BW at that station.
The axial stress is the same for both walls (it does not depend on wall temperature).

BENDING ENVELOPE (both faces, two places across the channel span)
The coolant pushes the wall between two fins toward the gas. Where the bending is worst depends on how
much the fins clamp the wall, so both ends of the range are checked and the worse one is kept:
    mid-span   simply supported, M = dp a^2/8   hot face in TENSION,     cold face in compression
    at the fin fully clamped,     M = dp a^2/12  hot face in COMPRESSION, cold face in tension
The thermal hoop stress on the hot face is compressive, so the fin-root case is the one that adds to it.
"""

import os

import numpy as np
import pandas as pd

from .materials import get_inco_yield, get_inco_modulus, get_inco_cte, get_inco_v

CASE_ORDER = ("worst", "nominal", "best")


# =====================================================================================================
# Stress calculations
# =====================================================================================================
def calc_bending_stress(t_BW, w_chan, dp):
    """Simply supported wall between two fins: max stress at mid-span. Not really valid, but conservative."""
    stress = (3/4) * (dp * w_chan**2) / (t_BW**2)
    return stress


def calc_bending_stress_sharp(t_BW, w_chan, dp, thw, tcw, num_cells=20):
    """
    Modulus-weighted bending stress in the base wall, treated as a simply supported beam under
    uniform net pressure dp (derivation: Alec's overleaf write-up, the AE323 bending equations).

    Simply supported gives the max moment at mid-span (dp*w^2/8 per unit length). This is
    conservative for mid-span stress if the wall is really restrained by the ribs. The max stress on
    the hot side is not necessarily at the max y, because of the modulus weighting.

    Why "sharp": the wall is split into num_cells layers, each with its own E(T) from a linear
    temperature profile, so the neutral axis shifts and the stress on each face is scaled by the
    local modulus ratio.

    Conventions:
        - y is measured from the HOT face (y = 0 hot, y = t_BW cold).
        - dp = coolant pressure - hot-gas pressure (pushes the wall toward the hot side), so the hot
          face is in tension and the cold face is in compression.
        - The beam width cancels, so each cell is taken per unit width.

    Returns (sigma_hot, sigma_cold): signed face stresses, hot > 0 (tension), cold < 0 (compression).
    """
    E_ref = get_inco_modulus(thw)  # any consistent reference works; E_ref cancels

    dy = t_BW / num_cells  # height of each cell
    areai = 1 * dy         # area per unit width, same for all cells

    # Cell-center positions from the hot face, and local E ratios
    y_cells = [(i + 0.5) * dy for i in range(num_cells)]
    E_ratios = []
    for y in y_cells:
        T_local = thw + ((tcw - thw) / t_BW) * y  # linear profile, hot -> cold
        E_ratios.append(get_inco_modulus(T_local) / E_ref)

    # Modulus-weighted neutral axis, measured from the hot face
    A_star = sum(Er * areai for Er in E_ratios)
    y_star = sum(Er * y * areai for Er, y in zip(E_ratios, y_cells)) / A_star

    # Modulus-weighted inertia (per unit width), using the CELL height dy
    Esum = sum(E_ratios)
    Asum = sum(Er * (y - y_star) ** 2 for Er, y in zip(E_ratios, y_cells))
    Idenom = ((dy**3) / 12) * Esum + areai * Asum

    # Max moment per unit width: dp * w^2 / 8
    M_max = dp * w_chan**2 / 8

    # Distances from the neutral axis to each face
    y_dist_hot = y_star
    y_dist_cold = t_BW - y_star

    # Face stress = (E_face/E_ref) * M * y / I*, using the outermost cells
    sigma_hot = E_ratios[0] * M_max * y_dist_hot / Idenom
    sigma_cold = -E_ratios[-1] * M_max * y_dist_cold / Idenom

    return sigma_hot, sigma_cold


def calc_thermal_stress_inco(T):
    """Whole liner at one temperature and perfectly constrained: sigma_hoop = -E alpha (T - 300 K).
    (Unsure about this one - superseded by calc_thermal_stress_inco_sharp.)"""
    alpha = get_inco_cte(T)
    E = get_inco_modulus(T)
    hoop = -E*alpha*(T-300) # assuming T ambient is 300 k
    return hoop


def calc_thermal_stress_inco_sharp(ti, t0, ri, ro):
    """
    Thermoelastic stress solution for a hollow cylinder with a linear radial temperature gradient.

    Assumptions:
        - Constant material properties evaluated at Tav
        - Outer radius constrained: u(ro) = 0
        - Inner surface traction-free: sigma_r(ri) = 0
        - Stress-free reference temperature = room temperature

    Returns radiali, hoopi, radialo, hoopo: radial and hoop stresses at the inner and outer radii [Pa]
    """
    # Average temperature for material properties
    Tav = (ti + t0) / 2

    alpha = get_inco_cte(Tav)
    E = get_inco_modulus(Tav)
    nu = get_inco_v(Tav)

    # Room temperature reference
    T_room = 293.15

    # Linear radial temperature gradient
    G = (t0 - ti) / (ro - ri)

    # Inner wall temperature difference from reference
    dTi = ti - T_room

    # Calculate integration constants
    C1_num = alpha * dTi - (alpha * G / 3) * (
        (1 - nu) * ro**3 / ri**2 + (2 + nu) * ri
    )

    C1_den = 1 + ((1 - nu) / (1 + nu)) * (ro**2 / ri**2)

    C1 = C1_num / C1_den

    C2 = -C1 * ro**2 - ((1 + nu) * alpha * G / 3) * ro**3

    # Temperature difference relative to room temperature
    def delta_T(r):
        return ti + G * (r - ri) - T_room

    # Radial stress
    def sigma_r(r):
        return E / (1 - nu**2) * (
            (1 + nu) * C1
            - (1 - nu) * C2 / r**2
            + ((2 + nu) * (1 + nu) * alpha * G / 3) * r
            - (1 + nu) * alpha * delta_T(r)
        )

    # Hoop stress
    def sigma_theta(r):
        return E / (1 - nu**2) * (
            (1 + nu) * C1
            + (1 - nu) * C2 / r**2
            + ((1 + 2 * nu) * (1 + nu) * alpha * G / 3) * r
            - (1 + nu) * alpha * delta_T(r)
        )

    radiali = sigma_r(ri)
    hoopi = sigma_theta(ri)
    radialo = sigma_r(ro)
    hoopo = sigma_theta(ro)

    return radiali, hoopi, radialo, hoopo


def calc_axial_stress(P_chammber, A_cross, r_inner, t_BW, h_fin, w_fin, n_chans, t_closure):
    """Axial stress from the chamber pressure on A_cross (the hot-gas cross-section) carried by the
    inner wall, the fins and the closure."""
    A_inner = np.pi*((r_inner + t_BW)**2 - (r_inner)**2)
    A_fins = (h_fin * w_fin) * (n_chans)
    rc_inner = r_inner + h_fin + t_BW
    A_closure = np.pi*((rc_inner + t_closure)**2 - (rc_inner)**2)

    Atot = A_inner + A_fins + A_closure

    stress = (P_chammber * A_cross) / (Atot)

    return stress


def calc_combined_stress(hot_lis, cold_lis):
    """von Mises stress of the hot-face and cold-face elements, each given as [radial, hoop, axial]:
        hot  = [radiali, hoopi (+ s_bend_h), s_axial]
        cold = [radialo, s_bend_c + hoopo,   s_axial]
    """
    def vm(r, h, z):
        return np.sqrt(0.5*((r-h)**2 + (h-z)**2 + (z-r)**2))

    comb_hot = vm(hot_lis[0], hot_lis[1], hot_lis[2])
    comb_cold = vm(cold_lis[0], cold_lis[1], cold_lis[2])

    return comb_hot, comb_cold


# =====================================================================================================
# Yield margins along the engine
# =====================================================================================================
def load_case(case_dir, name):
    path = os.path.join(case_dir, f"results_{name}.csv")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path} not found - run the heat transfer first (it writes the case csvs)")
    return pd.read_csv(path)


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

        s_axial = calc_axial_stress(df["p_gas"][i], np.pi * r**2, r, t_BW,
                                    df["h_c"][i], df["fin_width"][i], n_channels, t_closure)

        s_bend_h, s_bend_c = calc_bending_stress_sharp(t_BW, a, dp, thw, tcw, num_cells=30)  # hot +, cold -
        radiali, hoopi, radialo, hoopo = calc_thermal_stress_inco_sharp(thw, tcw, ri, ro)    # radial inner is zero

        # bending envelope (see ASSUMPTIONS): mid-span (simply supported, as calculated) and at the fin
        # (clamped: 8/12 of the mid-span moment, opposite sign); keep the worse von Mises on each face
        hot_comb, cold_comb = 0.0, 0.0
        for k in (1.0, -8.0 / 12.0):
            h, c = calc_combined_stress([radiali, hoopi + k * s_bend_h, s_axial],
                                        [radialo, hoopo + k * s_bend_c, s_axial])
            hot_comb, cold_comb = max(hot_comb, h), max(cold_comb, c)

        ratio_hot[i] = get_inco_yield(thw) / hot_comb
        ratio_cold[i] = get_inco_yield(tcw) / cold_comb

    return ratio_hot, ratio_cold


def stress_ratios_from_result(setup, result, n_channels, t_closure):
    """stress_ratios straight from a solver result (no csv): the same columns save_case_csvs writes."""
    df = pd.DataFrame({"x": setup.x, "r": setup.r, "t_BW": setup.t_BW, "fin_width": setup.fin,
                       "h_c": setup.h_c, "a": setup.a, "T2": result["T2"], "T3": result["T3"],
                       "P_chan": result["P_chan"], "p_gas": setup.p_gas})
    return stress_ratios(df, n_channels, t_closure)


def run_stress(n_channels, t_closure, case_dir):
    """Loads the three case csvs, computes and prints the ratios.
    Returns (hot, cold, x, r): {case: ratio array} for each wall, and the stations."""
    hot, cold = {}, {}
    for name in CASE_ORDER:
        df = load_case(case_dir, name)
        hot[name], cold[name] = stress_ratios(df, n_channels, t_closure)
        print(f"[{name:>7}]  min yield/stress  hot wall {hot[name].min():6.2f} "
              f"(x = {df['x'][int(np.argmin(hot[name]))]*1e3:6.1f} mm)   "
              f"cold wall {cold[name].min():6.2f} (x = {df['x'][int(np.argmin(cold[name]))]*1e3:6.1f} mm)")

    x, r = df["x"].to_numpy(), df["r"].to_numpy()   # same stations in every case
    return hot, cold, x, r
