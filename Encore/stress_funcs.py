# Stress calcs for engine 

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

#for now, define all the functions up here 

# Getting yield stren for inco 718 - https://www.hightempmetals.com/techdata/hitempInconel718data.php

_t = np.array([93, 204, 316, 427, 538, 649, 760]) + 273.0
_y = np.array([1172, 1124, 1096, 1076, 1096, 1027, 778]) * 1e6
_interp1 = PchipInterpolator(_t, _y, extrapolate=False) # THe data is not great (looks a tad wonky) but hopefully will work 

def get_inco_yield(T):
    if T > (1260 + 273):
        raise ValueError("Chamber is Melting :(")
    # Hold constant below the first point; ramp down to ~0 at the melt limit above the last
    if T <= _t[0]:
        return _y[0]
    if T >= _t[-1]:
        return float(np.interp(T, [_t[-1], 1533], [_y[-1], 1e6]))
    return float(_interp1(T))

# (temp in C, Young's modulus in GPa) from the table (MPa x 10^3 = GPa)
_E_TABLE = np.array([[21,  208], [93,  205], [204, 202],[316, 194],[427, 186],[538, 179],[649, 172],[760, 162],[871, 127],[954,  78],
], dtype=float)

_T_K1 = _E_TABLE[:, 0] + 273.15      # K
_E_PA = _E_TABLE[:, 1] * 1e9        # Pa

_T_MELT = 1260 + 273                # K, same limit as the yield function
_E_AT_MELT = 1e9                    # Pa, placeholder floor at the melt limit (no data)

_interp2 = PchipInterpolator(_T_K1, _E_PA, extrapolate=False)

def get_inco_modulus(T):
    """
    T : temperature (Kelvin)

    returns Young's modulus of Inconel in Pa
    """
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")

    # Below the first data point: hold constant
    if T <= _T_K1[0]:
        return float(_E_PA[0])

    # Above the last data point: linear ramp down to a small floor at melt
    if T >= _T_K1[-1]:
        return float(np.interp(T, [_T_K1[-1], _T_MELT], [_E_PA[-1], _E_AT_MELT]))

    return float(_interp2(T))

import numpy as np
from scipy.interpolate import PchipInterpolator

# (temp in C, mean CTE in 1e-6 / degC), referenced to 25 C
_CTE_TABLE = np.array([
    [93,  12.8],
    [204, 13.5],
    [316, 13.9],
    [427, 14.2],
    [538, 14.4],
    [649, 15.1],
    [760, 16.0],
], dtype=float)

_T_K = _CTE_TABLE[:, 0] + 273.15      # K
_CTE = _CTE_TABLE[:, 1] * 1e-6        # 1/K (a 1 K change equals a 1 C change)

_T_MELT = 1260 + 273                  # K, same limit as the other functions

_interp3 = PchipInterpolator(_T_K, _CTE, extrapolate=False)

def get_inco_cte(T):
    """
    T : temperature (Kelvin)

    returns mean coefficient of thermal expansion of Inconel in 1/K,
    averaged from 25 C (298.15 K) up to T
    """
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")

    # Below the first data point: hold constant
    if T <= _T_K[0]:
        return float(_CTE[0])

    # Above the last data point: hold constant (no data to justify a trend)
    if T >= _T_K[-1]:
        return float(_CTE[-1])

    return float(_interp3(T))

# v ratio from https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-718.pdf
 
_TEMPS_F = [70, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
            1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]
 
_NU = [0.294, 0.291, 0.288, 0.280, 0.280, 0.275, 0.272, 0.273, 0.271, 0.272,
       0.271, 0.276, 0.283, 0.292, 0.306, 0.321, 0.331, 0.334, 0.341, 0.366,
       0.402]
 
 
def get_inco_v(T):
    """Return Poisson's ratio of Inconel 718 at temperature T (Kelvin).
 
    T is converted to deg F to match the table, then linearly interpolated.
    Temperatures above the table maximum (2000 F = ~1366.5 K) are capped at
    the 2000 F value (0.402); temperatures below the minimum (70 F = ~294.3 K)
    return the 70 F value (0.294).
    """
    T = (T - 273.15) * 9.0 / 5.0 + 32.0  # K -> deg F
 
    if T >= _TEMPS_F[-1]:
        return _NU[-1]
    if T <= _TEMPS_F[0]:
        return _NU[0]
 
    for i in range(len(_TEMPS_F) - 1):
        t0, t1 = _TEMPS_F[i], _TEMPS_F[i + 1]
        if t0 <= T <= t1:
            frac = (T - t0) / (t1 - t0)
            return _NU[i] + frac * (_NU[i + 1] - _NU[i])
 
def calc_bending_stress(t_BW, w_chan, dp): # FIX ME AND ADD MOD WEIGHTED YIELD 
    """
    IMPORTANT: this used a simply supported case to caculate max stress
    THis is not really valid but it is conservative. The max stresss location is at the center of the channel here, 
    """ 

    stress = (3/4) * (dp * w_chan**2) / (t_BW**2)

    return stress

def calc_bending_stress_sharp(t_BW, w_chan, dp, thw, tcw, num_cells=20):
    """
    Alec Note: 
    My derivation for these equations is written in overleaf. I have the pdf copy if you want to take a look. 
    It is basically jsut the AE323 bending equations word for word from the equations sheet. ALso not that the 
    max stress on the hot side is not necessarily at the max y bc of the mod weight. KEEP FOR NOW

    Calude Note: 
    Modulus-weighted bending stress in the base wall, treated as a simply
    supported beam under uniform net pressure dp.

    IMPORTANT: simply supported gives the max moment at mid-span (dp*w^2/8 per
    unit length). This is conservative for mid-span stress if the wall is really
    restrained by the ribs.

    Why "sharp": the wall is split into num_cells layers, each with its own
    E(T) from a linear temperature profile, so the neutral axis shifts and
    the stress on each face is scaled by the local modulus ratio.

    Conventions:
        - y is measured from the HOT face (y = 0 hot, y = t_BW cold).
        - dp = coolant pressure - hot-gas pressure (pushes the wall toward the
          hot side), so the hot face is in tension and the cold face is in
          compression.
        - The beam width L cancels, so each cell is taken per unit width.

    Returns:
        (sigma_hot, sigma_cold): signed stresses at the hot and cold faces,
        hot > 0 (tension), cold < 0 (compression).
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

    # Max moment per unit width: dp * w^2 / 8 # LOOK AT ME !!!!!!!!!!!!!!!!!!!!
    M_max = dp * w_chan**2 / 8

    # Distances from the neutral axis to each face
    y_dist_hot = y_star
    y_dist_cold = t_BW - y_star

    # Face stress = (E_face/E_ref) * M * y / I*, using the outermost cells
    sigma_hot = E_ratios[0] * M_max * y_dist_hot / Idenom
    sigma_cold = -E_ratios[-1] * M_max * y_dist_cold / Idenom

    return sigma_hot, sigma_cold


def calc_thermal_stress_inco(T): # CHAT NOT SURE ABOUT THIS ONE
    """
    Assume that the whole inner liner is the same temp and perfectly constrained 
    sigma_theta theta is -E alpha dT (negative bc compressive)
    """

    alpha = get_inco_cte(T)
    E = get_inco_modulus(T)

    hoop = -E*alpha*(T-300) # assuming T ambient is 300 k

    return hoop 


def calc_thermal_stress_inco_sharp(ti, t0, ri, ro):
    """
    Thermoelastic stress solution for a hollow cylinder
    with a linear radial temperature gradient.

    Assumptions:
        - Constant material properties evaluated at Tav
        - Outer radius constrained: u(ro) = 0
        - Inner surface traction-free: sigma_r(ri) = 0
        - Stress-free reference temperature = room temperature

    Returns
    -------
    radiali, hoopi, radialo, hoopo : float
        Radial and hoop stresses at the inner and outer radii [Pa]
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

    # Evaluate at inner and outer radii
    radiali = sigma_r(ri)
    hoopi = sigma_theta(ri)

    radialo = sigma_r(ro)
    hoopo = sigma_theta(ro)

    return radiali, hoopi, radialo, hoopo



def calc_axial_stress(P_chammber, A_cross, r_inner, t_BW, h_fin, w_fin, n_chans, t_closure): 
    """
    A_cross is the cross sectional area of the inner area with hot gas in it
    """

    A_inner = np.pi*((r_inner + t_BW)**2 - (r_inner)**2)
    A_fins = (h_fin * w_fin) * (n_chans)
    rc_inner = r_inner + h_fin + t_BW
    A_closure = np.pi*((rc_inner + t_closure)**2 - (rc_inner)**2)

    Atot = A_inner + A_fins + A_closure 

    stress = (P_chammber * A_cross) / (Atot)

    return stress

def calc_combined_stress(hot_lis, cold_lis):

    """

    s_bend_h, s_bend_c = calc_bending_stress_sharp(t_BW, w_chan, dp, thw, tcw, num_cells=20) # correct signs, hot + and cold -
    radiali, hoopi, radialo, hoopo = calc_thermal_stress_inco_sharp(ti, t0, ri, ro, T_room=293.15) # radial inner is zero, both hoop neg, radial inner outer neg
    s_axial = calc_axial_stress(P_chammber, A_cross, r_inner, t_BW, h_fin, w_fin, n_chans, t_closure) 

    # correct signs for all 

    Arg #1: [stth, ..., ...]
    Stress element hot/inner: 
    stth = s_bend_h + hoopi
    srrh = radiali
    szzh = s_axial
    hot_lis = [srrh, stth, szzh]

    Arg #2: [sttx, ..., ...]
    Stress element cold/outer: 
    sttc = s_bend_c + hoopo
    srrc = radialo
    szzc = s_axial
    cold_lis = [srrc, sttc, szzc]

    #Combined Stress = VonMises

    """ 

    def vm(r, h, z):
        return np.sqrt(0.5*((r-h)**2 + (h-z)**2 + (z-r)**2))

    comb_hot = vm(hot_lis[0], hot_lis[1], hot_lis[2])
    comb_cold = vm(cold_lis[0], cold_lis[1], cold_lis[2])

    return comb_hot, comb_cold

# funcs for plotting data value as f of temp

def plot_yield_curve718():

    Tlis = np.linspace(300, 1260+270, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_yield(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 Yield Strength vs Temperature")
    plt.ylabel("Yeild Strength in Pa")
    plt.xlabel("Temperature in Kelvin")
    plt.show()

def plot_modulus_curve718():

    Tlis = np.linspace(300, 1500, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_modulus(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 Modulus vs Temperature")
    plt.ylabel("Modulus in Pa")
    plt.xlabel("Temperature in Kelvin")
    plt.show()


def plot_cte_curve718():

    Tlis = np.linspace(300, 1500, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_cte(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 CTE vs Temperature")
    plt.ylabel("CTE")
    plt.xlabel("Temperature in Kelvin")
    plt.show()

def plot_v_curve718():

    Tlis = np.linspace(300, 1500, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_v(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 v ratio vs Temperature")
    plt.ylabel("v")
    plt.xlabel("Temperature in Kelvin")
    plt.show()

# plotting functions for other mat props 


# also look at channel fin buckling. However, I think chan doghouse is most likey failure point - verify this tho !!

#plot_modulus_curve718() #NEEDS FIXING - linear section at end has wrong looking slope 
#plot_yield_curve718()   #NEEDS FIXING - linear section at end has wrong looking slope 
#plot_cte_curve718()    # DATA DOES NOT EXTEND INTO OUR OPERATING REGION 
#plot_v_curve718()      # DATA DOES NOT EXTEND INTO OUR OPERATING REGION 






