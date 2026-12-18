"""
Inconel 718 wall material properties, all as functions of temperature T [K].

THERMAL     calculate_kc (conductivity), cp_inco (specific heat), RHO_INCO (density)
MECHANICAL  get_inco_yield, get_inco_modulus, get_inco_cte, get_inco_v (Poisson ratio)
LIMITS      MATERIAL_LIMIT_K (design limit used in the plots and the transient solver), SOLIDUS_K
CHECKS      plot_yield_curve718, plot_modulus_curve718, plot_cte_curve718, plot_v_curve718
"""

import numpy as np
from scipy.interpolate import PchipInterpolator

MATERIAL_LIMIT_K = 925.0        # wall temperature design limit [K]
SOLIDUS_K = 1537.65             # Inconel 718 solidus [K]
RHO_INCO = 8190.0               # kg/m^3, held at the cold value (mass is conserved)
_T_MELT = 1260 + 273            # K, the mechanical property functions raise above this


# =====================================================================================================
# Thermal properties
# =====================================================================================================
def calculate_kc(T_ref1, T_ref2, mat="Inco"):
    """Wall thermal conductivity [W/m-K] at the average of T_ref1 and T_ref2.
    Inconel 718: https://iopscience.iop.org/article/10.1088/1742-6596/1382/1/012175/pdf
    mat="Al" returns a constant 300 W/m-K aluminium alloy value."""
    T = (T_ref1 + T_ref2) / 2

    if mat == "Inco":
        Tlis = [298, 400, 500, 600, 700, 800, 1100, 1200, 1300, 1400]
        klis = [9.94, 11.59, 13.24, 14.91, 16.61, 18.34, 22.72, 23.61, 24.47, 25.32]

        if T <= Tlis[0]:            # below the table: hold the end value
            return klis[0]
        if T >= Tlis[-1]:           # above the table: hold the end value
            return klis[-1]
        for i in range(len(Tlis) - 1):          # linear interpolation
            T1, k1 = Tlis[i], klis[i]
            T2, k2 = Tlis[i + 1], klis[i + 1]
            if T1 <= T <= T2:
                return k1 + (k2 - k1) * (T - T1) / (T2 - T1)

    if mat == "Al":
        return 300


def cp_inco(T):
    """
    Specific heat of Inconel 718 [J/kg-K] at temperature T [K] (scalar or array).

    Source: J. Phys.: Conf. Ser. 1382 (2019) 012175, doi:10.1088/1742-6596/1382/1/012175
            (XXXV Siberian Thermophysical Seminar), Eqs. (1)-(3), fitted in J/(g K), x1000 here.
      298-800 K   : 0.362 + 2.118e-4 T
      800-900 K   : -0.946 + 2.95e-3 T - 1.379e-6 T^2
      1070-1361 K : 0.639 - 3.355e-6 T
    900-1070 K (solid-state phase transformation region, no fit given): linear bridge between
      the end values of Eq.(2) and Eq.(3); the transformation enthalpy is NOT included.
    Clamped to the end values outside 298-1361 K (solidus is 1537.65 K per the paper's Table 1).
    """
    T = np.clip(np.asarray(T, dtype=float), 298.0, 1361.0)

    c1 = lambda t: 1000.0 * (0.362 + 2.118e-4 * t)
    c2 = lambda t: 1000.0 * (-0.946 + 2.95e-3 * t - 1.379e-6 * t**2)
    c3 = lambda t: 1000.0 * (0.639 - 3.355e-6 * t)

    c900, c1070 = c2(900.0), c3(1070.0)
    bridge = c900 + (c1070 - c900) * (T - 900.0) / (1070.0 - 900.0)

    cp = np.where(T < 800.0, c1(T),
         np.where(T <= 900.0, c2(T),
         np.where(T < 1070.0, bridge, c3(T))))
    return cp if cp.ndim else float(cp)


# =====================================================================================================
# Mechanical properties
# =====================================================================================================
# Yield strength: https://www.hightempmetals.com/techdata/hitempInconel718data.php
_YIELD_T = np.array([93, 204, 316, 427, 538, 649, 760]) + 273.0                 # K
_YIELD = np.array([1172, 1124, 1096, 1076, 1096, 1027, 778]) * 1e6              # Pa
_yield_interp = PchipInterpolator(_YIELD_T, _YIELD, extrapolate=False)


def get_inco_yield(T):
    """Yield strength [Pa]. Constant below the data, linear ramp to ~0 at the melt limit above it."""
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")
    if T <= _YIELD_T[0]:
        return _YIELD[0]
    if T >= _YIELD_T[-1]:
        return float(np.interp(T, [_YIELD_T[-1], 1533], [_YIELD[-1], 1e6]))
    return float(_yield_interp(T))


# Young's modulus: (temp in C, modulus in GPa)
_E_TABLE = np.array([[21, 208], [93, 205], [204, 202], [316, 194], [427, 186], [538, 179],
                     [649, 172], [760, 162], [871, 127], [954, 78]], dtype=float)
_E_T = _E_TABLE[:, 0] + 273.15      # K
_E_PA = _E_TABLE[:, 1] * 1e9        # Pa
_E_AT_MELT = 1e9                    # Pa, placeholder floor at the melt limit (no data)
_E_interp = PchipInterpolator(_E_T, _E_PA, extrapolate=False)


def get_inco_modulus(T):
    """Young's modulus [Pa]. Constant below the data, linear ramp to a small floor at melt above it."""
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")
    if T <= _E_T[0]:
        return float(_E_PA[0])
    if T >= _E_T[-1]:
        return float(np.interp(T, [_E_T[-1], _T_MELT], [_E_PA[-1], _E_AT_MELT]))
    return float(_E_interp(T))


# Mean CTE referenced to 25 C: (temp in C, CTE in 1e-6 / degC)
_CTE_TABLE = np.array([[93, 12.8], [204, 13.5], [316, 13.9], [427, 14.2],
                       [538, 14.4], [649, 15.1], [760, 16.0]], dtype=float)
_CTE_T = _CTE_TABLE[:, 0] + 273.15      # K
_CTE = _CTE_TABLE[:, 1] * 1e-6          # 1/K
_CTE_interp = PchipInterpolator(_CTE_T, _CTE, extrapolate=False)


def get_inco_cte(T):
    """Mean coefficient of thermal expansion [1/K] from 25 C up to T. Held constant outside the data."""
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")
    if T <= _CTE_T[0]:
        return float(_CTE[0])
    if T >= _CTE_T[-1]:
        return float(_CTE[-1])
    return float(_CTE_interp(T))


# Poisson ratio: https://www.specialmetals.com/documents/technical-bulletins/inconel/inconel-alloy-718.pdf
_NU_T_F = [70, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1100, 1200,
           1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000]
_NU = [0.294, 0.291, 0.288, 0.280, 0.280, 0.275, 0.272, 0.273, 0.271, 0.272,
       0.271, 0.276, 0.283, 0.292, 0.306, 0.321, 0.331, 0.334, 0.341, 0.366, 0.402]


def get_inco_v(T):
    """Poisson's ratio. The table is in deg F; linear interpolation, end values held outside it."""
    T = (T - 273.15) * 9.0 / 5.0 + 32.0  # K -> deg F

    if T >= _NU_T_F[-1]:
        return _NU[-1]
    if T <= _NU_T_F[0]:
        return _NU[0]
    for i in range(len(_NU_T_F) - 1):
        t0, t1 = _NU_T_F[i], _NU_T_F[i + 1]
        if t0 <= T <= t1:
            frac = (T - t0) / (t1 - t0)
            return _NU[i] + frac * (_NU[i + 1] - _NU[i])


# =====================================================================================================
# Property curve checks
#   plot_modulus_curve718, plot_yield_curve718: the linear section at the end looks wrong (NEEDS FIXING)
#   plot_cte_curve718, plot_v_curve718: the data does not extend into our operating region
# =====================================================================================================
def _plot_curve(func, T_lo, T_hi, title, ylabel):
    import matplotlib.pyplot as plt
    Tlis = np.linspace(T_lo, T_hi, 20)
    plt.plot(Tlis, [func(T) for T in Tlis])
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xlabel("Temperature in Kelvin")
    plt.show()


def plot_yield_curve718():
    _plot_curve(get_inco_yield, 300, 1260 + 270, "Inconel 718 Yield Strength vs Temperature", "Yeild Strength in Pa")


def plot_modulus_curve718():
    _plot_curve(get_inco_modulus, 300, 1500, "Inconel 718 Modulus vs Temperature", "Modulus in Pa")


def plot_cte_curve718():
    _plot_curve(get_inco_cte, 300, 1500, "Inconel 718 CTE vs Temperature", "CTE")


def plot_v_curve718():
    _plot_curve(get_inco_v, 300, 1500, "Inconel 718 v ratio vs Temperature", "v")
