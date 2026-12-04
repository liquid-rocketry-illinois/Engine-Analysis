"""
Coolant properties: 70 % IPA / 30 % water BY VOLUME (= 64.7 % IPA by mass), all temperature
dependent (T in K, SI units out).

    rho_ipa70, cp_ipa70, mu_ipa70, k_ipa70   bulk liquid properties of the mixture
    T_sat_coolant(P)                         boiling temperature at pressure P (scalar, exact)
    T_sat_coolant_fast(P)                    the same from a table (vectorized, for the film model)
    h_fg_coolant(T)                          latent heat of vaporization [J/kg]
    IPA_MASS_FRACTION, MW_COOLANT_VAPOR, CP_COOLANT_VAPOR   coolant vapor constants (film model)
"""

import numpy as np

# ---- composition: 70 / 30 by volume at 20 C (rho IPA 786, water 998 kg/m^3) ----
IPA_MASS_FRACTION = 0.7 * 786 / (0.7 * 786 + 0.3 * 998)                     # = 0.647
MW_IPA, MW_WATER = 60.095, 18.015                                            # g/mol
MW_COOLANT_VAPOR = 1.0 / (IPA_MASS_FRACTION / MW_IPA + (1 - IPA_MASS_FRACTION) / MW_WATER)   # ~32.9 g/mol
# vapor cp, mass weighted (IPA ~2.05, water ~1.98 kJ/kg-K around 400-500 K)
CP_COOLANT_VAPOR = IPA_MASS_FRACTION * 2050.0 + (1 - IPA_MASS_FRACTION) * 1980.0


def h_fg_coolant(T):
    """Latent heat of vaporization [J/kg] at T [K]: Watson's correlation for each component from its
    normal boiling point value (IPA 663 kJ/kg at 355.4 K, water 2257 kJ/kg at 373.15 K), mass weighted.
    Goes to zero at the IPA critical temperature (508.3 K)."""
    def watson(dh_b, Tb, Tc):
        return dh_b * (max(1 - T / Tc, 1e-6) / (1 - Tb / Tc)) ** 0.38
    return (IPA_MASS_FRACTION * watson(663e3, 355.4, 508.3)
            + (1 - IPA_MASS_FRACTION) * watson(2257e3, 373.15, 647.1))


# ---- thermal conductivity ----
def k_ipa(T):
    """Pure IPA thermal conductivity [W/m-K]: table interpolation, linear extrapolation outside it."""
    temps = [291.5, 294.3, 297.0, 299.8, 302.6, 305.4, 308.1, 310.9, 313.7, 316.5, 319.3]
    ks = [0.1357, 0.1351, 0.1346, 0.1340, 0.1334, 0.1328, 0.1323, 0.1318, 0.1312, 0.1307, 0.1301]
    if 291.5 <= T <= 319.3:
        k = np.interp(T, temps, ks)
    elif T < 291.5:
        k = 0.1357 + (291.5 - T) * (0.1357 - 0.1351) / (294.3 - 291.5)
    else:
        k = 0.1301 - (T - 319.3) * (0.1307 - 0.1301) / (319.3 - 316.5)
    return k


def k_water(T):
    """Water thermal conductivity [W/m-K]. Held at 0.68 above 383.15 K."""
    if T < 383.15:
        T_star = T / 300
        ci = [1.663, -1.7781, 1.1567, -0.432115]
        di = [-1.15, -3.4, -6.0, -7.6]
        k = 0
        for i in range(4):
            k += ci[i] * T_star**di[i]
        return k
    return 0.68


def k_ipa70(T):
    """Mixture thermal conductivity [W/m-K], Li mixing rule (phi = volume fraction)."""
    phi_w = 0.3
    phi_IPA = 0.7
    k_w = k_water(T)
    k_IPA = k_ipa(T)
    k_w_IPA = (2 * k_w * k_IPA) / (k_w + k_IPA)
    return (phi_w**2) * k_w + 2 * phi_w * phi_IPA * k_w_IPA + (phi_IPA**2) * k_IPA


# ---- density and specific heat ----
def rho_ipa70(T):
    return -0.853 * T + 1122                                   # kg/m^3


def cp_ipa70(T):
    return 5639 - 19.4 * T + 0.0421 * T**2                     # J/kg-K


# ---- viscosity: Andrade fit  mu = A*exp(B/T)  to measured 70 % IPA data ----
_MU_DATA = np.array([3.59e-3, 2.97e-3, 2.48e-3, 2.10e-3, 1.80e-3,
                     1.55e-3, 1.35e-3, 1.19e-3, 1.05e-3])            # Pa-s
_T_DATA = np.array([293.15, 298.15, 303.15, 308.15, 313.15,
                    318.15, 323.15, 328.15, 333.15])                 # K
_B, _lnA = np.polyfit(1.0 / _T_DATA, np.log(_MU_DATA), 1)            # ln(mu) = ln(A) + B/T
_A = np.exp(_lnA)


def mu_ipa70(T):
    """Dynamic viscosity [Pa-s], floored at 2e-4."""
    mu = _A * np.exp(_B / T)
    return max(mu, 2e-4)


# ---- saturation temperature ----
def T_sat_coolant(P, Tc=508.3, Pc=4.764e6, omega=0.665):
    """
    Saturation (boiling) temperature [K] of the coolant at pressure P [Pa].

    Lee-Kesler vapor-pressure correlation with isopropanol's critical constants
    (Tc = 508.3 K, Pc = 4.764 MPa, acentric factor 0.665). For IPA/water mixtures this is
    the conservative choice: IPA is the lower-boiling component, and the 70/30 mixture's
    bubble point sits close to pure IPA's (the IPA-water azeotrope is at 87 wt% IPA).
    Above the critical pressure there's no boiling in the usual sense; Tc is returned.
    Check: 1 atm -> ~355 K (IPA boils at 355.4 K).
    """
    if P >= Pc:
        return Tc

    def ln_pr(T):
        Tr = T / Tc
        f0 = 5.92714 - 6.09648 / Tr - 1.28862 * np.log(Tr) + 0.169347 * Tr**6
        f1 = 15.2518 - 15.6875 / Tr - 13.4721 * np.log(Tr) + 0.43577 * Tr**6
        return f0 + omega * f1

    lo, hi = 200.0, Tc
    target = np.log(P / Pc)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if ln_pr(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_TSAT_LNP = np.linspace(np.log(10.0), np.log(4.764e6), 400)
_TSAT_T = np.array([T_sat_coolant(np.exp(lp)) for lp in _TSAT_LNP])


def T_sat_coolant_fast(P):
    """T_sat_coolant from a table in ln(P) (within ~0.05 K of it), scalar or array. 10 Pa to Pc."""
    out = np.interp(np.log(np.clip(P, 10.0, 4.764e6)), _TSAT_LNP, _TSAT_T)
    return out if np.ndim(out) else float(out)
