"""
Thrust and Isp, with the film coolant accounted for.

    engine_performance(...) -> dict      print_performance(perf)

TWO STREAMS
    core : the oxidizer and the fuel that burns, at the core O/F. CEA vacuum Isp at the nozzle's area ratio.
    film : the film coolant (injector film + wall holes). A liquid film mostly does not burn, so it is
           taken as coolant vapor at its liquid surface temperature T_film, expanded isentropically to the
           exit pressure (ideal gas, cp and molar mass of the 70/30 IPA/water vapor). This is the
           conservative end: in reality part of the film mixes and burns.
    Isp_vac = (m_core Isp_core + m_film Isp_film) / m_total          (pressure matched streamtubes)

REAL vs IDEAL
    The throat is sized with c* = eta_c* x c*_ideal (main.py), so Pc*At = m_dot*eta_c**c*_ideal and the
    thrust Cf*Pc*At is eta_c* times the ideal thrust (Cf is taken as ideal):
        F_vac = eta_c* * Isp_vac * g0 * m_dot          F_sea_level = F_vac - p_amb * A_exit
    (Before this module, main.py used the IDEAL Isp with the eta_c* throat, which overstated the thrust
    by 1/eta_c*.)
"""

import numpy as np

from .coolant_props import CP_COOLANT_VAPOR, MW_COOLANT_VAPOR


def vapor_isp_vac(T, p_c, p_e, cp=CP_COOLANT_VAPOR, MW=MW_COOLANT_VAPOR, g0=9.81):
    """Vacuum Isp [s] of an ideal gas at T [K], p_c expanded to p_e (velocity + exit pressure term)."""
    R = 8314.46 / MW
    g = cp / (cp - R)
    T_e = T * (p_e / p_c) ** ((g - 1) / g)
    v_e = np.sqrt(2 * cp * (T - T_e))
    return (v_e + R * T_e / v_e) / g0


def engine_performance(cea_obj, p_c, eps, A_exit, p_amb, m_dot, of_core, of_overall, m_film, T_film,
                       eta_c_star, g0=9.81):
    """Vacuum and sea level thrust / Isp.

    cea_obj    : encore.combustion.cea_object()
    p_c, eps   : chamber pressure [Pa] and the nozzle's area ratio (fixed geometry)
    A_exit     : nozzle exit area [m^2]
    m_dot      : total propellant flow [kg/s]; m_film = film coolant part of it [kg/s]
    of_core    : O/F of the core stream; of_overall: O/F of everything (for the ideal comparison)
    T_film     : film vapor temperature [K] (liquid surface temperature)
    """
    isp_core = cea_obj.get_Isp(Pc=p_c, MR=of_core, eps=eps)
    isp_mixed = cea_obj.get_Isp(Pc=p_c, MR=of_overall, eps=eps)
    p_e = p_c / cea_obj.get_PcOvPe(Pc=p_c, MR=of_core, eps=eps)
    isp_film = vapor_isp_vac(T_film, p_c, p_e, g0=g0) if m_film > 0 else 0.0
    m_core = m_dot - m_film
    isp_vac = (m_core * isp_core + m_film * isp_film) / m_dot

    def thrusts(isp):
        f_vac = eta_c_star * isp * g0 * m_dot
        f_sl = f_vac - p_amb * A_exit
        return f_vac, f_sl, f_vac / (m_dot * g0), f_sl / (m_dot * g0)

    out = {"isp_core_ideal": isp_core, "isp_film_ideal": isp_film, "isp_vac_ideal": isp_vac,
           "m_core": m_core, "m_film": m_film, "T_film": T_film, "p_e": p_e, "eta_c_star": eta_c_star,
           "of_core": of_core, "of_overall": of_overall}
    out["F_vac"], out["F_sl"], out["Isp_vac"], out["Isp_sl"] = thrusts(isp_vac)
    out["F_vac_mixed"], out["F_sl_mixed"], out["Isp_vac_mixed"], out["Isp_sl_mixed"] = thrusts(isp_mixed)
    return out


def print_performance(p):
    print("\n--- Performance (film cooled, two streams; eta_c* applied) ---")
    print(f"Core stream:  {p['m_core']:.4f} kg/s at O/F {p['of_core']:.3f}, ideal vacuum Isp {p['isp_core_ideal']:.1f} s")
    if p["m_film"] > 0:
        print(f"Film stream:  {p['m_film']:.4f} kg/s of coolant vapor at {p['T_film']:.0f} K, "
              f"ideal vacuum Isp {p['isp_film_ideal']:.1f} s (does not burn - conservative)")
    print(f"Exit pressure {p['p_e']/1000:.1f} kPa; c* efficiency {p['eta_c_star']:.2f}")
    print(f"Vacuum thrust:     {p['F_vac']:8.1f} N   Isp {p['Isp_vac']:6.1f} s")
    print(f"Sea-level thrust:  {p['F_sl']:8.1f} N   Isp {p['Isp_sl']:6.1f} s")
    if p["m_film"] > 0:
        print(f"(If the film burned completely, at the overall O/F {p['of_overall']:.3f}: vacuum "
              f"{p['F_vac_mixed']:.1f} N, sea level {p['F_sl_mixed']:.1f} N - the real engine is in between)")
