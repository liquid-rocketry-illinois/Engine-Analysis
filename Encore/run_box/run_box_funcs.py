# Functions used by run_box.py (run_box/ folder; it needs the Encore folder on the path for main and encore/)
#
# The run box solves, for a pair of tank pressures (fuel Ptf, oxidizer Pto), the chamber pressure and the
# two propellant flows that satisfy all three at once:
#     Pc = m_total * c* / At                                   (the throat)
#     Pc = Ptf - (feed line + regen channels + injector) fuel losses
#     Pc = Pto - (feed line + injector) oxidizer losses
# then the thrust at that point.
#
# FILM COOLING (same film design as main.py, film_design.json / the film inputs):
#   - A fixed fraction of the fuel goes to film: F_HOLES out through the wall holes (it leaves the
#     channels on the way to the injector) and F_INJ as the injector wall film. The fractions are held
#     at the design values across the run box (the holes are orifices fed from the channel; over a +-5 %
#     tank pressure box their share of the fuel changes very little).
#   - The fuel injector only passes the fuel that reaches it: core fuel + injector film = mdf*(1 - F_HOLES).
#     Its CdA is sized so that flow gives main.inj_stiffness at the design point (as main.py assumes).
#   - The channel pressure drop is the average channel's, with the hole bleed in it and the static
#     pressure regain at the holes (engine_setup.coolant_pressure_profile), coolant at T_inf_0.
#   - c* is the CORE gas (O/F = mdo / core fuel) times eta_c*, exactly how main.py sized the throat.
#   - Thrust: encore/performance.py, the same two-stream model main.py prints (core + unburned film,
#     eta_c* applied, the FIXED nozzle area ratio of the contour, sea level = vacuum - p_amb * A_exit).
#   - Safety factor (calc_min_sf): the engine re-solved at the point's chamber pressure, core O/F (CEA)
#     and fuel flow, film flows scaled with the fuel, WORST case (Bartz x1.3, Nu x0.9), every kind of
#     channel; the lowest yield / von Mises of the hot and cold wall anywhere.

from dataclasses import replace

import numpy as np

from encore.combustion import cea_object
from encore.contour_parser import parse_contour
from encore.engine_setup import with_coolant_drops, coolant_pressure_profile
from encore.performance import engine_performance
from main import (ofratio, m_dot, chamber_pressure, inj_stiffness, eta_c_star, ambient_pressure,
                  mdot_fuel, film_pct_injector, film_hole_rows, n_channels, CONTOUR_PATH, g0)

Cd = 0.7

# film fractions of the fuel (design values, held across the run box)
F_INJ = film_pct_injector / 100
F_HOLES = sum(r[1] for r in film_hole_rows) / 100
F_FILM = F_INJ + F_HOLES
T_FILM = 415.0      # K, film vapor temperature (liquid surface temperature main.py's film model finds)

# design flows: these are main.py's (ofratio is the CORE O/F when main.ofratio_is_core)
MD_F_NOM = mdot_fuel
MD_OX_NOM = m_dot - mdot_fuel

# fixed nozzle geometry
_geo = parse_contour(CONTOUR_PATH)
A_THROAT = _geo["A_t"]
A_EXIT = _geo["A"][-1]
EPS = A_EXIT / A_THROAT

_cea = cea_object()


# create functions to find the necessary tank press at nominal conditions.

def calc_nom_f_tp(Pc_des, md_des, setup):
    """Fuel tank pressure at the design point. md_des = ALL the fuel (core + film) into the channels."""
    dp1 = get_dp_inj_f(md_des)          # injector dP (on the fuel that reaches the injector)
    dp2 = get_dp_feed_f(md_des)         # feed line dP
    dp3 = get_dp_chans(md_des, setup)   # regen channel dP (with the film holes)
    return (dp1 + dp2 + dp3) + Pc_des


def calc_nom_ox_tp(Pc_des, md_des):
    dp1 = get_dp_inj_ox(md_des)   # inj dp
    dp2 = get_dp_feed_ox(md_des)  # feedline dp
    return (dp1 + dp2) + Pc_des

# set up 3 equations for mdot -------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------

def calc_pc1(mdf, mdo, cstar, At):
    return ((mdo + mdf) * cstar) / At


def calc_pc2(Ptf, dp_chan, dp_feed, dp_inj):  # input fuel line dps
    return Ptf - (dp_chan + dp_feed + dp_inj)


def calc_pc3(Pto, dp_feed, dp_inj):  # input ox line dps
    return Pto - (dp_feed + dp_inj)


def calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff):
    """
    design mdot through the injector
    design injector cd
    density of fuel or ox
    design chamber pressure
    injector stiffness

    CdA of the injector at these parameters
    """
    Ainj = (md_nom) / (Cd * (2 * rho * (stiff * Pc_design)) ** 0.5)
    return Ainj * Cd


def get_dp_feed_ox(md):  # jsut a guess for now
    # define these inside the function only [SI]
    rho = 1140
    A = 2.81 / 10000
    Dh = 2.81 / 10000
    f = 0.023  # FIX ME !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    L = 0.5  # meter
    return (md / (rho * A)) ** 2 * (f) * ((rho * L) / (2 * Dh))


def get_dp_feed_f(md):  # jsut a guess for now. md = all the fuel (the feed line carries the film fuel too)
    # define these inside the function only [SI]
    rho = 786
    A = 2.81 / 10000
    Dh = 2.81 / 10000
    f = 0.023  # FIX ME
    L = 1  # meter
    return (md / (rho * A)) ** 2 * (f) * ((rho * L) / (2 * Dh))


def get_dp_inj_f(md):
    """Fuel injector dP for a TOTAL fuel flow md: the injector only sees md*(1 - F_HOLES) (core fuel and
    the injector film), the rest left through the wall holes. Sized for main.inj_stiffness at design."""
    rho = 785
    md_inj_nom = MD_F_NOM * (1 - F_HOLES)
    CdA = calc_CdAinj(md_inj_nom, Cd, rho, chamber_pressure, inj_stiffness)
    return (1 / (2 * rho)) * (md * (1 - F_HOLES) / CdA) ** 2


def get_dp_inj_ox(md):
    rho = 1140
    CdA = calc_CdAinj(MD_OX_NOM, Cd, rho, chamber_pressure, inj_stiffness)
    return (1 / (2 * rho)) * (md / CdA) ** 2


def core_of(mdf, mdo):
    """O/F of the core gas: the oxidizer burns with the fuel that is not film."""
    return mdo / (mdf * (1 - F_FILM))


def calc_cstar(Pc, mdf, mdo):
    """eta_c* x CEA c* of the CORE gas - how main.py sized the throat."""
    return eta_c_star * _cea.get_Cstar(Pc, core_of(mdf, mdo))


def calc_performance(p_c, mdf, mdo):
    """Thrust and Isp at one run box point: encore/performance.py two-stream model (core + unburned film),
    eta_c* applied, fixed nozzle area ratio EPS. Returns its dict (F_vac, F_sl, Isp_vac, Isp_sl, ...)."""
    mdot = mdf + mdo
    return engine_performance(_cea, p_c, EPS, A_EXIT, ambient_pressure, mdot, core_of(mdf, mdo), mdo / mdf,
                              F_FILM * mdf, T_FILM, eta_c_star, g0)


def calc_min_sf_cases(p_c, mdf, mdo, cases=("worst", "nominal", "best")):
    """{case: (minimum SF, x [m] where it is)} at one run box point, for the worst / nominal / best cases
    (encore/heat_transfer.py CASES: Bartz x1.3 / 1.0 / 0.7, Nu x0.9 / 1.0 / 1.1). SF = the lowest yield /
    von Mises of the hot and cold wall, every kind of channel. The engine is rebuilt once at chamber
    pressure p_c with the core gas at the point's core O/F; each case then gets its own film and solve."""
    import contextlib
    import io
    import main
    from encore.engine_setup import build_setup
    from encore.film_cooling import make_film_rows
    from encore.film_layout import layout_score
    with contextlib.redirect_stdout(io.StringIO()):
        cea = main.run_cea(core_of(mdf, mdo), pc=p_c)
        eng = main.make_engine(cea, rows=[], of_overall=mdo / mdf)
        eng.P0, eng.mdot_true = p_c, mdf + mdo
        base = build_setup(eng, _geo)
    rows = make_film_rows(mdf, film_pct_injector, film_hole_rows, main.film_holes_per_row)
    out = {}
    for case in cases:
        sc, sf = layout_score(base, rows, main.film_params, n_channels, main.t_closure, case=case,
                              channel=main.film_channel, mdot_fuel=mdf)
        out[case] = (sc[0], float(base.x[int(np.argmin(sf))]))
    return out


def calc_min_sf(p_c, mdf, mdo):
    """Worst case minimum SF and where it is (see calc_min_sf_cases)."""
    return calc_min_sf_cases(p_c, mdf, mdo, cases=("worst",))["worst"]


def calc_thrust(p_c, mdf, mdo):
    """Sea-level thrust [N] at one run box point (see calc_performance)."""
    return calc_performance(p_c, mdf, mdo)["F_sl"]

#------------------------------------------------------------------------------------------------------------------------------------------------------
# dp in the regen channels, with the film holes
#------------------------------------------------------------------------------------------------------------------------------------------------------

def channel_setup(mdot_total, setup):
    """The average channel for a total fuel flow: inlet flow mdot_total / n_channels, every row of holes
    bleeding its share (row % of the fuel / n_channels), the film fractions held at the design values."""
    drops = [(x, pct / 100 * mdot_total / n_channels) for x, pct, *_ in film_hole_rows]
    return with_coolant_drops(replace(setup, mdot_chan_in=mdot_total / n_channels), drops)


def get_dp_chans(mdot_total, setup, T_inf=None, return_profile=False):  # input total fuel mdot
    """Pressure drop across the regen channels [Pa] (friction minus the regain at the holes) at the given
    total fuel flow, coolant at T_inf (default the inlet temperature T_inf_0, cold = conservative)."""
    mdot_arr = np.asarray(mdot_total, float)
    if np.any(mdot_arr <= 0):
        raise ValueError("mdot_total must be positive")
    N = setup.N
    T = np.broadcast_to(np.asarray(setup.T_inf_0 if T_inf is None else T_inf, float), (N,)).copy()

    def one(m):
        P, loss, _ = coolant_pressure_profile(channel_setup(m, setup), T)
        return loss, P - P[0]

    if mdot_arr.ndim == 0:
        dp, profile = one(float(mdot_arr))
    else:
        out = [one(float(m)) for m in mdot_arr]
        dp, profile = np.array([o[0] for o in out]), np.array([o[1] for o in out])
    return (dp, profile) if return_profile else dp
