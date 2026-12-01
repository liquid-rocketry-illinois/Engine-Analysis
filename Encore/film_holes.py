"""
coolant_holes.py - size holes that bleed coolant out of the regen channels (e.g. film cooling holes)

You give a list of holes as (axial location x [m], mass flow out of the hole [kg/s]). For each hole
this finds the channel pressure and coolant density at that station from the existing channel model,
takes the pressure difference to whatever is on the other side of the hole, and sizes the hole with
the sharp-edged orifice equation:

    mdot = Cd * A * sqrt(2 * rho * dP)    ->    A = mdot / (Cd * sqrt(2 * rho * dP))

USAGE (in main.py, after Encore is built)
-----
    from coolant_holes import size_coolant_holes, print_hole_table
    holes = [(0.050, 0.5e-3),     # (x [m], mdot out of ONE hole [kg/s])
             (0.120, 0.3e-3)]
    table = size_coolant_holes(Encore, holes, Cd=0.61)
    print_hole_table(table)

If you already have a setup + result from a solver run (with the same holes in engine.mdot_drops),
call size_holes_from_result(setup, result, holes) directly instead of re-solving.

ASSUMPTIONS
-----------
1. One hole per channel at each listed x (holes_per_channel=1 by default). The hole mdot is therefore
   the coolant removed from ONE channel, which is exactly what engine.mdot_drops already means
   (kg/s per channel). Set holes_per_channel > 1 if a channel has several identical holes at the same
   station; the flow is split evenly between them.
2. The hole exits into the combustion chamber/nozzle (film cooling), so the downstream pressure is the
   LOCAL HOT-GAS STATIC PRESSURE from the isentropic model (setup.p_gas). Pass
   back_pressure=<float in Pa> for a fixed value instead (e.g. 101325 for dumping to ambient), or an
   array the length of setup.x.
3. Channel pressure and coolant temperature at the hole come from the steady, axially insulated solver
   (solve_insulated) for the chosen case ("nominal" by default). The channel pressure trace is the
   model's own: pinned at P0*(1 + inj_stiffness) at the injector end and built up through the
   Darcy-Weisbach channel losses toward the exit (see engine_setup.coolant_pressure_profile).
4. Reduced downstream flow IS accounted for: the holes are fed into the model as mdot_drops before
   solving, so every station between a hole and the injector carries less coolant. That changes the
   velocities, the channel pressure loss, the coolant temperature rise, and therefore the pressure and
   density at every other hole. Each hole snaps to the nearest station (same as mdot_drops).
5. Static channel pressure is used as the upstream pressure (channel dynamic head ignored; the hole is
   assumed to be drilled through the channel wall, i.e. crossflow, so the dynamic head is not
   recovered). Coolant density is 70% IPA at the local bulk temperature (rho_ipa70).
6. Incompressible liquid, Cd constant (0.61 is the textbook sharp-edged value for L/D small; short
   drilled holes with L/D ~ 1-4 are often closer to 0.7-0.8, so check against your geometry/flow test).
   Cavitation and two-phase flow in the hole are NOT modelled. Each hole gets a "flashes" flag, True
   when the coolant temperature is above the saturation temperature at the back pressure
   (T_sat_coolant), meaning the jet will boil as it leaves and the sizing is less trustworthy.
"""

import copy

import numpy as np

from HeatTransferFunct import rho_ipa70, T_sat_coolant

CD_SHARP_EDGE = 0.61


def orifice_area(mdot, rho, dP, Cd=CD_SHARP_EDGE):
    """Sharp-edged orifice area [m^2] for mass flow mdot [kg/s], density rho [kg/m^3], drop dP [Pa]."""
    if dP <= 0:
        raise ValueError(f"Pressure difference across the hole is {dP:.1f} Pa; coolant would not flow out.")
    return mdot / (Cd * np.sqrt(2.0 * rho * dP))


def size_holes_from_result(setup, result, holes, Cd=CD_SHARP_EDGE, back_pressure=None, holes_per_channel=1):
    """Size every hole from an already solved model.

    setup         : EngineSetup from engine_setup.build_setup (must have been built with the holes in
                    engine.mdot_drops, otherwise the downstream flow reduction is missing)
    result        : one case's result dict from a solver (needs "P_chan" and "T_inf")
    holes         : list of (x [m], mdot out of one hole [kg/s])
    Cd            : discharge coefficient
    back_pressure : None -> local hot-gas static pressure; float -> fixed Pa; array -> Pa per station
    holes_per_channel : identical holes per channel at each station (mdot is per hole either way)

    Returns a list of dicts, one per hole, in the order given.
    """
    x = setup.x
    P_chan = np.asarray(result["P_chan"], float)
    T_inf = np.asarray(result["T_inf"], float)

    if back_pressure is None:
        p_back = np.asarray(setup.p_gas, float)
    elif np.isscalar(back_pressure):
        p_back = np.full(len(x), float(back_pressure))
    else:
        p_back = np.asarray(back_pressure, float)

    table = []
    for x_hole, mdot_hole in holes:
        idx = int(np.argmin(np.abs(x - x_hole)))
        rho = float(rho_ipa70(T_inf[idx]))
        dP = P_chan[idx] - p_back[idx]
        A = orifice_area(mdot_hole, rho, dP, Cd)
        table.append({
            "x_requested": x_hole, "x_station": float(x[idx]), "index": idx,
            "mdot_hole": mdot_hole, "holes_per_channel": holes_per_channel,
            "P_chan": float(P_chan[idx]), "P_back": float(p_back[idx]), "dP": float(dP),
            "T_coolant": float(T_inf[idx]), "rho": rho, "Cd": Cd,
            "CdA": Cd * A, "A": A, "D": np.sqrt(4.0 * A / np.pi),
            "mdot_chan_after": float(setup.mdot_chan[idx]),   # per-channel flow left at this station
            "flashes": bool(T_inf[idx] > T_sat_coolant(p_back[idx])),
        })
    return table


def size_coolant_holes(engine, holes, Cd=CD_SHARP_EDGE, back_pressure=None, holes_per_channel=1,
                       case="nominal", chamber_geo=None):
    """Run the channel model with the holes bleeding coolant, then size each hole.

    engine : EncoreHeatTransfer.Engine (not modified - a copy gets the holes as mdot_drops)
    holes  : list of (x [m], mdot out of one hole [kg/s])
    case   : "nominal", "worst" or "best" (Nu / Bartz scaling from EncoreHeatTransfer.CASES)
    chamber_geo : parsed contour; read from engine.contour_file_name if None

    Returns (table, setup, result). See size_holes_from_result for the table and other arguments.
    """
    # imported here so the sizing math above can be used without the full solver stack
    import os
    from contour_parser import parse_contour
    from engine_setup import build_setup
    from EncoreHeatTransfer import solve_insulated, CASES

    if chamber_geo is None:
        path = engine.contour_file_name
        if not os.path.isabs(path):
            path = os.path.join(os.path.dirname(os.path.abspath(__file__)), path)
        chamber_geo = parse_contour(path)

    eng = copy.copy(engine)
    # mdot_drops is kg/s removed per channel: every hole in a channel at that station adds up
    eng.mdot_drops = [(x_h, m_h * holes_per_channel) for x_h, m_h in holes]

    setup = build_setup(eng, chamber_geo)
    result = solve_insulated(setup, nu_scale=CASES[case]["nu_scale"], bartz_scale=CASES[case]["bartz_scale"])
    table = size_holes_from_result(setup, result, holes, Cd=Cd, back_pressure=back_pressure,
                                   holes_per_channel=holes_per_channel)
    return table, setup, result


def print_hole_table(table):
    psi, inch = 6894.76, 0.0254
    print("\n--- Coolant hole sizing (sharp-edged orifice) ---")
    print(f"{'x [mm]':>8} {'mdot [g/s]':>11} {'P_chan [psi]':>13} {'P_back [psi]':>13} {'dP [psi]':>9} "
          f"{'rho':>6} {'CdA [mm^2]':>11} {'A [mm^2]':>9} {'D [mm]':>7} {'D [in]':>7}")
    for h in table:
        print(f"{h['x_station']*1e3:8.1f} {h['mdot_hole']*1e3:11.4f} {h['P_chan']/psi:13.1f} "
              f"{h['P_back']/psi:13.1f} {h['dP']/psi:9.1f} {h['rho']:6.0f} {h['CdA']*1e6:11.5f} "
              f"{h['A']*1e6:9.5f} {h['D']*1e3:7.3f} {h['D']/inch:7.4f}"
              + ("  WARNING: coolant flashes at back pressure" if h["flashes"] else ""))
