"""
film_holes.py - size holes that bleed coolant out of the regen channels (e.g. film cooling holes)

You give a list of holes as (axial location x [m], mass flow out of the hole [kg/s]). For each hole
this finds the channel pressure and coolant density at that station from the existing channel model,
takes the pressure difference to whatever is on the other side of the hole, and sizes the hole with
the sharp-edged orifice equation:

    mdot = Cd * A * sqrt(2 * rho * dP)    ->    A = mdot / (Cd * sqrt(2 * rho * dP))

USAGE
-----
    from encore.film_holes import size_coolant_holes, print_hole_table
    holes = [(0.050, 0.5e-3),     # (x [m], mdot out of ONE hole [kg/s])
             (0.120, 0.3e-3)]
    table, setup, result = size_coolant_holes(engine, holes, Cd=0.61)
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

from .constants import PSI_TO_PA, IN_TO_M
from .coolant_props import rho_ipa70, T_sat_coolant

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

    engine : engine_setup.Engine (not modified - a copy gets the holes as mdot_drops)
    holes  : list of (x [m], mdot out of one hole [kg/s])
    case   : "nominal", "worst" or "best" (Nu / Bartz scaling from heat_transfer.CASES)
    chamber_geo : parsed contour; read from engine.contour_file_name if None (give an absolute path,
                  or run from the folder holding the csv)

    Returns (table, setup, result). See size_holes_from_result for the table and other arguments.
    """
    # imported here so the sizing math above can be used without the full solver stack
    from .contour_parser import parse_contour
    from .engine_setup import build_setup
    from .heat_transfer import CASES
    from .thermal_network import solve_insulated

    if chamber_geo is None:
        chamber_geo = parse_contour(engine.contour_file_name)

    eng = copy.copy(engine)
    # mdot_drops is kg/s removed per channel: every hole in a channel at that station adds up
    eng.mdot_drops = [(x_h, m_h * holes_per_channel) for x_h, m_h in holes]

    setup = build_setup(eng, chamber_geo)
    result = solve_insulated(setup, nu_scale=CASES[case]["nu_scale"], bartz_scale=CASES[case]["bartz_scale"])
    table = size_holes_from_result(setup, result, holes, Cd=Cd, back_pressure=back_pressure,
                                   holes_per_channel=holes_per_channel)
    return table, setup, result


def _wall_at(setup, x):
    return float(np.interp(x, setup.x, setup.t_BW)) if setup is not None else np.nan


def print_hole_table(table, min_diameter=None, angle_deg=None, setup=None):
    """min_diameter [m]: flag holes smaller than this (e.g. the smallest hole you can print/drill).
    angle_deg, setup: the hole angle to the wall, and the setup for the wall thickness, so the length of
    the hole through the wall (t_BW / sin(angle)) and its L/D are printed."""
    psi, inch = PSI_TO_PA, IN_TO_M
    print(f"\n--- Film hole sizing (sharp-edged orifice, Cd = {table[0]['Cd'] if table else '-'}"
          + (f", holes {angle_deg:g} deg to the wall pointing downstream" if angle_deg else "") + ") ---")
    print(f"{'row':>12} {'holes':>6} {'x [mm]':>8} {'mdot [g/s]':>11} {'P_chan [psi]':>13} {'P_gas [psi]':>12} "
          f"{'dP [psi]':>9} {'rho':>6} {'A [mm^2]':>9} {'D [mm]':>7} {'D [in]':>7} {'L [mm]':>7} {'L/D':>5}")
    for h in table:
        warn = ""
        if h["flashes"]:
            warn += "  WARNING: coolant flashes at back pressure"
        if min_diameter is not None and h["D"] < min_diameter:
            warn += f"  WARNING: below the {min_diameter*1e3:.2f} mm minimum hole"
        L = _wall_at(setup, h["x_station"]) / np.sin(np.radians(angle_deg)) if angle_deg else np.nan
        print(f"{h.get('name', ''):>12} {h.get('n_holes', ''):>6} "
              f"{h['x_station']*1e3:8.1f} {h['mdot_hole']*1e3:11.4f} {h['P_chan']/psi:13.1f} "
              f"{h['P_back']/psi:12.1f} {h['dP']/psi:9.1f} {h['rho']:6.0f} "
              f"{h['A']*1e6:9.5f} {h['D']*1e3:7.3f} {h['D']/inch:7.4f} {L*1e3:7.2f} {L/h['D']:5.1f}" + warn)


def save_hole_layout(table, channels, angle_deg, setup, path):
    """One line per row of film holes: position, count, flow, diameter, angle, length through the wall,
    channel and gas pressures, and which channels (1-based) the holes go in."""
    import pandas as pd
    recs = []
    for h in table:
        L = _wall_at(setup, h["x_station"]) / np.sin(np.radians(angle_deg))
        recs.append({"row": h.get("name", ""), "x_mm": round(h["x_station"] * 1e3, 2),
                     "n_holes": h.get("n_holes", ""), "mdot_per_hole_g_s": round(h["mdot_hole"] * 1e3, 4),
                     "D_mm": round(h["D"] * 1e3, 4), "D_in": round(h["D"] / IN_TO_M, 5),
                     "angle_to_wall_deg": angle_deg, "direction": "downstream",
                     "wall_t_mm": round(_wall_at(setup, h["x_station"]) * 1e3, 3),
                     "hole_length_mm": round(L * 1e3, 3), "Cd": h["Cd"],
                     "P_chan_psi": round(h["P_chan"] / PSI_TO_PA, 2), "P_gas_psi": round(h["P_back"] / PSI_TO_PA, 2),
                     "dP_psi": round(h["dP"] / PSI_TO_PA, 2), "coolant_T_K": round(h["T_coolant"], 1),
                     "channels": " ".join(str(c) for c in channels.get(h.get("name", ""), []))})
    pd.DataFrame(recs).to_csv(path, index=False)
    print(f"Saved the film hole layout to {path}")



def hole_geometry(setup, x_exit, angle_deg, D=None):
    """Axis of one film hole in the (x, r) meridional plane (r measured from the engine axis).

    The hole is drilled in the plane of the channel's centre line, through the hot wall (the channel
    floor), pointing DOWNSTREAM at angle_deg to the local hot-gas wall surface (the wall is sloped in the
    convergent / divergent sections, the angle is to the wall, not to the engine axis).
        exit  : on the hot-gas surface, at contour x_exit, radius r(x_exit)
        entry : on the channel floor (radius r + t_BW), upstream of the exit
        axis  : unit vector from entry to exit (flow direction)
    Returns dict(x_exit, r_exit, x_entry, r_entry, dir_x, dir_r, wall_angle_deg, length, t_BW).
    """
    x, r = setup.x, setup.r
    slope = float(np.interp(x_exit, x, np.gradient(r, x)))
    t_bw = float(np.interp(x_exit, x, setup.t_BW))
    r_exit = float(np.interp(x_exit, x, r))
    tang = np.array([1.0, slope]) / np.hypot(1.0, slope)          # along the wall, downstream
    inward = np.array([slope, -1.0]) / np.hypot(1.0, slope)       # wall normal, toward the gas
    a = np.radians(angle_deg)
    d = np.cos(a) * tang + np.sin(a) * inward                     # entry -> exit
    length = t_bw / np.sin(a)
    entry = np.array([x_exit, r_exit]) - d * length
    return {"x_exit": x_exit, "r_exit": r_exit, "x_entry": float(entry[0]), "r_entry": float(entry[1]),
            "dir_x": float(d[0]), "dir_r": float(d[1]), "wall_angle_deg": float(np.degrees(np.arctan(slope))),
            "length": float(length), "t_BW": t_bw}


def save_hole_cad(table, channels, angle_deg, setup, n_channels, path):
    """Every film hole, one line each, in engine coordinates for CAD (all lengths in mm).

    Coordinates: X along the engine axis (contour x, throat at X = 0, positive toward the nozzle exit);
    Y, Z across it, channel 1 centred on +Y (theta = 0), channels numbered counter-clockwise looking from
    the nozzle exit toward the injector, channel c centred at theta = (c - 1) * 360 / n_channels.
    exit point = on the hot-gas surface; entry point = on the channel floor; (ax, ay, az) = unit axis from
    entry to exit. Hole = cylinder of diameter D along that axis (extend it a little past both points so
    it cuts cleanly through the wall)."""
    import pandas as pd
    recs = []
    for h in table:
        g = hole_geometry(setup, h["x_station"], angle_deg)
        for c in channels.get(h.get("name", ""), []):
            th = np.radians((c - 1) * 360.0 / n_channels)
            cy, sz = np.cos(th), np.sin(th)
            recs.append({"row": h.get("name", ""), "channel": c, "theta_deg": round(np.degrees(th), 4),
                         "D_mm": round(h["D"] * 1e3, 4),
                         "exit_X_mm": round(g["x_exit"] * 1e3, 4), "exit_Y_mm": round(g["r_exit"] * cy * 1e3, 4),
                         "exit_Z_mm": round(g["r_exit"] * sz * 1e3, 4),
                         "entry_X_mm": round(g["x_entry"] * 1e3, 4), "entry_Y_mm": round(g["r_entry"] * cy * 1e3, 4),
                         "entry_Z_mm": round(g["r_entry"] * sz * 1e3, 4),
                         "ax": round(g["dir_x"], 6), "ay": round(g["dir_r"] * cy, 6), "az": round(g["dir_r"] * sz, 6),
                         "angle_to_wall_deg": angle_deg, "wall_slope_deg": round(g["wall_angle_deg"], 3),
                         "length_mm": round(g["length"] * 1e3, 4), "wall_t_mm": round(g["t_BW"] * 1e3, 4)})
    pd.DataFrame(recs).to_csv(path, index=False)
    print(f"Saved every film hole for CAD ({len(recs)} holes) to {path}")


def print_hole_cad_summary(table, angle_deg, setup):
    """Per row: where the hole is, the wall slope there, and the axial offset between entry and exit."""
    print(f"\n--- Film holes for CAD (axis in the channel centre plane, {angle_deg:g} deg to the wall, pointing downstream) ---")
    print(f"{'row':>12} {'x exit [mm]':>12} {'r exit [mm]':>12} {'wall slope':>11} {'x entry [mm]':>13} "
          f"{'r entry [mm]':>13} {'axis to engine axis':>20} {'D [mm]':>7} {'chan. width [mm]':>17}")
    for h in table:
        g = hole_geometry(setup, h["x_station"], angle_deg)
        a = float(np.interp(h["x_station"], setup.x, setup.a))
        to_axis = np.degrees(np.arctan2(-g["dir_r"], g["dir_x"]))
        print(f"{h.get('name', ''):>12} {g['x_exit']*1e3:12.2f} {g['r_exit']*1e3:12.3f} {g['wall_angle_deg']:10.1f}d "
              f"{g['x_entry']*1e3:13.3f} {g['r_entry']*1e3:13.3f} {to_axis:19.1f}d {h['D']*1e3:7.3f} {a*1e3:17.3f}"
              + ("  WARNING: hole wider than the channel" if h["D"] > a else ""))
