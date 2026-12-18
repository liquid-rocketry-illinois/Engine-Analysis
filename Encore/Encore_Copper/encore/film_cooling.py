"""
Film cooling plumbing: connects the film model (film_model.py) to the regen solvers. Nothing in here
depends on HOW the film model works, only on the contract at the top of film_model.py.

    make_film_rows          the film rows from fuel percentages: an injector film plus rows of wall holes
    film_flows              fuel flow and core / overall O/F for a film percentage
    film_fuel_fraction      fraction of the fuel that goes to film cooling (holes + injector)
    core_mixture_ratio      O/F of the core gas once the film fuel is taken out of it
    holes_for_spacing       holes a row needs for a given hole spacing round the circumference
    assign_channels         which channels each row's holes go in (spread round the engine)
    channel_kinds           the kinds of channel the holes make (same holes = same kind)
    worst_channel_candidates   every kind of channel with holes (the design search solves them all)
    rows_to_mdot_drops      the coolant the hole rows bleed out of the solved channel (Engine.mdot_drops)
    solve_with_film         one case: film -> solve -> film with the solved coolant temperatures -> solve
    size_film_holes         orifice diameter of every row of wall holes
    print_channel_pressure_check   channel pressure through the holes (flow, regain, dP across each hole)
    manifold_flow_split     every channel fed from ONE inlet manifold pressure into ONE injector manifold:
                            the flow each kind of channel really gets, and its worst case SF
    print_film_summary, print_coolant_budget

THE SOLVED CHANNEL (rows_to_mdot_drops)
Each row's holes go in channels spread evenly round the engine (assign_channels gives the channel
numbers). Up to n_channels holes in total, every hole gets its own channel; past that, channels take
several holes and the rows are rotated so the bleed is shared out as evenly as possible. A hole takes
coolant out of its channel from the hole all the way to the injector, so the hottest channel is the one
with the largest bleed moment, sum of mdot_hole * (x_hole - x_injector) over its holes. channel="worst"
(default) solves that channel. channel="average" spreads every row's flow over all the channels instead
(mdot_row / n_channels).
"""

import math
import numpy as np
from dataclasses import replace

from .film_holes import size_holes_from_result, CD_SHARP_EDGE
from .film_model import FilmRow, film_effectiveness


# =====================================================================================================
# Building the rows
# =====================================================================================================
def make_film_rows(mdot_fuel, pct_injector, hole_rows, holes_per_row=50, injector_orifices=1):
    """The film rows, injector film first.

    mdot_fuel        : total fuel flow [kg/s] (the percentages are of this)
    pct_injector     : % of the fuel injected as a wall film at the injector face
    hole_rows        : [(x [m], % of the fuel through that row[, holes in the row]), ...] rows of holes in
                       the hot wall, bled out of the regen channels. Any number of rows, each with its own
                       flow; a row without a hole count gets holes_per_row.
    holes_per_row    : default holes in a row
    injector_orifices: film orifices round the injector (only changes the per-orifice flow printed)
    """
    rows = []
    if pct_injector > 0:
        m_inj = pct_injector / 100 * mdot_fuel
        rows.append(FilmRow(None, m_inj / injector_orifices, injector_orifices, from_channels=False,
                            name="injector film"))
    for k, hr in enumerate(sorted(hole_rows, key=lambda t: t[0])):
        x, pct = hr[0], hr[1]
        nh = int(hr[2]) if len(hr) > 2 else holes_per_row
        if pct > 0:
            rows.append(FilmRow(float(x), pct / 100 * mdot_fuel / nh, nh, from_channels=True,
                                name=f"hole row {k+1}"))
    return rows


def film_flows(m_dot, ofratio, film_pct_total, ofratio_is_core):
    """(fuel flow, core O/F, overall O/F) for a total propellant flow m_dot with film_pct_total % of the
    fuel used as film coolant.
    ofratio_is_core=True : ofratio is the CORE mixture ratio; the film fuel comes on top of the fuel the
                           core burns (overall O/F = ofratio * (1 - f)). The core temperature does not
                           change with the film.
    ofratio_is_core=False: ofratio is the OVERALL mixture ratio; the film fuel is taken out of the core
                           (core O/F = ofratio / (1 - f)), which makes the core hotter.
    """
    f = film_pct_total / 100
    if ofratio_is_core:
        of_overall = ofratio * (1 - f)
        return m_dot / (1 + of_overall), ofratio, of_overall
    return m_dot / (1 + ofratio), core_mixture_ratio(ofratio, f), ofratio


def film_fuel_fraction(rows, mdot_fuel):
    """Fraction of the fuel that goes to film cooling (every row, holes and injector)."""
    return sum(r.mdot_row for r in rows) / mdot_fuel


def core_mixture_ratio(OF, film_fraction):
    """O/F of the core gas: the oxidizer burns with only the fuel that is not film coolant."""
    return OF / (1 - film_fraction)


def holes_for_spacing(r, spacing, n_channels):
    """Holes a row at hot-gas radius r [m] needs so the holes are at most `spacing` [m] apart round the
    circumference (SP-8124 p. 52: 0.3 in = 7.6 mm), at most one per channel."""
    return min(n_channels, math.ceil(2 * math.pi * r / spacing))


def _bleed_moment(r, x0):
    """How hard one hole of row r starves its channel: hole flow x the distance it is missing (hole to injector)."""
    return r.mdot_hole * (r.x - x0)


def assign_channels(rows, n_channels, x_injector=None):
    """{row name: [channel numbers, 1-based]}: each row's holes spread evenly round the engine.

    While there are channels without a hole, a row goes in free channels (one hole per channel). When the
    rows have more holes than there are channels, channels get several holes: each row (the most starving
    holes first) is put at the rotation that keeps the worst channel's total bleed moment (sum of
    mdot_hole * (x_hole - x_injector) over its holes) as low as possible."""
    bled = [r for r in rows if r.from_channels and r.mdot_row > 0]
    if not bled:
        return {}
    x0 = min(r.x for r in bled) - 0.25 if x_injector is None else x_injector
    load = np.zeros(n_channels)
    count = np.zeros(n_channels, int)
    out = {}
    for r in sorted(bled, key=lambda r: -_bleed_moment(r, x0)):
        n = min(r.n_holes, n_channels)
        spots = np.floor(np.arange(n) * n_channels / n).astype(int)
        best = None
        for o in range(max(1, int(np.ceil(n_channels / n)))):
            ch = (spots + o) % n_channels
            key = (int(np.sum(count[ch] > 0)), float(np.max(load[ch])))
            if best is None or key < best[0]:
                best = (key, ch)
        ch = best[1]
        load[ch] += _bleed_moment(r, x0)
        count[ch] += 1
        out[r.name] = sorted(int(c) + 1 for c in ch)
    return out


def channel_kinds(rows, n_channels, x_injector=None):
    """[(kind name, number of channels, drops [(x, mdot_hole)])]: channels with the same holes are one kind
    (assign_channels). A channel with no hole is a kind too, if there is one."""
    bled = [r for r in rows if r.from_channels and r.mdot_row > 0]
    x0 = (min(r.x for r in bled) - 0.25 if bled else 0.0) if x_injector is None else x_injector
    chans = assign_channels(rows, n_channels, x0)
    by_name = {r.name: r for r in bled}
    holes_of = {}
    for name, cs in chans.items():
        for c in cs:
            holes_of.setdefault(c, []).append(by_name[name])
    kinds = {}
    for c in range(1, n_channels + 1):
        key = tuple(sorted(r.name for r in holes_of.get(c, [])))
        kinds.setdefault(key, []).append(c)
    return [(" + ".join(k) if k else "no hole", len(cs), [(r.x, r.mdot_hole) for r in holes_of.get(cs[0], [])])
            for k, cs in kinds.items()]


def worst_channel_candidates(rows, n_channels, x_injector=None):
    """The drops of EVERY kind of channel that has holes (channel_kinds). Which one runs hottest depends
    on where its hole is as much as on how much it bleeds (a modest hole just upstream of the throat can
    beat a bigger one further forward), so the design search solves them all and keeps the lowest SF."""
    kinds = [k[2] for k in channel_kinds(rows, n_channels, x_injector) if k[2]]
    return kinds or [[]]


def rows_to_mdot_drops(rows, n_channels, channel="worst", x_injector=None):
    """mdot_drops for the Engine: [(x, kg/s removed from the solved channel)]. See the module docstring.
    x_injector: contour x of the injector face (where every channel ends); default 0.25 m upstream of
    the first hole."""
    bled = [r for r in rows if r.from_channels and r.mdot_row > 0]
    if not bled:
        return []
    if channel == "average":
        return [(r.x, r.mdot_row / n_channels) for r in bled]
    if channel != "worst":
        raise ValueError(f"channel must be 'worst' or 'average', not {channel!r}")
    x0 = min(r.x for r in bled) - 0.25 if x_injector is None else x_injector
    chans = assign_channels(rows, n_channels, x0)
    by_name = {r.name: r for r in bled}
    holes = {}
    for name, cs in chans.items():
        for c in cs:
            holes.setdefault(c, []).append(by_name[name])
    worst = max(holes.values(), key=lambda rs: sum(_bleed_moment(r, x0) for r in rs))
    return [(r.x, r.mdot_hole) for r in worst]


# =====================================================================================================
# Solving with the film
# =====================================================================================================
def solve_with_film(setup, rows, solver, params=None, n_pass=2, nu_scale=1.0, bartz_scale=1.0, **solver_kwargs):
    """Film for one case, then solve. Repeated n_pass times so each row is fed with the coolant
    temperature the last solve found at it (pass 1 uses the inlet temperature T_inf_0).

    setup.T_aw must be the NO-film T_aw; setup is not changed.
    Returns (case_setup, film, result): case_setup is a copy of setup holding the film cooled T_aw.
    """
    T_in, film, case_setup, result = None, None, setup, None
    for _ in range(n_pass):
        film = film_effectiveness(setup, rows, T_in, params, T_aw0=setup.T_aw, bartz_scale=bartz_scale)
        case_setup = replace(setup, T_aw=film["T_aw_film"])
        result = solver(case_setup, nu_scale=nu_scale, bartz_scale=bartz_scale, **solver_kwargs)
        T_in = result["T_inf"]
    return case_setup, film, result


def size_film_holes(setup, rows, params=None, Cd=CD_SHARP_EDGE, nu_scale=1.0, bartz_scale=1.0):
    """Orifice size of each row of wall holes, each from ITS OWN channel (one hole per channel): the
    channel is solved with only that row's hole bleeding it, and the hole is sized from that channel's
    pressure and coolant temperature at the hole (see film_holes.py). Nominal case by default.

    setup: any EngineSetup of this engine with the NO-film T_aw (its own drops are replaced).
    Returns (table, channels): table entries also carry the row name and hole count;
    channels = {row name: (channel setup, result)} for the pressure report."""
    from .engine_setup import with_coolant_drops
    from .thermal_network import solve_insulated
    bled = [r for r in rows if r.from_channels and r.mdot_row > 0]
    table, channels = [], {}
    for r in bled:
        s_r = with_coolant_drops(setup, [(r.x, r.mdot_hole)])
        case_r, _, res_r = solve_with_film(s_r, rows, solve_insulated, params,
                                           nu_scale=nu_scale, bartz_scale=bartz_scale)
        h = size_holes_from_result(case_r, res_r, [(r.x, r.mdot_hole)], Cd=Cd)[0]
        h["name"], h["n_holes"] = r.name, r.n_holes
        table.append(h)
        channels[r.name] = (case_r, res_r)
    return table, channels


# =====================================================================================================
# Reporting
# =====================================================================================================
def print_film_summary(film, title=""):
    print(f"\n--- Film cooling rows {title}---")
    for i, r in enumerate(film["rows"]):
        row = r["row"]
        end = "reaches exit" if r["liquid_reaches_exit"] else f"ends at {r['x_liquid_end']*1e3:.1f} mm"
        flag = "  (past SP-8124 Fig. B-1, extrapolated)" if r["beyond_chart"] else ""
        print(f"{row.name or f'row {i+1}':>14}: x = {r['x_row']*1e3:6.1f} mm, {row.n_holes:3d} x "
              f"{row.mdot_hole*1e3:7.3f} g/s = {row.mdot_row*1e3:6.2f} g/s, T_in {r['T_inject']:4.0f} K, "
              f"liquid surface {r['T_if']:4.0f} K, liquid film {r['liquid_length']*1e3:6.1f} mm ({end}){flag}")


def print_coolant_budget(m_dot, mdot_fuel, rows, n_channels):
    """Where the fuel goes: into the channels (all of it), out through the holes, the injector film,
    and what is left to burn in the core. m_dot = total propellant, mdot_fuel = all the fuel [kg/s]."""
    bled = sum(r.mdot_row for r in rows if r.from_channels)
    inj = sum(r.mdot_row for r in rows if not r.from_channels)
    core = mdot_fuel - bled - inj
    mdot_ox = m_dot - mdot_fuel
    print(f"\n--- Fuel budget ({n_channels} channels) ---")
    print(f"Total propellant {m_dot:.4f} kg/s: oxidizer {mdot_ox:.4f}, fuel {mdot_fuel:.4f} kg/s "
          f"(overall O/F {mdot_ox/mdot_fuel:.3f})")
    print(f"Fuel into the channels:            {mdot_fuel:.4f} kg/s (all of it)")
    print(f"Bled out through the wall holes:   {bled:.4f} kg/s ({100*bled/mdot_fuel:.1f} %)")
    print(f"Coolant at the channel exit:       {mdot_fuel - bled:.4f} kg/s")
    print(f"Injector wall film:                {inj:.4f} kg/s ({100*inj/mdot_fuel:.1f} %)")
    print(f"Fuel burned in the core:           {core:.4f} kg/s -> core O/F {mdot_ox/core:.3f}")


def print_channel_pressure_check(channels, psi, no_hole=None):
    """Pressure in the channels: for the channel of every row of holes (and a channel with no hole),
    the inlet and injector end pressures, the flow and velocity just before / after the hole, the static
    pressure regain there, the channel and hot gas pressures and the pressure across the hole. Also the
    lowest channel - hot gas pressure difference anywhere.
    channels: {name: (setup, result)} (size_film_holes); no_hole: (setup, result) of a channel without a hole."""
    from .coolant_props import rho_ipa70
    from .correlations import calc_velocity

    items = list(channels.items()) + ([("no hole", no_hole)] if no_hole is not None else [])
    print("\n--- Channel pressure (one channel of each kind, nominal case) ---")
    print(f"{'channel':>14} {'inlet [psi]':>12} {'inj. end':>9} {'loss [psi]':>11} {'hole x [mm]':>12} "
          f"{'mdot [g/s]':>11} {'-> after':>9} {'u [m/s]':>8} {'-> after':>9} {'regain':>7} "
          f"{'P_chan':>7} {'P_gas':>7} {'dP hole':>8} {'min P_chan-P_gas':>17}")
    for name, (setup, result) in items:
        P, x, m = np.asarray(result["P_chan"]), setup.x, setup.mdot_chan
        margin = P - setup.p_gas
        j = int(np.argmin(margin))
        line = (f"{name:>14} {P[-1]/psi:12.1f} {P[0]/psi:9.1f} {result['channel_pressure_loss']/psi:11.1f} ")
        holes = [i for i in range(setup.N - 1) if m[i] < m[i + 1] - 1e-15]
        if holes:
            i = holes[0]
            rho = rho_ipa70(result["T_inf"][i])
            u_b = calc_velocity(m[i + 1], rho, setup.a[i], setup.h_c[i])
            u_a = calc_velocity(m[i], rho, setup.a[i], setup.h_c[i])
            line += (f"{x[i]*1e3:12.1f} {m[i+1]*1e3:11.3f} {m[i]*1e3:9.3f} {u_b:8.2f} {u_a:9.2f} "
                     f"{rho*u_a*(u_b-u_a)/psi:7.2f} {P[i]/psi:7.1f} {setup.p_gas[i]/psi:7.1f} "
                     f"{(P[i]-setup.p_gas[i])/psi:8.1f} ")
        else:
            line += f"{'-':>12} {m[0]*1e3:11.3f} {'':>9} {'':>8} {'':>9} {'':>7} {'':>7} {'':>7} {'':>8} "
        line += f"{margin[j]/psi:10.1f} at {x[j]*1e3:6.1f}"
        print(line + ("" if margin[j] > 0 else "  WARNING: hot gas would flow INTO the holes"))
    print("(pressures in psi; the coolant enters at the nozzle exit and every channel ends at chamber "
          "pressure + the injector dP)")


def manifold_flow_split(setup, rows, params, n_channels, t_closure, mdot_fuel, x_injector=None,
                        cases=None, n_iter=6, flow_exponent=1.8):
    """All channels share the inlet manifold (nozzle exit) pressure and end in the same injector manifold
    (chamber pressure + injector stiffness). A channel with a hole bleeds part of its flow, so its
    pressure loss differs from the others, and the flow redistributes until every channel has the same
    inlet-to-injector pressure drop. This finds that split for every kind of channel (one per row of
    holes, plus a channel with no hole if there are fewer holes than channels) and re-solves each kind
    with its own flow, film on, in every case.

    Hole flows are held at their design values (the hole sizes come from those). The friction loss is
    taken as proportional to flow^flow_exponent when the flows are updated, then recomputed exactly.
    Returns a list of dicts: kind, n (channels of that kind), mdot_in [kg/s], P_in, dp [Pa], and per case
    the min hot / cold wall SF and where.
    """
    from dataclasses import replace
    from .engine_setup import with_coolant_drops
    from .heat_transfer import CASES
    from .stress import stress_ratios_from_result
    from .thermal_network import solve_insulated

    cases = cases or CASES
    kinds = channel_kinds(rows, n_channels, setup.x[0] if x_injector is None else x_injector)

    m = np.full(len(kinds), mdot_fuel / n_channels)
    for _ in range(n_iter):
        dps, sols = [], []
        for (name, n, drops), mk in zip(kinds, m):
            s_k = with_coolant_drops(replace(setup, mdot_chan_in=mk), drops)
            case_k, film, res = solve_with_film(s_k, rows, solve_insulated, params)
            dps.append(res["channel_pressure_loss"])
            sols.append((case_k, res))
        dps = np.array(dps)
        n_k = np.array([k[1] for k in kinds])

        def flows(dp):
            return m * (dp / dps) ** (1 / flow_exponent)
        lo, hi = 0.2 * dps.min(), 5 * dps.max()
        for _ in range(80):                          # common dp that delivers all the fuel
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if np.sum(n_k * flows(mid)) < mdot_fuel else (lo, mid)
        m_new = flows(0.5 * (lo + hi))
        if np.max(np.abs(m_new / m - 1)) < 1e-4:
            m = m_new
            break
        m = m_new

    out = []
    for (name, n, drops), mk in zip(kinds, m):
        s_k = with_coolant_drops(replace(setup, mdot_chan_in=mk), drops)
        rec = {"kind": name, "n": n, "mdot_in": mk}
        for cname, c in cases.items():
            case_k, film, res = solve_with_film(s_k, rows, solve_insulated, params,
                                                nu_scale=c["nu_scale"], bartz_scale=c["bartz_scale"])
            hot, cold = stress_ratios_from_result(case_k, res, n_channels, t_closure)
            rec[cname] = (float(hot.min()), float(setup.x[np.argmin(hot)]), float(cold.min()))
            if cname == "nominal":
                rec["P_in"], rec["dp"], rec["P_out"] = res["starting_fluid_pressure"], res["channel_pressure_loss"], res["P_chan"][0]
        out.append(rec)
    return out


def print_manifold_split(split, mdot_fuel, n_channels, psi):
    print("\n--- Shared inlet / injector manifolds: flow each kind of channel gets (nominal hydraulics) ---")
    print(f"{'channel kind':>16} {'channels':>9} {'inlet flow [g/s]':>17} {'vs equal':>9} {'P_in [psi]':>11} "
          f"{'P_inj end [psi]':>16} {'worst SF hot':>13} {'at x [mm]':>10} {'worst SF cold':>14}")
    for r in split:
        h, xh, c = r["worst"]
        print(f"{r['kind']:>16} {r['n']:9d} {r['mdot_in']*1e3:17.3f} {100*(r['mdot_in']*n_channels/mdot_fuel-1):+8.2f}% "
              f"{r['P_in']/psi:11.1f} {r['P_out']/psi:16.1f} {h:13.3f} {xh*1e3:10.1f} {c:14.3f}")
    print(f"Total {sum(r['n']*r['mdot_in'] for r in split):.4f} kg/s = all the fuel ({mdot_fuel:.4f}); one inlet "
          f"pressure {split[0]['P_in']/psi:.1f} psi for every channel")
