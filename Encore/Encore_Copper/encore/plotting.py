"""
Every figure the analysis makes. Each function builds one figure and returns it (it does not show
or save it); main.py saves them all to plots/ with save_figure and then shows them.

GEOMETRY      plot_full_contour, plot_channel_dimensions, plot_channel_cross_section,
              plot_channel_cross_section_unrolled
FILM          plot_film
HEAT TRANSFER plot_thermal_profiles (the 3x3 summary), plot_convergence (axial conduction)
TRANSIENT     plot_transient (peak wall temperature vs time), animate_transient (wall heat map gif)
STRESS        plot_stress_ratio
"""

import os

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches
from matplotlib.ticker import MaxNLocator

from .channel_geometry import LABELS, M_TO_MM, calculate_geometry
from .constants import PSI_TO_PA
from .heat_transfer import CASES
from .materials import MATERIAL_LIMIT_K

NOMINAL_COLOR = "#1f4e79"
BOUND_COLOR = "gray"


def save_figure(fig, path, dpi=150):
    """Save fig as a PNG at path (folders are created), and say so."""
    folder = os.path.dirname(path)
    if folder:
        os.makedirs(folder, exist_ok=True)
    fig.savefig(path, dpi=dpi)
    print(f"Saved plot to {path}")


def overlay_contour_on_axes(axes, x, A):
    """The engine contour, faint, on a hidden twin axis behind every axes in `axes`."""
    r = np.sqrt(A / np.pi)
    r_max = r.max()
    for ax in np.ravel(axes):
        ax_r = ax.twinx()
        ax_r.plot(x, r, color="gray", linewidth=0.8, alpha=0.35, linestyle=":")
        ax_r.fill_between(x, r, 0, color="lightgray", alpha=0.08)
        ax_r.set_ylim(0, r_max * 2)
        ax_r.set_yticks([])
        ax_r.spines["right"].set_visible(False)


# =====================================================================================================
# Geometry
# =====================================================================================================
def plot_full_contour(x, y, info):
    """The wall contour (both sides) with the throat, exit and chamber start marked."""
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.plot(x, y, color="tab:blue", lw=2)
    ax.plot(x, -y, color="tab:blue", lw=2)
    ax.axhline(0, color="gray", lw=0.8, ls="--")
    ax.plot(0, info["Rt"], "ko", ms=4)
    ax.plot(*info["E"], "ko", ms=4)
    ax.plot(info["x_chamber_start"], info["Rc"], "ko", ms=4)
    ax.set_xlabel("Axial distance [m]")
    ax.set_ylabel("Radius [m]")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_channel_dimensions(geo, prof, breaks):
    """t_BW, fin width, channel height and the derived channel width vs x, contour behind."""
    x_mm = geo["x"] * M_TO_MM
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # distinct styles so two dimensions with equal values can't hide each other
    styles = {"t_BW": ("-", None), "fin_width": ("--", None), "h_c": ("-.", None), "a": ("-", None)}
    for key in ("t_BW", "fin_width", "h_c", "a"):
        ax.plot(x_mm, prof[key] * M_TO_MM, lw=2, ls=styles[key][0], label=LABELS[key])

    for xb, name in zip(breaks, ("convergence starts", "throat")):
        ax.axvline(xb * M_TO_MM, color="gray", ls="--", lw=0.8)
        ax.text(xb * M_TO_MM, ax.get_ylim()[1], f" {name}", va="top", fontsize=8, color="gray")

    # contour behind, on its own hidden axis
    ax_r = ax.twinx()
    r_mm = geo["r"] * M_TO_MM
    ax_r.fill_between(x_mm, r_mm, 0, color="lightgray", alpha=0.15)
    ax_r.plot(x_mm, r_mm, color="gray", lw=0.8, alpha=0.4, ls=":")
    ax_r.set_ylim(0, r_mm.max() * 2)
    ax_r.set_yticks([])

    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)
    ax.set_xlabel("Axial position x [mm]")
    ax.set_ylabel("Dimension [mm]")
    ax.set_title("Regen channel dimensions along the engine")
    ax.grid(True, lw=0.5, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig


def _channel_dims(engine, x):
    """t_BW, fin_width, h_c [m] at every station: from the engine's profiles if it has them,
    otherwise its plain constants."""
    if hasattr(engine, "channel_profiles"):
        p = engine.channel_profiles(x)
        return p["t_BW"], p["fin_width"], p["h_c"]
    n = len(x)
    return np.full(n, engine.t_BW), np.full(n, engine.fin_width), np.full(n, engine.h_c)


def _station_index(x, A, x_station, station_index):
    if station_index is not None:
        return station_index
    if x_station is None:
        return int(np.argmin(A))  # default: show the throat
    return int(np.argmin(np.abs(x - x_station)))


def plot_channel_cross_section(chamber_geo, engine, x_station=None, station_index=None, ax=None):
    """
    True-to-scale end-on cross-section of the regen channels at one station: hot-gas bore, bottom wall,
    and every channel and fin around the circumference.

    chamber_geo : contour_parser.parse_contour output (needs 'x' and 'A')
    engine      : Engine (n_channels and the channel dimensions)
    x_station   : axial location [m]; the nearest station is used. Default: the throat.
    station_index : use this index directly instead
    Returns (fig, ax).
    """
    x = np.asarray(chamber_geo["x"])
    A = np.asarray(chamber_geo["A"])
    station_index = _station_index(x, A, x_station, station_index)

    # channel width depends on the circumference split, so the full arrays are computed
    t_arr, fin_arr, h_arr = _channel_dims(engine, x)
    w_c, P_fin, Ac_fin = calculate_geometry(A, x, engine.n_channels, t_arr, fin_arr)

    t_BW    = t_arr[station_index]                # local wall thickness
    h_c     = h_arr[station_index]                # local channel height
    r_hot   = np.sqrt(A[station_index] / np.pi)   # hot-gas-side bore radius
    r_wall  = r_hot + t_BW                        # inner radius of the channel band
    r_outer = r_wall + h_c                        # outer radius of the channel band
    a       = w_c[station_index]                  # channel width at this station
    fin     = fin_arr[station_index]
    n       = engine.n_channels

    outer_circ      = 2 * np.pi * r_wall
    dtheta_channel   = 2 * np.pi * (a   / outer_circ)
    dtheta_fin       = 2 * np.pi * (fin / outer_circ)

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 7))
    else:
        fig = ax.figure

    ax.add_patch(mpatches.Circle((0, 0), r_hot, facecolor="#e07b39", edgecolor="none",
                                  alpha=0.55, zorder=1))                          # hot gas bore
    ax.add_patch(mpatches.Wedge((0, 0), r_wall, 0, 360, width=t_BW,
                                 facecolor="#9a9a9a", edgecolor="none", zorder=2))  # bottom wall

    theta = 0.0
    for _ in range(n):   # channels and fins, alternating around the circumference
        ax.add_patch(mpatches.Wedge((0, 0), r_outer, np.degrees(theta),
                                     np.degrees(theta + dtheta_channel), width=h_c,
                                     facecolor="#3f7fbf", edgecolor="white", linewidth=0.3, zorder=3))
        theta += dtheta_channel

        ax.add_patch(mpatches.Wedge((0, 0), r_outer, np.degrees(theta),
                                     np.degrees(theta + dtheta_fin), width=h_c,
                                     facecolor="#404040", edgecolor="white", linewidth=0.3, zorder=3))
        theta += dtheta_fin

    lim = r_outer * 1.35
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.axis("off")

    handles = [
        mpatches.Patch(facecolor="#e07b39", alpha=0.55, label="Hot gas bore"),
        mpatches.Patch(facecolor="#9a9a9a", label=f"Bottom wall  ({t_BW*1000:.2f} mm)"),
        mpatches.Patch(facecolor="#3f7fbf", label=f"Coolant channel  ({a*1000:.2f} mm wide)"),
        mpatches.Patch(facecolor="#404040", label=f"Fin  ({fin*1000:.2f} mm wide)"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=9)

    ax.set_title(
        f"Channel cross-section at x = {x[station_index]*1000:.1f} mm\n"
        f"r_hot = {r_hot*1000:.2f} mm   n_channels = {n}   h_c = {h_c*1000:.2f} mm   "
        f"r_outer = {r_outer*1000:.2f} mm",
        fontsize=10,
    )

    return fig, ax


def plot_channel_cross_section_unrolled(chamber_geo, engine, x_station=None, station_index=None,
                                         n_show=3, ax=None):
    """The same station 'unrolled' into a flat strip, with dimension callouts (handy for a DFM check)."""
    x = np.asarray(chamber_geo["x"])
    A = np.asarray(chamber_geo["A"])
    station_index = _station_index(x, A, x_station, station_index)

    t_arr, fin_arr, h_arr = _channel_dims(engine, x)
    w_c, P_fin, Ac_fin = calculate_geometry(A, x, engine.n_channels, t_arr, fin_arr)

    a   = w_c[station_index] * 1000       # mm
    fin = fin_arr[station_index] * 1000   # mm
    b   = h_arr[station_index] * 1000     # mm
    t   = t_arr[station_index] * 1000     # mm

    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 4))
    else:
        fig = ax.figure

    x0 = 0.0
    total_width = n_show * (a + fin) - fin
    ax.add_patch(mpatches.Rectangle((0, -t), total_width, t, facecolor="#9a9a9a", edgecolor="none"))

    for i in range(n_show):
        ax.add_patch(mpatches.Rectangle((x0, 0), a, b, facecolor="#3f7fbf", edgecolor="white", linewidth=0.5))
        x0 += a
        if i < n_show - 1:
            ax.add_patch(mpatches.Rectangle((x0, 0), fin, b, facecolor="#404040", edgecolor="white", linewidth=0.5))
            x0 += fin

    ax.set_xlim(-a*0.15, total_width + a*0.15)
    ax.set_aspect("equal")
    ax.axis("off")

    # dimension callouts (staggered heights so labels don't collide when a and fin are close)
    ax.annotate("", xy=(a, b*1.20), xytext=(0, b*1.20), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(a/2, b*1.24, f"a = {a:.2f} mm", ha="center", fontsize=8)

    ax.annotate("", xy=(-a*0.08, b), xytext=(-a*0.08, 0), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(-a*0.13, b/2, f"b = {b:.2f} mm", ha="right", va="center", fontsize=8, rotation=90)

    ax.annotate("", xy=(a + fin, b*1.06), xytext=(a, b*1.06), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(a + fin/2, b*1.10, f"fin = {fin:.2f} mm", ha="center", fontsize=8)

    ax.annotate("", xy=(total_width + a*0.1, 0), xytext=(total_width + a*0.1, -t), arrowprops=dict(arrowstyle="<->", color="black"))
    ax.text(total_width + a*0.14, -t/2, f"t_BW = {t:.2f} mm", ha="left", va="center", fontsize=8)

    ax.set_ylim(-t*1.5, b*1.35)
    ax.set_title(f"Unrolled channel strip at x = {x[station_index]*1000:.1f} mm  (rectangular-channel model)", fontsize=10)

    return fig, ax


# =====================================================================================================
# Film cooling
# =====================================================================================================
def plot_film(setup, films):
    """films = {case: film model output}. Top: film effectiveness of every row (nominal case) and the
    total for each case, with the hole rows marked. Bottom: T_aw without and with the film per case."""
    styles = {"worst": (BOUND_COLOR, "-", 1.6), "best": (BOUND_COLOR, "--", 1.6), "nominal": (NOMINAL_COLOR, "-", 2.0)}
    fig, (a1, a2) = plt.subplots(2, 1, sharex=True, figsize=(10, 7))
    x = setup.x * 1e3
    nominal = films.get("nominal", next(iter(films.values())))
    for i, r in enumerate(nominal["rows"]):
        a1.plot(x, r["eta"], ":", lw=1, label=f"{r['row'].name or f'row {i+1}'} (nominal)")
    for name in ("worst", "best", "nominal"):
        if name in films:
            c, ls, lw = styles[name]
            a1.plot(x, films[name]["eta"], color=c, ls=ls, lw=lw, label=f"total, {name}")
            a2.plot(x, films[name]["T_aw_film"], color=c, ls=ls, lw=lw, label=f"T_aw with film, {name}")
    a2.plot(x, nominal["T_aw_nofilm"], color="red", lw=1, alpha=0.6, label="T_aw, no film")
    for r in nominal["rows"]:
        for ax in (a1, a2):
            ax.axvline(r["x_row"] * 1e3, color="k", lw=0.6, alpha=0.3)
    a1.set_ylabel("film effectiveness eta"); a1.set_ylim(0, 1.05); a1.legend(fontsize=8, ncol=2)
    a1.set_title("Film cooling (NASA SP-8124 model); vertical lines = film injection rows")
    a2.set_xlabel("x [mm]"); a2.set_ylabel("T [K]"); a2.legend(fontsize=8)
    fig.tight_layout()
    return fig


# =====================================================================================================
# Steady heat transfer
# =====================================================================================================
def plot_thermal_profiles(cases, x, p_gas, A=None, T_sat=None, OF=None, mdot=None, n_channels=None, h_c=None,
                          title="Engine Thermal, Pressure, and Velocity Profiles Along Contour"):
    """3x3 summary along the contour: temperatures, heat flux, pressures and coolant velocity for the
    worst / nominal / best cases, with the material limit and (optionally) the saturation temperature."""
    psi = PSI_TO_PA

    def arrays(c):
        return {
            "T1": c["T1"], "T2": c["T2"], "T3": c["T3"], "T_inf": c["T_inf"],
            "Q": c["Q_fluid"],
            "dP": (c["P_chan"] - p_gas) / psi,
            "P_chan": c["P_chan"] / psi,
            "u": c["u_fluid"],
            "p_gas": p_gas / psi,
        }

    plot_data = {name: arrays(c) for name, c in cases.items()}

    series = [
        ("T1", "T1 - hot gas", "Temperature [K]"),
        ("T2", "T2 - wall (gas side)", "Temperature [K]"),
        ("T3", "T3 - wall (coolant side)", "Temperature [K]"),
        ("T_inf", "T_inf - coolant bulk", "Temperature [K]"),
        ("Q", "Heat flux to fluid", "q [MW/m²]"),
        ("dP", "Channel - chamber pressure diff", "ΔP [psi]"),
        ("P_chan", "Channel pressure", "P [psi]"),
        ("u", "Coolant velocity", "u [m/s]"),
        ("p_gas", "Chamber (hot-gas) pressure", "P [psi]"),
    ]

    material_limit_K = MATERIAL_LIMIT_K

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)

    for ax, (key, title, ylabel) in zip(axes.flat, series):
        ax.plot(x, plot_data["worst"][key], linewidth=1.6, color=BOUND_COLOR, linestyle="-")
        ax.plot(x, plot_data["best"][key], linewidth=1.6, color=BOUND_COLOR, linestyle="--")
        ax.plot(x, plot_data["nominal"][key], linewidth=2, color=NOMINAL_COLOR)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, linewidth=0.5, alpha=0.3)

    line_limit = axes.flat[1].axhline(material_limit_K, color="red", linestyle="--", label="Material limit (925 K)")
    axes.flat[2].axhline(material_limit_K, color="red", linestyle="--")
    handles = [
        plt.Line2D([], [], color=NOMINAL_COLOR, linewidth=2, label="Nominal"),
        plt.Line2D([], [], color=BOUND_COLOR, linewidth=1.6, linestyle="-", label="Worst case"),
        plt.Line2D([], [], color=BOUND_COLOR, linewidth=1.6, linestyle="--", label="Best case"),
        line_limit,
    ]
    if T_sat is not None:
        line_boil = axes.flat[3].plot(x, T_sat, color="orange", linestyle="--", label="Coolant saturation temp (local pressure)")[0]
        axes.flat[2].plot(x, T_sat, color="orange", linestyle="--")
        handles.append(line_boil)

    if A is not None:
        overlay_contour_on_axes(axes, x, A)

    for ax in axes[-1, :]:
        ax.set_xlabel("x [m]")

    info_bits = []
    if OF is not None:
        info_bits.append(f"O/F = {OF:.2f}")
    if mdot is not None:
        info_bits.append(f"ṁ = {mdot:.3f} kg/s")   # m-dot (m + combining dot above)
    if n_channels is not None:
        info_bits.append(f"n_channels = {n_channels}")
    if h_c is not None:
        h_mm = np.asarray(h_c) * 1000
        info_bits.append(f"h_c = {h_mm.min():.2f} mm" if np.ptp(h_mm) < 1e-9
                         else f"h_c = {h_mm.min():.2f}-{h_mm.max():.2f} mm")
    w, b = CASES["worst"], CASES["best"]
    info_bits.append(f"worst: Nu x{w['nu_scale']:.2f}, Bartz x{w['bartz_scale']:.2f}  |  "
                     f"best: Nu x{b['nu_scale']:.2f}, Bartz x{b['bartz_scale']:.2f}")
    subtitle = "   |   ".join(info_bits)

    if subtitle:
        title += f"\n{subtitle}"
    fig.suptitle(title)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout()
    return fig


def plot_convergence(cases, tol=None):
    """Residual history of the axial conduction solve for each case."""
    styles = {"worst": (BOUND_COLOR, "-", 1.6, "Worst case"),
              "best": (BOUND_COLOR, "--", 1.6, "Best case"),
              "nominal": (NOMINAL_COLOR, "-", 2.0, "Nominal")}
    panels = (("r1", "r1 = ||K T - b||   [W]", "R1: energy balance at the wall nodes"),
              ("r2", "r2 = ||R2||   [K]", "R2: coolant march"))

    fig, axes = plt.subplots(2, 1, figsize=(9, 7.5), sharex=True)
    for ax, (key, ylabel, title) in zip(axes, panels):
        for name in ("worst", "best", "nominal"):
            if name not in cases:
                continue
            color, ls, lw, label = styles[name]
            r = np.maximum(cases[name]["history"][key], 1e-16)
            ax.semilogy(np.arange(len(r)), r, color=color, linestyle=ls, linewidth=lw,
                        marker="o", markersize=3, label=label)
        if tol is not None:
            ax.axhline(tol, color="red", linestyle=":", linewidth=1.2, label=f"Tolerance ({tol:g})")
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=10)
        ax.grid(True, which="both", linewidth=0.5, alpha=0.3)
    axes[0].legend(frameon=False)
    axes[1].set_xlabel("Iteration (0 = axially insulated solution)")
    axes[1].xaxis.set_major_locator(MaxNLocator(integer=True))
    fig.suptitle("Axial conduction solve: residual convergence")
    fig.tight_layout()
    return fig


# =====================================================================================================
# Transient
# =====================================================================================================
def plot_transient(result, engine_name="Engine"):
    """Maximum hot-wall temperature over time, with the time each limit was reached."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(result["t"] * 1000, result["T_hw_max"], color="#1f4e79", linewidth=2)

    colors = ["red", "orange", "purple"]
    for i, (limit_name, (time_hit, idx)) in enumerate(result.get("hit", {}).items()):
        ax.axvline(time_hit * 1000, color=colors[i % len(colors)], linestyle="--", label=f"{limit_name} reached")

    ax.set_title(f"{engine_name} Transient: Max Hot-Wall Temp vs Time")
    ax.set_xlabel("Time [ms]")
    ax.set_ylabel("Max Wall Temperature [K]")
    ax.grid(True, alpha=0.3)
    if result.get("hit"):
        ax.legend()
    fig.tight_layout()
    return fig


def animate_transient(result, x, A):
    """Heat map of the wall temperature (depth vs x) over time; above the material limit it switches
    colormap. Returns (fig, animation); save the animation with ani.save(path, writer="pillow", fps=20).

    The wall history comes in coolant flow order (exit -> injector); it is put back in x order here, so
    the heat map, the contour and the x axis all read injector (left) -> nozzle exit (right).
    """
    T_flow = result["T_wall_hist"]  # (time_steps, stations, nodes), flow order
    T_wall_hist = np.empty_like(T_flow)
    T_wall_hist[:, result["order"], :] = T_flow
    t_array = result["t"]
    n_steps, n_stations, n_nodes = T_wall_hist.shape

    fig, ax = plt.subplots(figsize=(10, 6))

    # Y-axis = node index (depth into the wall)
    X_grid, Y_grid = np.meshgrid(x, np.arange(n_nodes))

    T_min = np.min(T_wall_hist)
    T_max = np.max(T_wall_hist)
    limit = MATERIAL_LIMIT_K

    T_current = T_wall_hist[0].T

    # base heat map (inferno) below the limit
    T_base = np.ma.masked_where(T_current >= limit, T_current)
    pmesh_base = ax.pcolormesh(X_grid, Y_grid, T_base, cmap="inferno",
                               vmin=T_min, vmax=limit, shading='auto')

    # overlay heat map (cool) at or above the limit
    T_over = np.ma.masked_where(T_current < limit, T_current)
    pmesh_over = ax.pcolormesh(X_grid, Y_grid, T_over, cmap="cool",
                               vmin=limit, vmax=max(T_max, limit + 1), shading='auto')

    cbar1 = fig.colorbar(pmesh_base, ax=ax, pad=0.01)
    cbar1.set_label("Safe Temperature (K)")

    cbar2 = fig.colorbar(pmesh_over, ax=ax, pad=0.02)
    cbar2.set_label("Structrual Integrity Limit Exceeded (>925 K)")

    # engine contour on a secondary axis
    ax_r = ax.twinx()
    r_contour = np.sqrt(A / np.pi)
    ax_r.plot(x, r_contour, color="gray", linewidth=1.5, alpha=0.5, linestyle=":")
    ax_r.fill_between(x, r_contour, 0, color="lightgray", alpha=0.15)
    ax_r.set_ylim(0, r_contour.max() * 2)
    ax_r.set_yticks([])
    ax_r.spines["right"].set_visible(False)

    ax.set_xlabel("Axial Position, x (m)")
    ax.set_ylabel("Wall Depth (0 = Hot Gas, Top = Coolant)")
    ax.set_yticks([0, n_nodes - 1])
    ax.set_yticklabels(["Hot-Gas Face", "Coolant Face"])

    def update(frame):
        T_current = T_wall_hist[frame].T
        ax.set_title(f"Engine Wall Temperature - Time: {t_array[frame]*1000:.1f} ms", pad=15)
        T_base = np.ma.masked_where(T_current >= limit, T_current)
        pmesh_base.set_array(T_base.ravel())
        T_over = np.ma.masked_where(T_current < limit, T_current)
        pmesh_over.set_array(T_over.ravel())
        return pmesh_base, pmesh_over

    ani = animation.FuncAnimation(fig, update, frames=n_steps, interval=50, blit=False)

    # reserve top space so the title does not get cut off
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig, ani


# =====================================================================================================
# Stress
# =====================================================================================================
def plot_stress_ratio(x, r, ratios, title, target=None, ymax=4.0):
    """Yield / combined stress for the worst, nominal and best cases, with the contour behind.
    target: draw the required safety factor as a line too. ymax: top of the axis (None = automatic);
    the ratio shoots up where a liquid film wets the wall, which hides the minimum without a cap."""
    x_mm = x * 1e3
    fig, ax = plt.subplots(figsize=(11, 5.5))

    ax.plot(x_mm, ratios["worst"], lw=1.6, color=BOUND_COLOR, ls="-", label="Worst case")
    ax.plot(x_mm, ratios["best"], lw=1.6, color=BOUND_COLOR, ls="--", label="Best case")
    ax.plot(x_mm, ratios["nominal"], lw=2, color=NOMINAL_COLOR, label="Nominal")
    ax.axhline(1.0, color="red", ls="--", label="Yield (ratio = 1)")
    if target is not None:
        ax.axhline(target, color="green", ls="--", label=f"Target SF = {target}")

    ax_r = ax.twinx()
    ax_r.plot(x_mm, r * 1e3, color="gray", lw=0.8, alpha=0.35, ls=":")
    ax_r.fill_between(x_mm, r * 1e3, 0, color="lightgray", alpha=0.08)
    ax_r.set_ylim(0, r.max() * 1e3 * 2)
    ax_r.set_yticks([])
    ax.set_zorder(ax_r.get_zorder() + 1)
    ax.patch.set_visible(False)

    ax.set_xlabel("Axial position x [mm]")
    ax.set_ylabel("Yield strength / combined stress")
    ax.set_title(title)
    ax.set_ylim(0, ymax)
    ax.grid(True, lw=0.5, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    return fig
