import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from contour_parser import parse_contour

"""
The purpose of this script is to generate the regen channel dimension profiles that vary along the
engine axis, check that they are physically valid, write one CSV per dimension, and plot them all.

INPUTS (edit the USER INPUTS block below; all lengths in METERS)
------
CONTOUR_FILE            : contour csv (columns x, r in meters) as written by main.py
N_CHANNELS              : number of channels around the circumference (constant along x)
MIN_WALL_THICKNESS_M    : hard floor on t_BW - the script raises an error if any station is below it
MIN_CHANNEL_WIDTH_M     : optional hard floor on channel width (None to skip)
ZONE_VALUES_M          : t_BW, fin_width and h_c at the chamber, throat and exit (diverging) zones

OUTPUTS
-------
Written : t_BW.csv, fin_width.csv, channel_height.csv, channel_width.csv in OUTPUT_DIR.
          Two columns each: x [m] and the value [m], same station grid as the contour csv, so
          they can be read straight back into the SI-based analysis code.
Shown   : one plot of all four dimensions vs axial position, in millimeters, with the contour behind

HOW THE PROFILES ARE BUILT
--------------------------
t_BW, fin_width, h_c are piecewise linear in x:
    constant at the chamber value along the barrel
    linear from the chamber value to the throat value, from where the wall starts to converge
    (end of the constant-radius barrel) down to the throat
    linear from the throat value to the exit value, from the throat to the exit

Channel width is NOT free. With a constant channel count the geometry has to close around the
circumference at every station:
    n * (a + fin_width) = 2*pi*(r + t_BW)
so a is derived from the other dimensions and the local radius, the same relation
geometric_functions.calculate_geometry uses (which assumes a constant t_BW and fin_width).

ASSUMPTIONS
-----------
Rectangular channels, constant n_channels
Linear variation is in axial distance x, not in area
The constant-radius barrel is found by contour_parser; if there is none, the "chamber" zone is
just the first station
"""

# ============================== USER INPUTS (meters) ==============================
CONTOUR_FILE = "engine_contour.csv"
N_CHANNELS = 80

MIN_WALL_THICKNESS_M = 0.4/1000 #m
MIN_CHANNEL_WIDTH_M = None       # e.g. 0.0006 for a DFM limit, None to skip

ZONE_VALUES_M = {
    #               chamber   throat    exit
    "t_BW":      {"chamber": 1/1000, "throat": 0.5/1000, "exit": 0.55/1000},
    "fin_width": {"chamber": 1/1000, "throat": 0.5/1000, "exit": 0.5/1000},
    "h_c":       {"chamber": 1/1000, "throat": 1.25/1000, "exit": 1/1000},
}

OUTPUT_DIR = "channel_csvs"
SHOW_PLOT = True
# ==================================================================================

M_TO_MM = 1000.0
FILENAMES = {
    "t_BW": "t_BW.csv",
    "fin_width": "fin_width.csv",
    "h_c": "channel_height.csv",
    "a": "channel_width.csv",
}
LABELS = {
    "t_BW": "Wall thickness t_BW",
    "fin_width": "Fin width",
    "h_c": "Channel height h_c",
    "a": "Channel width a (derived)",
}


def zone_profile(x, x_conv, x_throat, v_chamber, v_throat, v_exit):
    """Constant to x_conv, linear down to the throat, then linear out to the exit."""
    return np.interp(x, [x[0], x_conv, x_throat, x[-1]],
                     [v_chamber, v_chamber, v_throat, v_exit])


def build_profiles(geo, zone_values_m, n_channels):
    """All four dimension arrays [m] on the contour's own stations, plus the zone breakpoints."""
    x, r = geo["x"], geo["r"]
    x_throat = geo["x_t"]
    # start of convergence = end of the constant-radius barrel
    x_conv = x_throat - geo["L_converging"] if geo["has_barrel"] else x[0]

    prof = {}
    for key in ("t_BW", "fin_width", "h_c"):
        z = zone_values_m[key]
        prof[key] = zone_profile(x, x_conv, x_throat, z["chamber"], z["throat"], z["exit"])

    # circumference closure at the channel floor (inner radius of the channel band)
    circumference = 2.0 * np.pi * (r + prof["t_BW"])
    prof["a"] = (circumference - n_channels * prof["fin_width"]) / n_channels
    return prof, (x_conv, x_throat)


def validate(x, prof, zone_values_m, t_min_m, a_min_m):
    """Collect every problem, then raise once so all of them are visible together."""
    errors = []

    for key, zones in zone_values_m.items():
        for zone, v in zones.items():
            if not np.isfinite(v) or v <= 0:
                errors.append(f"input {key}[{zone}] = {v * M_TO_MM:.4f} mm must be positive")

    def worst(arr, bad_mask):
        i = int(np.argmin(np.where(bad_mask, arr, np.inf)))
        return f"worst {arr[i] * M_TO_MM:.4f} mm at x = {x[i] * M_TO_MM:.1f} mm, {bad_mask.sum()} stations"

    bad = prof["t_BW"] < t_min_m
    if bad.any():
        errors.append(f"t_BW below the minimum {t_min_m * M_TO_MM:.4f} mm ({worst(prof['t_BW'], bad)})")

    for key in ("fin_width", "h_c"):
        bad = prof[key] <= 0
        if bad.any():
            errors.append(f"{key} is not positive ({worst(prof[key], bad)})")

    bad = prof["a"] <= 0
    if bad.any():
        errors.append(f"channel width a is not positive - the fins don't fit around the circumference "
                      f"({worst(prof['a'], bad)}). Reduce n_channels, fin_width, or raise t_BW there")
    elif a_min_m is not None:
        bad = prof["a"] < a_min_m
        if bad.any():
            errors.append(f"channel width a below the minimum {a_min_m * M_TO_MM:.4f} mm "
                          f"({worst(prof['a'], bad)})")

    if errors:
        raise ValueError("Invalid channel dimensions:\n  - " + "\n  - ".join(errors))


def write_csvs(x, prof, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for key, name in FILENAMES.items():
        path = os.path.join(out_dir, name)
        pd.DataFrame({"x": x, key: prof[key]}).to_csv(path, index=False, float_format="%.8f")
        print(f"  wrote {path}")


def plot_profiles(geo, prof, breaks, save_path=None):
    x_mm = geo["x"] * M_TO_MM
    fig, ax = plt.subplots(figsize=(11, 5.5))

    # distinct styles so two dimensions with equal values can't hide each other
    styles = {"t_BW": ("-", None), "fin_width": ("--", None), "h_c": ("-.", None), "a": ("-", None)}
    for key in ("t_BW", "fin_width", "h_c", "a"):
        ax.plot(x_mm, prof[key] * M_TO_MM, lw=2, ls=styles[key][0], label=LABELS[key])

    for xb, name in zip(breaks, ("convergence starts", "throat")):
        ax.axvline(xb * M_TO_MM, color="gray", ls="--", lw=0.8)
        ax.text(xb * M_TO_MM, ax.get_ylim()[1], f" {name}", va="top", fontsize=8, color="gray")

    # contour behind, on its own hidden axis, same trick as the heat-transfer plots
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
    if save_path:
        fig.savefig(save_path, dpi=150)
    return fig


def generate(contour_path, n_channels=N_CHANNELS, zone_values_m=ZONE_VALUES_M,
             min_wall_m=MIN_WALL_THICKNESS_M, min_channel_m=MIN_CHANNEL_WIDTH_M,
             out_dir=OUTPUT_DIR, plot=True):
    """Build, validate, write and plot. Returns (x, profiles) in meters."""
    geo = parse_contour(contour_path)
    zone_m = zone_values_m
    a_min_m = min_channel_m

    prof, breaks = build_profiles(geo, zone_m, n_channels)
    validate(geo["x"], prof, zone_m, min_wall_m, a_min_m)

    print(f"All checks passed ({len(geo['x'])} stations, n_channels = {n_channels})")
    write_csvs(geo["x"], prof, out_dir)

    if plot:
        plot_profiles(geo, prof, breaks, save_path=os.path.join(out_dir, "channel_dimensions.png"))
    return geo["x"], prof


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, CONTOUR_FILE)
    if not os.path.isfile(path):
        sys.exit(f"no such file: {path}")

    out_dir = os.path.join(here, OUTPUT_DIR)
    x, prof = generate(path, out_dir=out_dir)

    print("\n              min [mm]   max [mm]")
    for key in ("t_BW", "fin_width", "h_c", "a"):
        print(f"  {key:<10} {prof[key].min() * M_TO_MM:9.4f}  {prof[key].max() * M_TO_MM:9.4f}")

    if SHOW_PLOT:
        plt.show()


if __name__ == "__main__":
    main()