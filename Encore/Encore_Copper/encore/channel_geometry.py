"""
Regen channel geometry along the engine.

    generate(...)            build the t_BW / fin_width / h_c profiles from the zone values, check them,
                             write one csv per dimension (the plot is plotting.plot_channel_dimensions)
    load_profile(spec, x)    a dimension on the stations x, from a constant or one of those csvs
    calculate_geometry(...)  channel width a (and fin perimeter / area) from the circumference closure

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
so a is derived from the other dimensions and the local radius.

ASSUMPTIONS
-----------
Rectangular channels, constant n_channels
Linear variation is in axial distance x, not in area
The constant-radius barrel is found by contour_parser; if there is none, the "chamber" zone is
just the first station
"""

import os

import numpy as np
import pandas as pd

from .contour_parser import parse_contour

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


# =====================================================================================================
# Channel width from the circumference
# =====================================================================================================
def calculate_geometry(A, x, n_channels, wall_th, fin_width):
    """
    Channel width w_c [m] at every station: the outer circumference 2*pi*(r + wall_th) is split
    between n_channels fins of width fin_width and n_channels channels, which share what is left.
    wall_th and fin_width are scalars or per-station arrays.

    Returns (w_c, P_fin, Ac_fin): channel width, fin perimeter and fin cross-section area.
    """
    dx = x[1] - x[0]
    A = np.asarray(A, float)
    r = np.sqrt(A/np.pi)
    wall_th = np.broadcast_to(np.asarray(wall_th, float), r.shape)
    fin_width = np.broadcast_to(np.asarray(fin_width, float), r.shape)
    outer_circumference = 2*np.pi*(r + wall_th)
    w_c = (outer_circumference - n_channels * fin_width) / n_channels

    if np.any(w_c <= 0):
        i = int(np.argmin(w_c))
        raise ValueError(f"{n_channels} fins of {fin_width[i]*1e3:.2f} mm don't fit around the circumference at "
                         f"x = {np.asarray(x)[i]*1e3:.1f} mm - reduce n_channels or fin_width, or raise the wall thickness there")
    P_fin = 2*dx + 2*fin_width
    Ac_fin = dx*fin_width

    return w_c, P_fin, Ac_fin


# =====================================================================================================
# Profiles
# =====================================================================================================
def load_profile(spec, x, name="profile"):
    """A per-station array [m] on the stations `x`, from either a constant or a generated csv.

    spec : a number (constant along the engine) or the path to a two-column csv (x, value) as
           written by write_csvs. The csv is interpolated onto `x`, so it does not have to be on
           the same grid, but it does have to cover the whole span of `x`.
    """
    x = np.asarray(x, float)
    if isinstance(spec, (int, float, np.integer, np.floating)):
        vals = np.full(len(x), float(spec))
    else:
        df = pd.read_csv(spec)
        if df.shape[1] < 2:
            raise ValueError(f"{name}: {spec} needs two columns (x, value)")
        xs, vs = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float)
        order = np.argsort(xs)
        xs, vs = xs[order], vs[order]
        tol = 1e-9 + 1e-6 * abs(xs[-1] - xs[0])
        if x.min() < xs[0] - tol or x.max() > xs[-1] + tol:
            raise ValueError(f"{name}: {spec} spans x = {xs[0]:.5f}..{xs[-1]:.5f} m but the contour "
                             f"spans {x.min():.5f}..{x.max():.5f} m - regenerate it for this contour")
        vals = np.interp(x, xs, vs)

    if not np.all(np.isfinite(vals)) or np.any(vals <= 0):
        raise ValueError(f"{name}: values must be finite and positive (min {vals.min():.3e} m)")
    return vals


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
    """Collect every problem, then raise once so all of them are visible together.
    t_min_m: minimum hot wall thickness t_BW [m]; a_min_m: minimum channel width [m] (None = no check)."""
    errors = []

    for key, zones in zone_values_m.items():
        for zone, v in zones.items():
            if not np.isfinite(v) or v <= 0:
                errors.append(f"input {key}[{zone}] = {v * M_TO_MM:.4f} mm must be positive")

    def worst(arr, bad_mask):
        i = int(np.argmin(np.where(bad_mask, arr, np.inf)))
        return f"worst {arr[i] * M_TO_MM:.4f} mm at x = {x[i] * M_TO_MM:.1f} mm, {bad_mask.sum()} stations"

    if t_min_m is not None:
        bad = prof["t_BW"] < t_min_m * (1 - 1e-9)
        if bad.any():
            errors.append(f"wall thickness t_BW below the minimum {t_min_m * M_TO_MM:.4f} mm "
                          f"({worst(prof['t_BW'], bad)})")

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


def generate(contour_path, n_channels, zone_values_m, out_dir, min_wall_m=None, min_channel_m=None):
    """Build, validate and write the channel profiles.

    Returns (geo, profiles, breaks): the parsed contour, the four dimension arrays [m] and the
    (convergence start, throat) x positions, everything plotting.plot_channel_dimensions needs.
    """
    geo = parse_contour(contour_path)
    prof, breaks = build_profiles(geo, zone_values_m, n_channels)
    validate(geo["x"], prof, zone_values_m, min_wall_m, min_channel_m)

    print(f"All checks passed ({len(geo['x'])} stations, n_channels = {n_channels})")
    write_csvs(geo["x"], prof, out_dir)
    return geo, prof, breaks
