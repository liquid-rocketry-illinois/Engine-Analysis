import os
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

import ezdxf

"""
The purpose of this script is to read engine_contour.dxf into something usable: the radius
profile as a table of x and r, a CSV of it, and a plot of the contour.

INPUTS
------
path : path to the DXF (defaults to engine_contour.dxf next to this script)

OUTPUTS
-------
contour : DataFrame with columns x [axial station] and r [radius], sorted by x
Printed : per-entity summary and the axial/radial extents
Written : <stem>_contour.csv next to the DXF - two columns, x and r
Shown   : plot of the contour, colored by layer, equal aspect

ASSUMPTIONS
-----------
The drawing holds only LINE and LWPOLYLINE entities, all in modelspace, on a flat z=0 plane.
The polylines carry no bulges, so their vertices are the geometry exactly. Anything else in a future DXF (arcs, splines, blocks, text) is reported
as skipped.

The header claims $INSUNITS = mm, but the contour is 0.19 units long with a 0.0174 throat
radius, so the geometry is really in METERS and the header tag is wrong. Units are left
unlabeled below rather than repeating the bad tag.
"""


def read_points(path):
    """Every vertex in the drawing as a long-format DataFrame: layer, type, seq, x, y."""
    doc = ezdxf.readfile(path)
    msp = doc.modelspace()

    rows = []
    skipped = []
    for i, e in enumerate(msp):
        kind = e.dxftype()
        if kind == "LWPOLYLINE":
            verts = e.get_points("xy")
        elif kind == "LINE":
            verts = [(e.dxf.start.x, e.dxf.start.y), (e.dxf.end.x, e.dxf.end.y)]
        else:
            skipped.append(kind)
            continue
        for seq, (x, y) in enumerate(verts):
            rows.append((i, kind, e.dxf.layer, seq, float(x), float(y)))

    if skipped:
        print(f"  ! skipped {len(skipped)} entity/entities this reader does not handle: "
              f"{sorted(set(skipped))}")

    return pd.DataFrame(rows, columns=["entity", "type", "layer", "seq", "x", "y"])


def contour_table(pts):
    """Collapse the drawing to the radius profile: one row per station, columns x and r.

    The two wall layers are exact mirrors of each other about y=0, so one of them carries the
    whole profile - r is just |y| along that wall. The centerline is dropped; it is r=0 by
    definition and adds nothing.
    """
    wall = pts[pts.layer.str.upper().str.contains("UPPER")]
    if wall.empty:  # no layer named *UPPER* - fall back to any non-centerline geometry
        wall = pts[~pts.layer.str.upper().str.contains("CENTER")]
    if wall.empty:
        return pd.DataFrame(columns=["x", "r"])

    out = pd.DataFrame({"x": wall.x.values, "r": wall.y.abs().values}).sort_values("x")
    # The vertices come out in drawing order, which is along the axis apart from float noise.
    # The export also repeats a vertex at the throat, the two copies differing by ~1e-17 - keep
    # one, otherwise x is not strictly increasing and interpolating r(x) hits a zero-width step.
    out = out[~out.x.round(12).duplicated()]
    return out.reset_index(drop=True)


def summarize(pts, path):
    """Print what came out of the file."""
    print("=" * 70)
    print(f"FILE   {os.path.abspath(path)}")
    print("=" * 70)

    print("\n--- ENTITIES ---")
    for (_, kind, layer), grp in pts.groupby(["entity", "type", "layer"], sort=True):
        print(f"  {layer:<12} {kind:<11} {len(grp):>4} points   "
              f"x {grp.x.min():.6f} .. {grp.x.max():.6f}   "
              f"y {grp.y.min():.6f} .. {grp.y.max():.6f}")

    print("\n--- EXTENTS ---")
    print(f"  x (axial)  {pts.x.min():.6f} .. {pts.x.max():.6f}   span {np.ptp(pts.x):.6f}")
    print(f"  y (radial) {pts.y.min():.6f} .. {pts.y.max():.6f}   span {np.ptp(pts.y):.6f}")

    # the wall is what the analysis code cares about, so call out the throat
    wall = pts[pts.layer.str.upper().str.contains("UPPER")]
    if not wall.empty:
        throat = wall.loc[wall.y.idxmin()]
        print(f"\n  upper wall: throat r = {throat.y:.6f} at x = {throat.x:.6f}, "
              f"exit r = {wall.iloc[-1].y:.6f}")


def plot_points(pts, title=""):
    """Draw the contour, one color per layer."""
    fig, ax = plt.subplots(figsize=(11, 5))
    colors = plt.get_cmap("tab10").colors

    for i, (layer, grp) in enumerate(pts.groupby("layer", sort=True)):
        label = layer  # only the first entity of a layer gets the legend entry
        for _, ent in grp.groupby("entity", sort=True):
            ent = ent.sort_values("seq")
            ax.plot(ent.x, ent.y, lw=1.2, color=colors[i % len(colors)], label=label)
            label = None

    ax.set_aspect("equal", adjustable="box")  # a contour is meaningless if x and y differ
    ax.set_xlabel("x (axial)")
    ax.set_ylabel("y (radial)")
    ax.set_title(title)
    ax.grid(True, lw=0.3, alpha=0.4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    return ax


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "engine_contour.dxf")
    if not os.path.isfile(path):
        sys.exit(f"no such file: {path}")

    pts = read_points(path)
    if pts.empty:
        sys.exit("no LINE or LWPOLYLINE geometry found in this file")

    summarize(pts, path)

    contour = contour_table(pts)
    out = os.path.splitext(path)[0] + ".csv"
    contour.to_csv(out, index=False)
    print(f"\ncontour -> {out}  ({len(contour)} stations, columns x and r)")

    plot_points(pts, title=os.path.basename(path))
    plt.show()
    return pts


if __name__ == "__main__":
    main()
