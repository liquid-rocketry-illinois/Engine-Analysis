"""
Preload-independent results: one figure per temperature case.

Runs each case with zero rod preload (nuts snug), so the closure checks show
only what heat and pressure do. Plots the wall temperatures and the safety
factors for burst, closure yield, hot-face yield and O-ring seal, with the
points where each drops below SF 2 and below SF 1 marked.

  python plot_preload_independent.py
    -> preload_independent_no_liner.png
       preload_independent_worst_crack.png
       preload_independent_stagnant_crack.png
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chamber_failure_check as m

# (output key, title, temperature CSV, mode, crack width in inches)
# CSVs come from ../WorstCase.py (no liner) and ../CrackRestricted.py (cracks).
CASES = [("no_liner", "No liner - full chamber heat on the whole closure (WorstCase.py)",
          "../casing_temps.csv", "ring", None),
         ("hottest", "Hottest flowing crack, 0.14 mm wide (hottest_casing_temps.csv)",
          "../hottest_casing_temps.csv", "crack", 0.14 / 25.4),
         ("worst_crack", "Worst plausible flowing crack, 0.14 mm wide (CrackRestricted.py)",
          "../worst_case_casing_temps.csv", "crack", 0.14 / 25.4),
         ("stagnant_crack", "Stagnant (sealed) crack, 1.00 mm wide (CrackRestricted.py)",
          "../stagnant_casing_temps.csv", "crack", 1.00 / 25.4)]
CHECKS = [(m.CHECK_BURST, "Burst", "#1baf7a"),
          (m.CHECK_BULGE, "Closure yield", "#6250d6"),
          (m.CHECK_HOTFACE, "Hot-face yield", "#eb6834"),
          (m.CHECK_SEAL, "O-ring seal", "#008300")]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FLOOR, TOP = 0.01, 200


def style(ax):
    ax.set_facecolor(SURF)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def plot_case(key, title, path, mode, width):
    t, d, p = m.read_wall_profiles(path)
    kw = {} if width is None else {"crack_width": width}
    r = m.run_profiles(t, d, p, mode, preload_fraction=0.0, **kw)
    n, req = len(t), r["required_sf"]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK})
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8.5), sharex=True,
                                   gridspec_kw={"height_ratios": [1, 1.6]})
    fig.patch.set_facecolor(SURF)
    style(ax1)
    style(ax2)

    # Temperatures
    ax1.plot(t, r["T_hot_K"], color=INK, lw=2, label="Inner (hot) surface")
    ax1.plot(t, r["T_outer_K"], color=INK2, lw=2, ls="--", label="Outer surface")
    top = max(r["T_hot_K"])
    for y, txt in ((m.T_MAX_K, "1089 K - end of strength data"),
                   (m.T_SOLIDUS_K, "1673 K - 304 starts to melt")):
        if y < top * 1.05:
            ax1.axhline(y, color=INK2, lw=1, ls=":")
            ax1.text(t[0], y, " " + txt, va="bottom", fontsize=8.5, color=INK2)
    ax1.set_ylabel("Temperature (K)")
    ax1.set_title("Closure wall temperature" + (" under the crack" if mode == "crack"
                                                else " (all the way around)"),
                  loc="left", fontweight="bold")
    ax1.legend(loc="lower right", frameon=False)

    # Safety factors
    summary = []
    # label positions (points from the marker) chosen so they don't overlap
    place = {("Burst", "SF"): (18, 40), ("Burst", "FAILS"): (22, -28),
             ("Closure yield", "SF"): (14, -62), ("Closure yield", "FAILS"): (14, -100),
             ("Hot-face yield", "SF"): (10, 30), ("Hot-face yield", "FAILS"): (10, 18),
             ("O-ring seal", "SF"): (10, 30), ("O-ring seal", "FAILS"): (10, -40)}
    for c, lbl, color in CHECKS:
        vals = [min(max(v, FLOOR), TOP) for v in r[m.SF_KEYS[c]]]
        ax2.plot(t, vals, color=color, lw=2, label=lbl)
        i2 = next((i for i in range(n) if r[m.SF_KEYS[c]][i] < req), None)
        i1 = next((i for i in range(n) if r[m.SF_KEYS[c]][i] < 1), None)
        for i, y, word in ((i2, req, f"SF < {req:g}"), (i1, 1, "FAILS")):
            if i is None or (word != "FAILS" and i1 == i2):
                continue
            ax2.plot(t[i], y, "o", ms=8, color=color, mec=SURF, mew=2, zorder=5)
            dx, dy = place[(lbl, "FAILS" if word == "FAILS" else "SF")]
            ax2.annotate(f"{lbl}: {word}\nt = {t[i]:.2f} s", (t[i], y), xytext=(dx, dy),
                         textcoords="offset points", fontsize=9,
                         bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=GRID))
        lowest = min(r[m.SF_KEYS[c]])
        summary.append(f"{lbl}: " + (f"fails at {t[i1]:.2f} s" if i1 is not None
                                      else f"lowest SF {lowest:.2f}"))
    ax2.axhline(req, color=INK, lw=1.4, ls="--")
    ax2.text(t[-1], req, f"SF = {req:g} required ", ha="right", va="bottom", fontsize=9)
    ax2.axhline(1, color=INK, lw=1.4)
    ax2.text(t[-1], 1, "SF = 1: fails ", ha="right", va="top", fontsize=9)
    ax2.set_yscale("log")
    ax2.set_ylim(FLOOR, TOP * 10)          # headroom so the legend clears the lines
    ax2.set_ylabel("Safety factor (log scale)")
    ax2.set_xlabel("Time (s)")
    ax2.set_title("Safety factors (heat + pressure only; independent of rod preload)",
                  loc="left", fontweight="bold")
    ax2.legend(loc="upper right", frameon=False, ncol=4)

    P = r["P_test_psi"][0]
    fig.suptitle(f"{title}\nOverture Mk1 closure, {P:.0f} psi",
                 x=0.04, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = f"preload_independent_{key}.png"
    fig.savefig(out, dpi=150, facecolor=SURF)
    plt.close(fig)
    print(f"{out}:  " + "; ".join(summary))


if __name__ == "__main__":
    for case in CASES:
        plot_case(*case)
