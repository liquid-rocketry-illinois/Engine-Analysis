"""
Safety-factor summary figure: no liner, worst plausible crack and stagnant
crack, at the Mk1 doc's 70% rod preload and at 10%.

  python plot_sf_summary.py            -> sf_summary.png + printed table
"""
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import chamber_failure_check as m

# (title, temperature CSV, mode, crack width in inches)
CASES = [("No liner (full exposure)", "../casing_temps.csv", "ring", None),
         ("Hottest crack (0.14 mm)", "../hottest_casing_temps.csv", "crack", 0.14 / 25.4),
         ("Worst plausible crack (0.14 mm)", "../worst_case_casing_temps.csv", "crack", 0.14 / 25.4),
         ("Stagnant crack (1.00 mm)", "../stagnant_casing_temps.csv", "crack", 1.00 / 25.4)]
PRELOADS = [(0.70, "70% rod preload (Mk1 doc)"), (0.10, "10% rod preload")]
LINES = [(m.CHECK_BURST, "Burst", "#1baf7a"), (m.CHECK_BULGE, "Closure yield", "#6250d6"),
         (m.CHECK_HOTFACE, "Hot face", "#eb6834"), (m.CHECK_ROD, "Rods", "#eda100"),
         (m.CHECK_SEP, "Joint", "#e87ba4"), (m.CHECK_SEAL, "Seal", "#008300")]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
FLOOR, TOP = 0.01, 200


def main():
    runs = {}
    for name, path, mode, width in CASES:
        t, d, p = m.read_wall_profiles(path)
        kw = {} if width is None else {"crack_width": width}
        for fr, _ in PRELOADS:
            runs[(name, fr)] = m.run_profiles(t, d, p, mode, preload_fraction=fr, **kw)

    # printed summary
    print(f"{'case':30s}{'preload':>8}" + "".join(f"{lbl:>14}" for _, lbl, _ in LINES))
    for (name, fr), r in runs.items():
        print(f"{name:30s}{fr * 100:7.0f}%" + "".join(
            f"{min(r[m.SF_KEYS[c]]):>14.2f}" for c, _, _ in LINES))

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.labelcolor": INK})
    fig, axes = plt.subplots(len(CASES), 2, figsize=(12, 14), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURF)
    for row, (name, _, _, _) in enumerate(CASES):
        for col, (fr, ptitle) in enumerate(PRELOADS):
            ax = axes[row][col]
            r = runs[(name, fr)]
            ax.set_facecolor(SURF)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            for c, lbl, color in LINES:
                vals = [min(max(v, FLOOR), TOP) for v in r[m.SF_KEYS[c]]]
                ax.plot(r["time_s"], vals, color=color, lw=2, label=lbl)
            ax.axhline(2, color=INK, lw=1.3, ls="--")
            ax.axhline(1, color=INK, lw=1.3)
            ax.set_yscale("log")
            ax.set_ylim(FLOOR, TOP)
            lowest = min(r["min_sf"])
            fails = [lbl for c, lbl, _ in LINES if min(r[m.SF_KEYS[c]]) < 1]
            verdict = ("FAILS: " + ", ".join(fails)) if fails else (
                "PASSES SF 2" if lowest >= 2 else f"survives, lowest SF {lowest:.2f}")
            ax.set_title(f"{name}, {ptitle}\n{verdict}", loc="left", fontsize=10,
                         fontweight="bold")
            if col == 0:
                ax.set_ylabel("Safety factor (log)")
            if row == len(CASES) - 1:
                ax.set_xlabel("Time (s)")
    axes[0][1].text(10, 2, "SF = 2 required ", ha="right", va="bottom", fontsize=8.5)
    axes[0][1].text(10, 1, "SF = 1 fails ", ha="right", va="top", fontsize=8.5)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False)
    fig.suptitle(f"Overture Mk1 closure - safety factors at "
                 f"{m.P_CHAMBER * m.STARTUP_PRESSURE_FACTOR:.0f} psi",
                 x=0.04, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    fig.savefig("sf_summary.png", dpi=150, facecolor=SURF)
    print("Saved sf_summary.png")


if __name__ == "__main__":
    main()
