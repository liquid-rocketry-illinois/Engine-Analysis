"""
Independent check of chamber_failure_check.py.

Recomputes every safety factor straight from a raw temperature CSV with numpy
(separate code; only the input constants and material table are shared) and
compares against the script's results CSV. Works for both modes.

  python verify_crack.py ../casing_temps.csv no_liner_results.csv ring
  python verify_crack.py ../worst_case_casing_temps.csv worst_crack_results.csv crack 0.14
  python verify_crack.py ../stagnant_casing_temps.csv stagnant_crack_results.csv crack 1.0

The last number is the crack width in mm (crack mode only).
"""
import csv
import sys

import numpy as np

import chamber_failure_check as m

tab = np.array(m.MECH, dtype=float)


def prop(col, T_F):
    return np.interp(T_F, tab[:, 0], tab[:, col])


def trapz(y, x):
    return np.trapezoid(y, x, axis=-1)


def main(temps_csv, results_csv, mode, width=m.CRACK_WIDTH):
    raw = np.genfromtxt(temps_csv, delimiter=",", skip_header=1)
    t, T_K = raw[:, 0], raw[:, 1:]
    with open(temps_csv) as f:
        hdr = f.readline().strip().split(",")[1:]
    depth = np.array([float(h.split("_")[-1].replace("mm", "")) for h in hdr])
    res = list(csv.DictReader(open(results_csv)))

    P = m.P_CHAMBER * m.STARTUP_PRESSURE_FACTOR
    a = m.ID / 2
    b = a + m.WALL
    r = a + depth / 25.4
    Ac = np.pi / 4 * ((2 * b) ** 2 - (2 * a) ** 2)
    TF = (T_K - 273.15) * 1.8 + 32
    TrefF = (T_K[0].mean() - 273.15) * 1.8 + 32
    ok = TF <= m.T_MAX_F
    Tc = np.minimum(TF, m.T_MAX_F)
    UTS = np.where(ok, prop(1, Tc) * 1e3, 0)
    SY = np.where(ok, prop(2, Tc) * 1e3, 0)
    E, AL = prop(3, Tc) * 1e6, prop(4, Tc) * 1e-6
    dT = TF - TrefF

    # mean rise of the wall section and of the whole ring
    dTw = trapz(dT * r, r) / trapz(r, r)
    if mode == "crack":
        dTr = dTw * width / (np.pi * (a + b))
        Lh = m.CRACK_LENGTH
    else:
        dTr = dTw
        Lh = m.CLOSURE_LENGTH
    Er = prop(3, np.minimum(TrefF + dTr, m.T_MAX_F)) * 1e6
    ALr = prop(4, np.minimum(TrefF + dTr, m.T_MAX_F)) * 1e-6

    # thermal stresses
    if mode == "crack":
        thh = -E * AL * dT / (1 - m.NU)
        thr = np.zeros_like(thh)
        thz = thh
        Fs = width * trapz(np.minimum(np.abs(thh), SY), r)
    else:
        Em = prop(3, np.minimum(TrefF + dTw, m.T_MAX_F))[:, None] * 1e6
        Am = prop(4, np.minimum(TrefF + dTw, m.T_MAX_F))[:, None] * 1e-6
        f = dT * r
        I = np.concatenate([np.zeros((len(t), 1)),
                            np.cumsum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(r), axis=1)],
                           axis=1)
        It = I[:, -1:]
        c = Am * Em / (1 - m.NU)
        thr = c / r ** 2 * ((r ** 2 - a ** 2) / (b ** 2 - a ** 2) * It - I)
        thh = c * (1 / r ** 2 * ((r ** 2 + a ** 2) / (b ** 2 - a ** 2) * It + I) - dT)
        thz = c * (2 * It / (b ** 2 - a ** 2) - dT)
        Fs = np.zeros(len(t))

    # joint (written out independently)
    kr = m.N_RODS * m.ROD_E * m.ROD_AREA / (m.CLOSURE_LENGTH + 2 * m.FLANGE_THICKNESS)
    kc = Er * Ac / m.CLOSURE_LENGTH
    kf = m.FLANGE_STIFFNESS / 2
    Fi = m.PRELOAD_FRACTION * m.ROD_YIELD * m.ROD_AREA
    Fp = P * np.pi * (m.SEAL_DIAMETER / 2) ** 2
    km = 1 / (1 / kc + 1 / kf)
    Crod = kr / (kr + km)
    kb = 1 / (1 / kr + 1 / kf)
    Csep = kb / (kb + kc)
    dF = ALr * dTr * Lh / (1 / kr + 1 / kc + 1 / kf)
    bow = 2 * Fs * (a + b) / 2 / (m.N_RODS * m.ROD_CIRCLE_DIA / 2)
    rod = Fi + (dF + Crod * Fp) / m.N_RODS + bow
    Fy = m.ROD_YIELD * m.ROD_AREA
    sf_rod = np.where(rod > Fi, (Fy - Fi) / np.maximum(rod - Fi, 1e-12), np.inf)
    sf_sep = (m.N_RODS * Fi + dF) / ((1 - Csep) * Fp)
    Fclos = np.maximum(m.N_RODS * Fi + dF - (1 - Crod) * Fp, 0)
    szc = -Fclos / Ac

    # closure checks
    k = a * a / (b * b - a * a)
    ph = P * k * (1 + b * b / r ** 2)
    pr = P * k * (1 - b * b / r ** 2)

    def vm(s1, s2, s3):
        return np.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2))

    vmc = vm(ph + thh, pr + thr, szc[:, None] + thz)
    sf_hot = np.where(ok, SY / vmc, 0).min(axis=1)
    sh = P * a / m.WALL
    sf_u = trapz(UTS, r) / m.WALL / sh
    sf_y = trapz(SY, r) / m.WALL / vm(sh, -P / 2, szc)
    bore = ALr * dTr * a + a / Er * (ph[0] - m.NU * (-P + szc))
    sf_seal = m.ORING_SQUEEZE * m.ORING_CS / bore

    print(f"Largest difference vs. {results_csv} over {len(t)} timesteps:")
    for name, mine, key in (("burst", sf_u, "sf_ultimate"),
                            ("closure yield", sf_y, "sf_yield_pressure"),
                            ("hot face", sf_hot, "sf_yield_combined"),
                            ("rods", sf_rod, "sf_rod"),
                            ("joint separation", sf_sep, "sf_separation"),
                            ("seal", sf_seal, "sf_seal"),
                            ("rod force", rod, "rod_force_max_lb")):
        theirs = np.array([float(row[key]) for row in res])
        both_zero = (np.abs(theirs) < 1e-9) & (np.abs(mine) < 1e-9)
        both_inf = np.isinf(theirs) & np.isinf(mine)
        d = np.abs(mine - theirs) / np.maximum(np.abs(theirs), 1e-9)
        d[both_zero | both_inf] = 0
        print(f"   {name:18s} {np.nanmax(d) * 100:.4f} %")

    i = len(t) - 1
    print(f"\nHand check at t = {t[i]:g} s:")
    print(f"   Preload {Fi:,.0f} lb/rod x {m.N_RODS} = {m.N_RODS * Fi:,.0f} lb  -> "
          f"closure squeezed at {m.N_RODS * Fi / Ac / 1e3:.1f} ksi")
    print(f"   Closure average rise {dTr[i] * 5 / 9:.0f} K over {Lh:g} in -> grows "
          f"{ALr[i] * dTr[i] * Lh * 1e3:.2f} mil -> +{dF[i]:,.0f} lb total "
          f"(+{dF[i] / m.N_RODS:,.0f} lb/rod)")
    print(f"   Pressure end load {Fp:,.0f} lb; rods take {Crod[i]:.2f} of it")
    print(f"   Worst rod {rod[i]:,.0f} lb vs yield {Fy:,.0f} lb")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) < 3:
        sys.exit(__doc__)
    main(args[0], args[1], args[2],
         float(args[3]) / 25.4 if len(args) > 3 else m.CRACK_WIDTH)
