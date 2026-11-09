"""
Overture Mk1 closure - failure check over a temperature-vs-time history
=======================================================================

Hardware (from the Mk1 Master Document, sections 6.1-6.3 and Appendix B.4):
  * Closure: 304L seamless pipe, 4.00" ID x 0.25" wall, 12" long.
  * 8 x 7/16"-20 ASTM A193 B7 threaded rods (105 ksi yield) with lock nuts
    clamp the upper and lower 304 retaining flanges against the closure ends.
  * Injector manifold and graphite nozzle seal on the closure bore with -240
    O-rings (0.139" cross-section).

Loads at every timestep:
  * Test pressure = STARTUP_PRESSURE_FACTOR x P_CHAMBER (default 1.5 x 220 = 330 psi).
  * Thermal stress from the temperature profile through the wall.
  * Rod preload, and the extra rod load when the closure grows lengthwise
    from heating while the rods (outside, cool) do not.

Checks (SF = strength / load; SF < 1 means it happens):
  1. Burst         pressure hoop load vs. ultimate strength through the wall
  2. Bulging       pressure hoop + rod clamp compression (von Mises) vs. yield
  3. Hot face      thermal + pressure + clamp stress at the worst point vs. yield
  4. Rods          rod load added on top of preload vs. what is left before
                   yield - same method as Mk1 doc 6.3. SF < 1 = rods yield.
  5. Joint         clamp force vs. the pressure load trying to lift the flanges
                   off the closure. SF < 1 = flanges separate, seals leak.
  6. Seal          O-ring squeeze vs. how much the closure bore grows
                   (radial thermal + pressure growth). SF < 1 = seal loses squeeze.

Modes
-----
  --wall FILE   Temperatures through the wall supplied (CSV), applied all the
                way around the closure (e.g. stagnant / worst-case casing temps).
  --crack FILE  Same CSV format, but only along ONE axial crack in the ablative
                (a hot strip; the rest of the ring stays cold).
  FILE / --temps  Inner-wall temperature only; a heat-conduction model fills in
                the rest of the wall (uniform heating all the way around).

Wall CSV format: time_s, then one temperature column (K) per depth with the
depth in mm in the header, e.g. "T_center_0.952mm" (0 mm = inner surface).

Assumptions (change in the INPUTS block below)
-----------
* Short run: short-time strength data, no creep.
* 304L strengths = 304 table scaled by the room-temperature ratio
  (yield 25/30, ultimate 70/75). Steel above 1089 K (end of the data) carries
  no load.
* Rods stay at the assembly temperature (they are outside, in air).
* Flange stiffness from the Mk1 doc ANSYS run (5000 N -> 6.04e-6 m deflection).
* Flange thickness 0.5" and rod bolt circle 5.0" are ESTIMATED by scaling the
  Fig. 15-16 drawing (Appendix A has no dimensions). Please confirm.
* Initial O-ring squeeze 20% of cross-section (typical static gland). Parts
  inside the bore (injector, nozzle) are assumed not to grow - conservative.
* Crack mode: crack width CRACK_WIDTH sets how much the whole closure heats
  (and grows); the hot strip itself is treated as fully restrained.

Usage
-----
  python chamber_failure_check.py --wall worst_case_casing_temps.csv --plot worst.png
  python chamber_failure_check.py --crack casing_temps.csv --out crack.csv --plot crack.png
  python chamber_failure_check.py --wall stagnant_casing_temps.csv
  python chamber_failure_check.py example_profile.csv
  python chamber_failure_check.py --temps 280,500,700 --dt 0.5

  options: --p-chamber 220  --pressure-factor 1.5  --sf 2.0  --preload 0.70
           --crack-width 0.25  --out results.csv  --plot results.png
           --stresses  --preload-sweep
"""

import argparse
import csv
import math
import re
import sys

# ============================================================================
# INPUTS
# ============================================================================
# Pressure and requirement
P_CHAMBER = 220.0               # psi, steady chamber pressure
STARTUP_PRESSURE_FACTOR = 1.5   # startup spike: test pressure = 1.5 x 220 = 330 psi
REQUIRED_SF = 2.0               # minimum acceptable safety factor

# Closure (Mk1 doc 6.1, B.4)
ID = 4.00                       # in
WALL = 0.25                     # in
CLOSURE_LENGTH = 12.0           # in
CLOSURE_MATERIAL = "304L"       # "304" or "304L"
CRACK_LENGTH = 7.98             # in, chamber length (where an ablative crack can run)
CRACK_WIDTH = 0.25              # in, ASSUMED width of the hot strip (crack mode)

# Threaded rods (Mk1 doc 6.3, B.4)
N_RODS = 8
ROD_AREA = 0.1187               # in^2, tensile stress area of 7/16"-20
ROD_YIELD = 105e3               # psi, ASTM A193 B7
ROD_E = 29.7e6                  # psi
ROD_ALPHA = 6.4e-6              # 1/F
PRELOAD_FRACTION = 0.70         # preload as a fraction of rod yield (Mk1 doc 6.3)
ROD_CIRCLE_DIA = 5.0            # in, ESTIMATED from Fig. 15
FLANGE_THICKNESS = 0.5          # in, ESTIMATED from Fig. 16
FLANGE_STIFFNESS = (5000 * 0.2248) / (6.0369e-6 * 39.37)  # lb/in each: doc ANSYS 5000 N -> 6.04e-6 m

# Seals (Mk1 doc B.1, B.2)
SEAL_DIAMETER = ID              # in, O-rings seal on the closure bore
ORING_CS = 0.139                # in, -240 O-ring cross-section
ORING_SQUEEZE = 0.20            # ASSUMED initial squeeze, fraction of cross-section

# Environment / heat model (inner-temperature mode only)
T_AMBIENT_K = 280.4             # K (45 F)
H_OUTER = 10.0                  # W/m^2-K, still air outside
N_NODES = 41
NU = 0.29
RHO = 7900.0                    # kg/m^3
T_SOLIDUS_K = 1673.0            # K, 304 starts to melt

# ----------------------------------------------------------------------------
# 304 SS (annealed) properties vs. temperature
# T (F), UTS (ksi), Yield (ksi), E (Msi), mean CTE from 70 F (micro-in/in/F)
# ----------------------------------------------------------------------------
MECH_304 = [
    (-20,   75.0,  30.0,  28.6,  8.2),
    (100,   75.0,  30.0,  28.1,  8.6),
    (200,   71.0,  25.0,  27.6,  8.9),
    (300,   66.2,  22.4,  27.0,  9.2),
    (400,   64.0,  20.7,  26.5,  9.5),
    (500,   63.4,  19.4,  25.8,  9.7),
    (600,   63.4,  18.4,  25.3,  9.9),
    (700,   63.4,  17.6,  24.8, 10.0),
    (800,   62.8,  16.9,  24.1, 10.2),
    (900,   61.5,  16.2,  23.5, 10.3),
    (1000,  58.0,  15.6,  22.8, 10.4),
    (1100,  52.0,  15.0,  22.1, 10.5),
    (1200,  45.0,  14.0,  21.2, 10.6),
    (1300,  36.0,  12.5,  20.2, 10.7),
    (1400,  29.0,  11.5,  19.2, 10.8),
    (1500,  23.0,  10.5,  18.1, 10.9),
]
_SCALE = {"304": (1.0, 1.0), "304L": (70 / 75, 25 / 30)}[CLOSURE_MATERIAL]
MECH = [(T, u * _SCALE[0], y * _SCALE[1], E, a) for T, u, y, E, a in MECH_304]
T_MAX_F = MECH[-1][0]
T_MAX_K = (T_MAX_F - 32) * 5 / 9 + 273.15

# Thermal properties: T (K), conductivity k (W/m-K), specific heat cp (J/kg-K)
THERM = [
    (200,  12.6, 402), (300,  14.9, 477), (400,  16.6, 515), (600,  19.8, 557),
    (800,  22.6, 582), (1000, 25.4, 611), (1200, 28.0, 640),
]


def k_to_f(T_K):
    return (T_K - 273.15) * 9 / 5 + 32


def _interp(table, x, col):
    """Linear interpolation in a table, clamped at both ends."""
    if x <= table[0][0]:
        return table[0][col]
    if x >= table[-1][0]:
        return table[-1][col]
    for r0, r1 in zip(table, table[1:]):
        if r0[0] <= x <= r1[0]:
            f = (x - r0[0]) / (r1[0] - r0[0])
            return r0[col] + f * (r1[col] - r0[col])


def mech(T_F):
    """(UTS psi, Sy psi, E psi, alpha 1/F) of the closure material."""
    return (_interp(MECH, T_F, 1) * 1e3, _interp(MECH, T_F, 2) * 1e3,
            _interp(MECH, T_F, 3) * 1e6, _interp(MECH, T_F, 4) * 1e-6)


def _trapz(y, x):
    return sum(0.5 * (y0 + y1) * (x1 - x0)
               for x0, x1, y0, y1 in zip(x, x[1:], y, y[1:]))


def _series(*ks):
    return 1.0 / sum(1.0 / k for k in ks)


def von_mises(s1, s2, s3):
    return math.sqrt(0.5 * ((s1 - s2) ** 2 + (s2 - s3) ** 2 + (s3 - s1) ** 2))


def sf(strength, load):
    return math.inf if load <= 0 else max(strength, 0.0) / load


A_CLOSURE = math.pi / 4 * ((ID + 2 * WALL) ** 2 - ID ** 2)   # in^2
L_GRIP = CLOSURE_LENGTH + 2 * FLANGE_THICKNESS                # in, rod length between nuts


# ============================================================================
# Stresses
# ============================================================================
def lame(P, a, b, r):
    """Pressure stresses (hoop, radial) in an open-ended thick cylinder. The
    closure does not carry the pressure end load - the rods do - so its axial
    stress comes from the rod clamp instead (see joint_state)."""
    k = a * a / (b * b - a * a)
    return P * k * (1 + b * b / r ** 2), P * k * (1 - b * b / r ** 2)


def thermal_ring(r, dT_F, E, alpha):
    """Thermal stress for a radial temperature profile applied all the way
    around (long cylinder, zero net axial force; Timoshenko).
    Returns lists (hoop, radial, axial)."""
    a, b = r[0], r[-1]
    f = [d * ri for d, ri in zip(dT_F, r)]
    I = [0.0]
    for i in range(1, len(r)):
        I.append(I[-1] + 0.5 * (f[i] + f[i - 1]) * (r[i] - r[i - 1]))
    It = I[-1]
    c = alpha * E / (1 - NU)
    hoop, rad, ax = [], [], []
    for ri, Ii, d in zip(r, I, dT_F):
        rad.append(c / ri ** 2 * ((ri ** 2 - a ** 2) / (b ** 2 - a ** 2) * It - Ii))
        hoop.append(c * (1 / ri ** 2 * ((ri ** 2 + a ** 2) / (b ** 2 - a ** 2) * It + Ii) - d))
        ax.append(c * (2 * It / (b ** 2 - a ** 2) - d))
    return hoop, rad, ax


# ============================================================================
# Rods, flanges and closure acting as one bolted joint
# ============================================================================
def joint_state(P, dT_ring_F, E_closure, alpha_closure, heated_length,
                preload_fraction, F_strip=0.0, r_mean=None):
    """Loads in the rod / flange / closure joint.

    dT_ring_F  : average temperature rise of the whole closure cross-section
    F_strip    : (crack mode) compressive force in the hot strip, which tries
                 to bow the closure and loads the rods on that side more
    Returns a dict of forces (lb) and stiffnesses.
    """
    k_rods = N_RODS * ROD_E * ROD_AREA / L_GRIP
    k_clos = E_closure * A_CLOSURE / CLOSURE_LENGTH
    k_flng = FLANGE_STIFFNESS / 2                     # two flanges in series

    F_i = preload_fraction * ROD_YIELD * ROD_AREA     # per rod
    F_i_tot = N_RODS * F_i
    F_p = P * math.pi / 4 * SEAL_DIAMETER ** 2        # pressure end load

    # Share of the pressure load that adds to rod tension. Flanges are put on
    # whichever side is conservative for each check.
    C_rod = k_rods / (k_rods + _series(k_clos, k_flng))    # for rod load
    kb = _series(k_rods, k_flng)
    C_sep = kb / (kb + k_clos)                              # for separation

    # Closure grows lengthwise; rods stay at assembly temperature
    growth = alpha_closure * dT_ring_F * heated_length
    dF_th = growth / (1 / k_rods + 1 / k_clos + 1 / k_flng)

    # Lopsided heating (one crack) bows the closure; worst rod picks up extra
    bow = 0.0
    if F_strip and r_mean:
        bow = 2 * F_strip * r_mean / (N_RODS * ROD_CIRCLE_DIA / 2)

    rod_avg = F_i + (dF_th + C_rod * F_p) / N_RODS
    rod_max = rod_avg + bow
    F_y = ROD_YIELD * ROD_AREA
    sf_rod = math.inf if rod_max <= F_i else (F_y - F_i) / (rod_max - F_i)

    clamp_hold = F_i_tot + dF_th                       # what holds the joint shut
    lift = (1 - C_sep) * F_p                           # what pressure removes
    sf_sep = sf(clamp_hold, lift)
    closure_force = max(F_i_tot + dF_th - (1 - C_rod) * F_p, 0.0)

    return {"F_i": F_i, "F_y": F_y, "F_p": F_p, "dF_th": dF_th, "bow": bow,
            "rod_max": rod_max, "sf_rod": sf_rod, "sf_sep": sf_sep,
            "clamp_left": clamp_hold - lift, "closure_force": closure_force,
            "growth": growth, "C_rod": C_rod, "C_sep": C_sep}


# ============================================================================
# One timestep: every check
# ============================================================================
CHECK_BURST, CHECK_BULGE, CHECK_HOTFACE = "burst", "bulging", "hot-face yield"
CHECK_ROD, CHECK_SEP, CHECK_SEAL = "rod yield", "joint separation", "seal gap"
SF_KEYS = {CHECK_BURST: "sf_ultimate", CHECK_BULGE: "sf_yield_pressure",
           CHECK_HOTFACE: "sf_yield_combined", CHECK_ROD: "sf_rod",
           CHECK_SEP: "sf_separation", CHECK_SEAL: "sf_seal"}
FAILURE_TEXT = {
    CHECK_BURST: "BURST (ultimate failure)",
    CHECK_BULGE: "CLOSURE YIELD (pressure + rod clamp: wall shortens/bulges, rods lose preload)",
    CHECK_HOTFACE: "HOT-FACE YIELD (permanent deformation from heat + pressure)",
    CHECK_ROD: "ROD YIELD (threaded rods stretch permanently, lose preload)",
    CHECK_SEP: "JOINT SEPARATION (flanges lift off the closure, seals leak)",
    CHECK_SEAL: "SEAL GAP (bore grows past the O-ring squeeze, seals leak)",
}

KEYS = ["time_s", "T_hot_K", "T_outer_K", "P_test_psi",
        "hoop_pressure_inner_psi", "hoop_thermal_inner_psi",
        "hoop_combined_inner_psi", "hoop_combined_outer_psi",
        "closure_axial_psi", "vm_membrane_psi", "vm_combined_max_psi",
        "rod_force_max_lb", "rod_stress_max_psi", "rod_thermal_add_lb",
        "joint_clamp_left_lb", "closure_growth_in", "bore_growth_in",
        "ring_mean_rise_K", "wall_above_1089K_mm", "wall_melted_mm",
        "sf_ultimate", "sf_yield_pressure", "sf_yield_combined",
        "sf_rod", "sf_separation", "sf_seal",
        "min_sf", "governing_check", "sf_below_required", "failure"]


def _length_above(r, T, limit):
    """Length of wall where linear-interpolated T > limit (units of r)."""
    total = 0.0
    for r0, r1, t0, t1 in zip(r, r[1:], T, T[1:]):
        if t0 > limit and t1 > limit:
            total += r1 - r0
        elif (t0 > limit) != (t1 > limit):
            total += (max(t0, t1) - limit) / abs(t1 - t0) * (r1 - r0)
    return total


def evaluate_step(t, r, T_K, P, mode, T_ref_K, required_sf,
                  preload_fraction=PRELOAD_FRACTION, crack_width=CRACK_WIDTH):
    """All checks for one timestep. r in inches (inner to outer), T_K the
    temperature at each r. mode 'ring' (heated all around) or 'crack'."""
    a, b = r[0], r[-1]
    t_wall = b - a
    T_ref_F = k_to_f(T_ref_K)
    T_F = [k_to_f(x) for x in T_K]
    ok = [Tf <= T_MAX_F for Tf in T_F]
    props = [mech(min(Tf, T_MAX_F)) for Tf in T_F]
    uts = [p[0] if o else 0.0 for p, o in zip(props, ok)]
    sy = [p[1] if o else 0.0 for p, o in zip(props, ok)]
    dT = [Tf - T_ref_F for Tf in T_F]

    # Average temperature rise of the wall section, and of the whole ring
    dT_wall = _trapz([d * ri for d, ri in zip(dT, r)], r) / _trapz(r, r)
    if mode == "crack":
        dT_ring = dT_wall * min(crack_width / (math.pi * (a + b)), 1.0)
        heated = CRACK_LENGTH
    else:
        dT_ring = dT_wall
        heated = CLOSURE_LENGTH
    _, _, E_ring, al_ring = mech(min(T_ref_F + dT_ring, T_MAX_F))

    # Local thermal stresses
    if mode == "crack":
        th_h = [-p[2] * p[3] * d / (1 - NU) for p, d in zip(props, dT)]
        th_r = [0.0] * len(r)
        th_z = th_h[:]
        # Force the hot strip pushes with (capped at what it can carry)
        F_strip = crack_width * _trapz([min(abs(h), s) for h, s in zip(th_h, sy)], r)
    else:
        _, _, E_m, a_m = mech(min(T_ref_F + dT_wall, T_MAX_F))
        th_h, th_r, th_z = thermal_ring(r, dT, E_m, a_m)
        F_strip = 0.0

    j = joint_state(P, dT_ring, E_ring, al_ring, heated, preload_fraction,
                    F_strip, (a + b) / 2)
    sz_clamp = -j["closure_force"] / A_CLOSURE

    # 3) Hot face: worst point through the wall
    sf_hot, vm_c_max = math.inf, 0.0
    for i, ri in enumerate(r):
        ph, pr = lame(P, a, b, ri)
        vm = von_mises(ph + th_h[i], pr + th_r[i], sz_clamp + th_z[i])
        vm_c_max = max(vm_c_max, vm)
        sf_hot = min(sf_hot, sf(sy[i], vm) if ok[i] else 0.0)

    # 1) Burst and 2) bulging: membrane stresses vs. through-wall strength
    s_hoop = P * a / t_wall
    vm_mem = von_mises(s_hoop, -P / 2, sz_clamp)
    sf_u = sf(_trapz(uts, r) / t_wall, s_hoop)
    sf_yp = sf(_trapz(sy, r) / t_wall, vm_mem)

    # 6) Seal: bore growth (thermal + pressure) vs. O-ring squeeze
    ph_a, _ = lame(P, a, b, a)
    bore = al_ring * dT_ring * a + a / E_ring * (ph_a - NU * (-P + sz_clamp))
    sf_seal = sf(ORING_SQUEEZE * ORING_CS, bore)

    checks = {CHECK_BURST: sf_u, CHECK_BULGE: sf_yp, CHECK_HOTFACE: sf_hot,
              CHECK_ROD: j["sf_rod"], CHECK_SEP: j["sf_sep"], CHECK_SEAL: sf_seal}
    failed = [FAILURE_TEXT[n] for n, v in checks.items() if v < 1]
    low = [n for n, v in checks.items() if v < required_sf]
    ph_in, _ = lame(P, a, b, a)
    ph_out, _ = lame(P, a, b, b)
    return dict(zip(KEYS, [
        t, T_K[0], T_K[-1], P,
        ph_in, th_h[0], ph_in + th_h[0], ph_out + th_h[-1],
        sz_clamp, vm_mem, vm_c_max,
        j["rod_max"], j["rod_max"] / ROD_AREA, j["dF_th"] / N_RODS + j["bow"],
        j["clamp_left"], j["growth"], bore,
        dT_ring * 5 / 9,
        _length_above(r, T_K, T_MAX_K) * 25.4,
        _length_above(r, T_K, T_SOLIDUS_K) * 25.4,
        sf_u, sf_yp, sf_hot, j["sf_rod"], j["sf_sep"], sf_seal,
        min(checks.values()), min(checks, key=checks.get),
        f"YES ({', '.join(low)})" if low else "NO",
        "; ".join(failed) if failed else "None"]))


def _collect(rows, meta):
    out = {k: [row[k] for row in rows] for k in KEYS}
    out.update(meta)
    return out


def _meta(mode, required_sf, pressure_factor, preload_fraction, T_ref_K, crack_width):
    return {"mode": mode, "required_sf": required_sf,
            "pressure_factor": pressure_factor, "preload_fraction": preload_fraction,
            "T_ref_K": T_ref_K, "crack_width": crack_width}


# ============================================================================
# Mode: wall temperatures supplied (ring or crack)
# ============================================================================
def read_wall_profiles(path):
    """CSV of time_s + one temperature column (K) per depth (depth in mm in
    each header, e.g. 'T_center_0.952mm'). Returns (times, depths_mm, profiles)."""
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r]
    depths = []
    for h in rows[0][1:]:
        m = re.search(r"(\d+(?:\.\d+)?)\s*mm", h)
        if not m:
            raise ValueError(f"column header '{h}' has no depth in mm")
        depths.append(float(m.group(1)))
    times = [float(row[0]) for row in rows[1:]]
    profiles = [[float(x) for x in row[1:]] for row in rows[1:]]
    return times, depths, profiles


def run_profiles(times_s, depths_mm, profiles_K, mode="ring", p_chamber=P_CHAMBER,
                 pressure_factor=STARTUP_PRESSURE_FACTOR, required_sf=REQUIRED_SF,
                 preload_fraction=PRELOAD_FRACTION, crack_width=CRACK_WIDTH,
                 T_ref_K=None):
    """Check every timestep of a through-wall temperature history.
    mode 'ring' = heated all the way around, 'crack' = one axial hot strip."""
    if abs(depths_mm[-1] - WALL * 25.4) > 0.02 * WALL * 25.4:
        raise ValueError(f"profile depth goes to {depths_mm[-1]:.3f} mm, but the "
                         f"wall is {WALL * 25.4:.3f} mm thick")
    P = p_chamber * pressure_factor
    r = [ID / 2 + d / 25.4 for d in depths_mm]
    if T_ref_K is None:
        T_ref_K = sum(profiles_K[0]) / len(profiles_K[0])
    rows = [evaluate_step(t, r, prof, P, mode, T_ref_K, required_sf,
                          preload_fraction, crack_width)
            for t, prof in zip(times_s, profiles_K)]
    return _collect(rows, _meta(mode, required_sf, pressure_factor,
                                preload_fraction, T_ref_K, crack_width))


# backwards-compatible name
def run_crack(times_s, depths_mm, profiles_K, **kw):
    return run_profiles(times_s, depths_mm, profiles_K, mode="crack", **kw)


# ============================================================================
# Mode: inner temperature only -> heat conduction fills in the wall
# ============================================================================
IN_TO_M = 0.0254


class Wall:
    def __init__(self, T_init_K, T_amb_K, h_outer):
        self.a = ID / 2 * IN_TO_M
        self.b = (ID / 2 + WALL) * IN_TO_M
        self.dr = (self.b - self.a) / (N_NODES - 1)
        self.r = [self.a + i * self.dr for i in range(N_NODES)]
        self.T = [T_init_K] * N_NODES
        self.T_amb = T_amb_K
        self.h = h_outer
        alpha_max = max(k for _, k, _ in THERM) / (RHO * min(c for _, _, c in THERM))
        self.dt_max = 0.4 * self.dr ** 2 / alpha_max

    def advance(self, t0, t1, Tin0, Tin1):
        span = t1 - t0
        if span <= 0:
            self.T[0] = Tin1
            return
        n = max(1, math.ceil(span / self.dt_max))
        dt = span / n
        r, dr, N = self.r, self.dr, N_NODES
        for s in range(1, n + 1):
            T = self.T
            k = [_interp(THERM, Ti, 1) for Ti in T]
            cp = [_interp(THERM, Ti, 2) for Ti in T]
            new = T[:]
            new[0] = Tin0 + (Tin1 - Tin0) * s / n
            for i in range(1, N - 1):
                kw, ke = 0.5 * (k[i] + k[i - 1]), 0.5 * (k[i] + k[i + 1])
                q = (ke * (r[i] + dr / 2) * (T[i + 1] - T[i])
                     - kw * (r[i] - dr / 2) * (T[i] - T[i - 1])) / dr
                new[i] = T[i] + dt * q / (RHO * cp[i] * r[i] * dr)
            i = N - 1
            kw = 0.5 * (k[i] + k[i - 1])
            q = (-kw * (r[i] - dr / 2) * (T[i] - T[i - 1]) / dr
                 - self.h * r[i] * (T[i] - self.T_amb))
            new[i] = T[i] + dt * q / (RHO * cp[i] * r[i] * dr / 2)
            self.T = new


def run_history(times_s, temps_K, p_chamber=P_CHAMBER,
                pressure_factor=STARTUP_PRESSURE_FACTOR, required_sf=REQUIRED_SF,
                T_amb_K=T_AMBIENT_K, h_outer=H_OUTER,
                preload_fraction=PRELOAD_FRACTION):
    """Inner-wall temperature history (K) -> conduction -> every check."""
    if len(times_s) != len(temps_K):
        raise ValueError("times and temperatures must be the same length")
    if any(t1 <= t0 for t0, t1 in zip(times_s, times_s[1:])):
        raise ValueError("times must be strictly increasing")
    P = p_chamber * pressure_factor
    wall = Wall(T_amb_K, T_amb_K, h_outer)
    r = [ri / IN_TO_M for ri in wall.r]
    rows = []
    t_prev, T_prev = times_s[0], temps_K[0]
    wall.T[0] = temps_K[0]
    for t, T_hot in zip(times_s, temps_K):
        wall.advance(t_prev, t, T_prev, T_hot)
        t_prev, T_prev = t, T_hot
        rows.append(evaluate_step(t, r, wall.T, P, "ring", T_amb_K, required_sf,
                                  preload_fraction))
    return _collect(rows, _meta("ring", required_sf, pressure_factor,
                                preload_fraction, T_amb_K, None))


# ============================================================================
# Output
# ============================================================================
def _sf_str(x):
    return "inf" if math.isinf(x) else (">99" if x > 99 else f"{x:.2f}")


SHORT = {"None": "none", FAILURE_TEXT[CHECK_BURST]: "BURST",
         FAILURE_TEXT[CHECK_BULGE]: "CLOSURE YIELD", FAILURE_TEXT[CHECK_HOTFACE]: "HOT FACE",
         FAILURE_TEXT[CHECK_ROD]: "RODS", FAILURE_TEXT[CHECK_SEP]: "JOINT",
         FAILURE_TEXT[CHECK_SEAL]: "SEAL"}

# (check, plain-language question, what failure means)
CHECKS = [
    (CHECK_BURST, "Will the closure burst?",
     "pressure hoop load exceeds the wall's ultimate strength - the closure ruptures"),
    (CHECK_BULGE, "Will the closure yield through its whole wall (pressure + rod clamp)?",
     "hoop stress plus the rods' axial squeeze exceeds yield; the closure shortens "
     "permanently, so the rods lose preload once it cools"),
    (CHECK_HOTFACE, "Will the hot inner face permanently deform?",
     "heat + pressure + clamp stress exceeds yield at the inner surface"),
    (CHECK_ROD, "Will the threaded rods yield?",
     "preload + thermal growth + pressure load exceeds rod yield"),
    (CHECK_SEP, "Will the flanges lift off the closure (joint separation)?",
     "pressure end load exceeds the clamp force - seals unload and leak"),
    (CHECK_SEAL, "Will the bore grow enough to unload the O-rings?",
     "radial growth of the bore exceeds the O-ring squeeze - seals leak"),
]


def _rows_to_print(res, max_rows=40):
    n = len(res["time_s"])
    if n <= max_rows * 1.5:
        return list(range(n))
    stride = math.ceil(n / max_rows)
    req = res["required_sf"]
    keep = set(range(0, n, stride)) | {n - 1}
    for i in range(1, n):
        if (res["failure"][i] != res["failure"][i - 1]
                or (res["min_sf"][i] < req) != (res["min_sf"][i - 1] < req)):
            keep.add(i)
    return sorted(keep)


def print_table(res, show_stresses=False):
    req = res["required_sf"]
    rows = _rows_to_print(res)
    if len(rows) < len(res["time_s"]):
        print(f" Showing {len(rows)} of {len(res['time_s'])} timesteps (evenly spaced, "
              "plus every step where the status changes). Use --out for all.\n")
    if show_stresses:
        print(" Stresses, ksi (negative = compression); rod force per rod, lb")
        print(f" {'t (s)':>7}{'hoop P':>9}{'hoop th':>9}{'hoop in':>9}{'hoop out':>9}"
              f"{'axial':>8}{'rod lb':>9}{'clamp lb':>10}{'bore mil':>10}")
        for i in rows:
            g = lambda k: res[k][i]
            print(f" {g('time_s'):7.2f}{g('hoop_pressure_inner_psi') / 1e3:9.2f}"
                  f"{g('hoop_thermal_inner_psi') / 1e3:9.1f}"
                  f"{g('hoop_combined_inner_psi') / 1e3:9.1f}"
                  f"{g('hoop_combined_outer_psi') / 1e3:9.1f}"
                  f"{g('closure_axial_psi') / 1e3:8.1f}{g('rod_force_max_lb'):9.0f}"
                  f"{g('joint_clamp_left_lb'):10.0f}{g('bore_growth_in') * 1e3:10.2f}")
        print()
    print(f" Safety factor (SF) = strength / load.  SF < 1: that failure happens.  "
          f"SF < {req:g}: below your requirement.\n")
    print(f" {'':25}{'-------------------- safety factor --------------------':^56}")
    print(f" {'t (s)':>7}{'T hot K':>9}{'T out K':>9}{'burst':>8}{'closure':>9}"
          f"{'hot face':>10}{'rods':>8}{'joint':>8}{'seal':>8}{'lowest':>8}"
          f"  {'SF<' + format(req, 'g') + '?':<6}  failure")
    for i in rows:
        g = lambda k: res[k][i]
        fails = ", ".join(SHORT.get(f, f) for f in g("failure").split("; "))
        print(f" {g('time_s'):7.2f}{g('T_hot_K'):9.1f}{g('T_outer_K'):9.1f}"
              f"{_sf_str(g('sf_ultimate')):>8}{_sf_str(g('sf_yield_pressure')):>9}"
              f"{_sf_str(g('sf_yield_combined')):>10}{_sf_str(g('sf_rod')):>8}"
              f"{_sf_str(g('sf_separation')):>8}{_sf_str(g('sf_seal')):>8}"
              f"{_sf_str(g('min_sf')):>8}  {'YES' if g('min_sf') < req else 'no':<6}  {fails}")
    print()


def print_summary(res, label=""):
    req = res["required_sf"]
    t, T = res["time_s"], res["T_hot_K"]
    n = len(t)

    def first(key, limit):
        return next((i for i in range(n) if res[key][i] < limit), None)

    bar = "=" * 82
    print(bar)
    print(" SUMMARY" + (f" - {label}" if label else ""))
    print(bar)
    print(f" Closure:  {CLOSURE_MATERIAL}, {ID:.2f}\" ID x {WALL:.2f}\" wall x "
          f"{CLOSURE_LENGTH:g}\" long; {N_RODS} x 7/16\"-20 B7 rods")
    if res["mode"] == "crack":
        print(f" Case:     ONE axial ablative crack ({res['crack_width']:g}\" wide, "
              f"{CRACK_LENGTH:g}\" long); rest of the ring cold")
    else:
        print(" Case:     temperatures applied all the way around the closure")
    P = res["P_test_psi"][0]
    print(f" Pressure: {P:.0f} psi ({res['pressure_factor']:g} x {P / res['pressure_factor']:.0f}"
          f" psi), t = {t[0]:g} to {t[-1]:g} s, hot wall {min(T):.0f}-{max(T):.0f} K")
    F_i = res["preload_fraction"] * ROD_YIELD * ROD_AREA
    print(f" Preload:  {res['preload_fraction'] * 100:.0f}% of rod yield = {F_i:,.0f} lb "
          f"per rod, {N_RODS * F_i:,.0f} lb total -> squeezes the closure at "
          f"{N_RODS * F_i / A_CLOSURE / 1e3:.1f} ksi")
    print(f" Required safety factor: {req:g}\n")

    any_fail = any_low = False
    for num, (name, question, meaning) in enumerate(CHECKS, 1):
        key = SF_KEYS[name]
        i_min = min(range(n), key=lambda j: res[key][j])
        i_fail, i_low = first(key, 1.0), first(key, req)
        any_fail |= i_fail is not None
        any_low |= i_low is not None
        print(f" {num}. {question}")
        if i_fail is None:
            print("      Failure:      NO")
        else:
            print(f"      Failure:      YES - starting at t = {t[i_fail]:g} s "
                  f"(hot wall {T[i_fail]:.0f} K)")
            print(f"                    ({meaning})")
        print(f"      Lowest SF:    {_sf_str(res[key][i_min])} at t = {t[i_min]:g} s")
        if i_low is None:
            print(f"      SF below {req:g}?  NO - meets the requirement for the whole run")
        elif i_low == 0:
            print(f"      SF below {req:g}?  YES - already below {req:g} at t = {t[0]:g} s "
                  "(before heating)")
        else:
            print(f"      SF below {req:g}?  YES - first dropped below {req:g} at "
                  f"t = {t[i_low]:g} s (hot wall {T[i_low]:.0f} K)")
        print()

    i_rod = max(range(n), key=lambda j: res["rod_force_max_lb"][j])
    i_bore = max(range(n), key=lambda j: res["bore_growth_in"][j])
    print(" Rods and joint:")
    print(f"      Highest rod force: {res['rod_force_max_lb'][i_rod]:,.0f} lb "
          f"({res['rod_stress_max_psi'][i_rod] / 1e3:.0f} ksi of {ROD_YIELD / 1e3:.0f} ksi"
          f" yield) at t = {t[i_rod]:g} s;")
    print(f"        {res['rod_thermal_add_lb'][i_rod]:,.0f} lb of that per rod comes "
          f"from thermal growth (closure grew {res['closure_growth_in'][i_rod] * 1e3:.2f} mil)")
    print(f"      Lowest clamp force left on the closure: "
          f"{min(res['joint_clamp_left_lb']):,.0f} lb")
    print(f"      Largest bore growth: {res['bore_growth_in'][i_bore] * 1e3:.2f} mil (radius) vs"
          f" {ORING_SQUEEZE * ORING_CS * 1e3:.1f} mil assumed O-ring squeeze\n")

    hot = res["wall_above_1089K_mm"]
    melt = res["wall_melted_mm"]
    if max(hot) > 0:
        i_hot = next(i for i in range(n) if hot[i] > 0)
        print(f" Wall: inner surface passes 1089 K at t = {t[i_hot]:g} s (that steel is "
              f"counted as carrying no load); max {max(hot):.2f} of {WALL * 25.4:.2f} mm.")
        if max(melt) > 0:
            i_m = next(i for i in range(n) if melt[i] > 0)
            print(f"       MELTING from t = {t[i_m]:g} s; {max(melt):.2f} mm molten by the end.")
        print()

    if any_fail:
        modes = [FAILURE_TEXT[name] for name, _, _ in CHECKS
                 if first(SF_KEYS[name], 1.0) is not None]
        verdict = "FAILS - " + "; ".join(modes)
    elif any_low:
        worst = min(CHECKS, key=lambda c: min(res[SF_KEYS[c[0]]]))[0]
        verdict = (f"NO FAILURE, but the safety factor drops below {req:g} "
                   f"(lowest: {worst}, SF {min(res[SF_KEYS[worst]]):.2f})")
    else:
        verdict = f"PASSES - no failure, and every safety factor stays at or above {req:g}"
    print(f" OVERALL: {verdict}")
    print(bar + "\n")


def print_report(res, show_stresses=False, label=""):
    print()
    print_table(res, show_stresses)
    print_summary(res, label)


def preload_sweep(run, fractions=(0.02, 0.05, 0.10, 0.20, 0.30, 0.50, 0.70)):
    """Re-run with several preloads and print the lowest SF of each check."""
    print(" Preload sweep - lowest safety factor over the whole run")
    print(f" {'preload':>9}{'lb/rod':>8}{'torque*':>9}{'burst':>8}{'closure':>9}"
          f"{'hot face':>10}{'rods':>8}{'joint':>8}{'seal':>8}")
    for fr in fractions:
        r = run(fr)
        F = fr * ROD_YIELD * ROD_AREA
        print(f" {fr * 100:8.0f}%{F:8.0f}{0.2 * F * 0.4375 / 12:8.1f} "
              + "".join(f"{_sf_str(min(r[SF_KEYS[c]])):>{w}}" for c, w in
                        ((CHECK_BURST, 8), (CHECK_BULGE, 9), (CHECK_HOTFACE, 10),
                         (CHECK_ROD, 8), (CHECK_SEP, 8), (CHECK_SEAL, 8))))
    print(" * torque in ft-lb, estimated as T = 0.2 x F x d (dry threads; nylon"
          " lock nuts add drag)\n")


def plot_results(res, path, label=""):
    """5 panels: temperatures, closure pressure check, hot face, rods/joint,
    all safety factors - failure points marked."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = {CHECK_BURST: "#1baf7a", CHECK_BULGE: "#6250d6", CHECK_HOTFACE: "#eb6834",
         CHECK_ROD: "#eda100", CHECK_SEP: "#e87ba4", CHECK_SEAL: "#008300"}
    C_PRESS = "#2a78d6"
    INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    t, n, req = res["time_s"], len(res["time_s"]), res["required_sf"]
    P = res["P_test_psi"][0]
    a = ID / 2

    def first_below(vals, limit):
        return next((i for i in range(n) if vals[i] < limit), None)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(5, 1, figsize=(11, 18.5), sharex=True,
                             gridspec_kw={"height_ratios": [1, 1.1, 1.1, 1.1, 1.3]})
    fig.patch.set_facecolor(SURF)
    for ax in axes:
        ax.set_facecolor(SURF)
        ax.grid(True, color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    def mark(ax, i, y, text, color, dy=12, dx=8):
        if i is None:
            return
        ax.plot(t[i], y, "o", ms=8, color=color, mec=SURF, mew=2, zorder=5)
        ax.annotate(f"{text}\nt = {t[i]:.2f} s", (t[i], y), xytext=(dx, dy),
                    textcoords="offset points", fontsize=9, color=INK,
                    bbox=dict(boxstyle="round,pad=0.3", fc=SURF, ec=GRID))

    # 1) Temperatures
    ax = axes[0]
    ax.plot(t, res["T_hot_K"], color=INK, lw=2, label="Inner (hot) surface")
    ax.plot(t, res["T_outer_K"], color=INK2, lw=2, ls="--", label="Outer surface")
    top = max(res["T_hot_K"])
    for y, txt in ((T_MAX_K, "1089 K - end of strength data"),
                   (T_SOLIDUS_K, "1673 K - 304 starts to melt")):
        if y < top * 1.1:
            ax.axhline(y, color=INK2, lw=1, ls=":")
            ax.text(t[0], y, " " + txt, va="bottom", fontsize=8.5, color=INK2)
    ax.set_ylabel("Temperature (K)")
    ax.set_title("1. Closure wall temperature" + (" under the crack"
                 if res["mode"] == "crack" else ""), loc="left", fontweight="bold")
    ax.legend(loc="lower right", frameon=False)

    # 2) Closure: applied stress vs. through-wall strength
    ax = axes[1]
    hoop = P * a / WALL
    yld = [s * v / 1e3 for s, v in zip(res["sf_yield_pressure"], res["vm_membrane_psi"])]
    ult = [s * hoop / 1e3 for s in res["sf_ultimate"]]
    ax.plot(t, [v / 1e3 for v in res["vm_membrane_psi"]], color=C[CHECK_BULGE], lw=2,
            ls="--", label="Applied: hoop + rod clamp (von Mises)")
    ax.plot(t, yld, color=C[CHECK_BULGE], lw=2, label="Wall yield strength")
    ax.plot(t, [hoop / 1e3] * n, color=C[CHECK_BURST], lw=2, ls="--",
            label=f"Applied: hoop stress from {P:.0f} psi")
    ax.plot(t, ult, color=C[CHECK_BURST], lw=2, label="Wall ultimate strength")
    mark(ax, first_below(res["sf_ultimate"], 1), hoop / 1e3, "BURST", C[CHECK_BURST], 40, 12)
    i = first_below(res["sf_yield_pressure"], 1)
    if i is not None:
        mark(ax, i, res["vm_membrane_psi"][i] / 1e3, "CLOSURE YIELDS", C[CHECK_BULGE], 40, 12)
    ax.set_ylim(0, max(max(ult), max(yld)) * 1.15)
    ax.set_ylabel("Stress (ksi)")
    ax.set_title("2. Closure - fails where a solid strength line drops below its dashed "
                 "applied line", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=9, ncol=2)

    # 3) Hot face
    ax = axes[2]
    floor = 0.1
    sy_in = [mech(k_to_f(T))[1] / 1e3 if T <= T_MAX_K else 0.0 for T in res["T_hot_K"]]
    ax.plot(t, [max(v / 1e3, floor) for v in res["vm_combined_max_psi"]],
            color=C[CHECK_HOTFACE], lw=2, label="Heat + pressure + clamp (von Mises, worst point)")
    ax.plot(t, [res["hoop_pressure_inner_psi"][0] / 1e3] * n, color=C_PRESS, lw=2,
            label="Pressure hoop stress alone")
    ax.plot(t, [max(v, floor) for v in sy_in], color=INK, lw=2,
            label="Yield strength at inner surface")
    i = first_below(res["sf_yield_combined"], 1)
    if i is not None:
        mark(ax, i, max(res["vm_combined_max_psi"][i] / 1e3, floor), "HOT FACE YIELDS",
             C[CHECK_HOTFACE], -38)
    ax.set_yscale("log")
    ax.set_ylim(floor, max(res["vm_combined_max_psi"]) / 1e3 * 20)
    ax.set_ylabel("Stress (ksi, log scale)")
    ax.set_title("3. Hot face - heat + pressure + clamp stress vs. yield strength",
                 loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=9)

    # 4) Rods and joint
    ax = axes[3]
    F_i = res["preload_fraction"] * ROD_YIELD * ROD_AREA
    F_y = ROD_YIELD * ROD_AREA
    clamp_per_rod = [c / N_RODS for c in res["joint_clamp_left_lb"]]
    ax.plot(t, res["rod_force_max_lb"], color=C[CHECK_ROD], lw=2, label="Rod force (worst rod)")
    ax.plot(t, clamp_per_rod, color=C[CHECK_SEP], lw=2,
            label="Clamp left on closure (per rod)")
    ax.axhline(F_y, color=INK, lw=1.5)
    ax.text(t[-1], F_y, "rod yield ", ha="right", va="bottom", fontsize=9)
    ax.axhline(F_i, color=INK2, lw=1, ls="--")
    ax.text(t[-1], F_i, "preload ", ha="right", va="bottom", fontsize=9, color=INK2)
    ax.axhline(0, color=INK2, lw=1)
    mark(ax, first_below(res["sf_rod"], 1), F_y, "RODS YIELD", C[CHECK_ROD], -40)
    i = first_below(res["sf_separation"], 1)
    if i is not None:
        mark(ax, i, 0, "FLANGES SEPARATE", C[CHECK_SEP], 30)
    ax.set_ylim(min(0, min(clamp_per_rod)) * 1.1 - 200, F_y * 1.2)
    ax.set_ylabel("Force per rod (lb)")
    ax.set_title("4. Threaded rods and joint - rod force vs. yield; clamp force must "
                 "stay above 0", loc="left", fontweight="bold")
    ax.legend(loc="center right", frameon=False, fontsize=9)

    # 5) Safety factors
    ax = axes[4]
    sf_floor, sf_top = 0.01, 200
    labels = {CHECK_BURST: "Burst", CHECK_BULGE: "Closure yield", CHECK_HOTFACE: "Hot face",
              CHECK_ROD: "Rods", CHECK_SEP: "Joint", CHECK_SEAL: "Seal"}
    for name in labels:
        vals = [min(max(v, sf_floor), sf_top) for v in res[SF_KEYS[name]]]
        ax.plot(t, vals, color=C[name], lw=2, label=labels[name])
    ax.axhline(req, color=INK, lw=1.5, ls="--")
    ax.text(t[-1], req, f"required SF = {req:g} ", ha="right", va="bottom", fontsize=9)
    ax.axhline(1, color=INK, lw=1.5)
    ax.text(t[-1], 1, "SF = 1: failure ", ha="right", va="top", fontsize=9)
    dys = iter((14, -40, 30, -60, 50, -80))
    for name in labels:
        i = first_below(res[SF_KEYS[name]], req)
        if i is not None and i > 0:
            mark(ax, i, req, f"{labels[name]} SF < {req:g}", C[name], next(dys))
    ax.set_yscale("log")
    ax.set_ylim(sf_floor, sf_top)
    ax.set_ylabel("Safety factor (log scale)")
    ax.set_xlabel("Time (s)")
    ax.set_title(f"5. All safety factors - below the dashed line misses SF {req:g}, "
                 "below the solid line it fails", loc="left", fontweight="bold")
    ax.legend(loc="upper right", frameon=False, ncol=3)

    case = label or ("one axial ablative crack" if res["mode"] == "crack"
                     else "heated all the way around")
    fig.suptitle(f"Overture Mk1 closure ({CLOSURE_MATERIAL}, {ID:.2f}\" ID x {WALL:.2f}\" wall), "
                 f"{P:.0f} psi, {res['preload_fraction'] * 100:.0f}% rod preload\n{case}",
                 x=0.04, ha="left", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    fig.savefig(path, dpi=150, facecolor=SURF)
    plt.close(fig)
    print(f" Saved plot to {path}")


def write_csv(res, path):
    keys = [k for k in res if isinstance(res[k], list)]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(keys)
        for row in zip(*(res[k] for k in keys)):
            w.writerow([f"{v:.6g}" if isinstance(v, float) else v for v in row])
    print(f" Saved {len(res['time_s'])} timesteps to {path}")


def read_profile_csv(path):
    times, temps = [], []
    with open(path, newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2:
                continue
            try:
                t, T = float(row[0]), float(row[1])
            except ValueError:
                continue
            times.append(t)
            temps.append(T)
    return times, temps


def _floats(s):
    return [float(x) for x in s.replace(" ", "").strip("[]").split(",") if x]


def main():
    ap = argparse.ArgumentParser(description="Overture Mk1 closure failure check vs. time")
    ap.add_argument("csv", nargs="?", help="CSV: time_s, inner-wall temp K (conduction model)")
    ap.add_argument("--wall", metavar="CSV", help="through-wall temps, heated all around")
    ap.add_argument("--crack", metavar="CSV", help="through-wall temps under ONE axial crack")
    ap.add_argument("--temps", help="comma list of inner-wall temperatures, K")
    ap.add_argument("--times", help="comma list of times, s")
    ap.add_argument("--dt", type=float, help="time step, s (instead of --times)")
    ap.add_argument("--p-chamber", type=float, default=P_CHAMBER)
    ap.add_argument("--pressure-factor", type=float, default=STARTUP_PRESSURE_FACTOR)
    ap.add_argument("--sf", type=float, default=REQUIRED_SF, help="required safety factor")
    ap.add_argument("--preload", type=float, default=PRELOAD_FRACTION,
                    help="rod preload as a fraction of rod yield (default 0.70)")
    ap.add_argument("--crack-width", type=float, default=CRACK_WIDTH, help="in")
    ap.add_argument("--ambient", type=float, default=T_AMBIENT_K, help="ambient, K")
    ap.add_argument("--out", help="save every timestep to this CSV")
    ap.add_argument("--plot", metavar="PNG", help="save a graph of stresses vs. time")
    ap.add_argument("--stresses", action="store_true", help="also print a stress table")
    ap.add_argument("--preload-sweep", action="store_true",
                    help="also show the lowest SFs for a range of rod preloads")
    args = ap.parse_args()

    try:
        if args.wall or args.crack:
            path = args.wall or args.crack
            mode = "ring" if args.wall else "crack"
            times, depths, profiles = read_wall_profiles(path)

            def run(fr):
                return run_profiles(times, depths, profiles, mode, args.p_chamber,
                                    args.pressure_factor, args.sf, fr, args.crack_width)
            label = f"{path} ({'all around' if mode == 'ring' else 'one crack'})"
        else:
            if args.csv:
                times, temps = read_profile_csv(args.csv)
            elif args.temps:
                temps = _floats(args.temps)
                if args.times:
                    times = _floats(args.times)
                elif args.dt:
                    times = [i * args.dt for i in range(len(temps))]
                else:
                    ap.error("give --times or --dt along with --temps")
            else:
                ap.print_help()
                return 1

            def run(fr):
                return run_history(times, temps, args.p_chamber, args.pressure_factor,
                                   args.sf, args.ambient, H_OUTER, fr)
            label = f"{args.csv or 'typed temperatures'} (inner temp + conduction)"
        res = run(args.preload)
    except (ValueError, OSError) as e:
        print(f" Error: {e}")
        return 1

    print_report(res, args.stresses, label)
    if args.preload_sweep:
        preload_sweep(run)
    if args.out:
        write_csv(res, args.out)
    if args.plot:
        plot_results(res, args.plot, label)
    return 0


if __name__ == "__main__":
    sys.exit(main())
