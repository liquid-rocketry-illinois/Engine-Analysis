"""
Isentropic hot-gas flow along the contour.

INPUTS
------
A, x   : equal-length sequences - area [m^2] at each axial station [m] (from contour_parser)
p0, T0 : stagnation pressure [Pa] and temperature [K]
gamma  : ratio of specific heats
R      : specific gas constant [J/kg-K]

OUTPUTS
-------
Mach, static p and T at every station, the choked mass flow, and a rough total power.

ASSUMPTIONS
-----------
Isentropic, constant gamma, axisymmetric, steady. Choked at the minimum-area station.
"""

import numpy as np


def area_ratio(M, g):
    """A/A* for isentropic flow."""
    return (1 / M) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * (M**2))) ** (
        (g + 1) / (2 * (g - 1))
    )


def mach_solver(ar, g, branch, tol=1e-12, itmax=200):
    """Solve area_ratio(M) = ar on the 'sub' or 'sup' branch by bisection."""
    if ar <= 1:
        return 1
    lo, hi = (1e-9, 1) if branch == "sub" else (1, 1e3)
    for _ in range(itmax):
        mid = 0.5 * (lo + hi)
        f = area_ratio(mid, g) - ar
        # A/A* decreases with M on the subsonic branch, increases on supersonic
        if (f > 0) == (branch == "sub"):
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi)


def calculate_parameters(A, x, p0, T0, gamma, R):
    """
    Returns (M_list, A_star, mdot, results) where results is a list of (x, A, A/A*, M, p, T)
    tuples. A* is the minimum area in A and mdot is the choked mass flow it passes.
    """
    if len(A) != len(x):
        raise ValueError("A and x must be the same length.")
    g = gamma

    # 1. throat = minimum geometric area; assume choked, so A* = A_throat
    i_th = min(range(len(A)), key=lambda i: A[i])
    A_star = A[i_th]

    # 2. choked mass flow through that throat
    mdot = (
        p0 * A_star / np.sqrt(T0) * np.sqrt(g / R)
        * (2 / (g + 1)) ** ((g + 1) / (2 * (g - 1)))
    )

    M, results = [], []
    for i, (xi, Ai) in enumerate(zip(x, A)):
        ar = Ai / A_star
        branch = "sub" if i <= i_th else "sup"
        Mi = mach_solver(ar, g, branch)
        Ti = T0 / (1 + 0.5 * (g - 1) * (Mi**2))
        pi = p0 * (1 + 0.5 * (g - 1) * (Mi**2)) ** (-g / (g - 1))
        M.append(Mi)
        results.append((xi, Ai, ar, Mi, pi, Ti))

    return M, A_star, mdot, results


def calculate_power(m_dot, cp, Te, M, gamma, R):
    """Rough total flow power [W] at the exit: thermal (above 295 K) plus kinetic energy."""
    dT = Te - 295
    P = m_dot*(cp*(dT) + (M**2)*gamma*R*Te/2)
    return P
