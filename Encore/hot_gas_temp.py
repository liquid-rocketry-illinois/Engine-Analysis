import os
import sys

import numpy as np

from contour_parser import parse_contour

"""
INPUTS
----------
A, x   : equal-length sequences - area [m^2] at each axial station [m], taken from
         contour_parser.parse_contour() so the stations are the drawn contour's own
p0, T0 : stagnation pressure [Pa] and temperature [K]
gamma  : ratio of specific heats
R      : specific gas constant [J/kg-K]

OUTPUTS
-------
All flow properties along the length of the contour.
M, T, p, mdot

ASSUMPTIONS
-----------
Isentropic flow
Constant gamma
Axisymmetric flow & heat transfer
Steady state
"""

def area_ratio(M, g):
    """A/A* for isentropic flow."""
    return (1 / M) * ((2 / (g + 1)) * (1 + 0.5 * (g - 1) * (M**2))) ** (
        (g + 1) / (2 * (g - 1))
    )

def mach_solver(ar, g, branch, tol=1e-12, itmax=200):
    """Solve area_ratio(M) = ar on 'sub' or 'sup' branch by bisection. Could switch to Brent of Newton-Raphson if you really care."""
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
    Parameters
    ----------
    A, x   : equal-length sequences - area [m^2] at each axial station [m]
    p0, T0 : stagnation pressure [Pa] and temperature [K]
    gamma  : ratio of specific heats
    R      : specific gas constant [J/kg-K]
 
    Returns
    -------
    (M_list, A_star, mdot, results) where results is a list of
    (x, A, A/A*, M, p, T) tuples.  A* is the minimum area in A and mdot is the
    choked mass flow it passes.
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
    dT = Te - 295
    P = m_dot*(cp*(dT) + (M**2)*gamma*R*Te/2) # thermal energy + kinetric energy ??
    return P

if __name__ == "__main__":
    # geometry comes from the drawn contour, not a hand-typed table
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "engine_contour.csv")
    geo = parse_contour(path)
    x, A = geo["x"], geo["A"]

    p0, T0 = 3.0e6, 3200      # Pa, K
    gamma, R = 1.22, 320      # -, J/kg-K
    cp = 8370

    Mach, A_star, mdot, res = calculate_parameters(A, x, p0, T0, gamma, R)

    P = calculate_power(mdot, cp, res[-1][5], Mach[-1], gamma, R)

    print(f"{'x [m]':>8}{'A [cm^2]':>11}{'A/A*':>9}{'M':>9}{'p [kPa]':>11}{'T [K]':>9}")
    for xi, Ai, ar, Mi, pi, Ti in res:
        print(f"{xi:8.3f}{Ai*1e4:11.3f}{ar:9.4f}{Mi:9.4f}{pi/1e3:11.1f}{Ti:9.1f}")
    print(f"Total Power = {P/1000000:.4f} MW")
    print(f"mdot = {mdot:.4f} kg/s     A* = {A_star*1e4:.4f} cm^2\n")