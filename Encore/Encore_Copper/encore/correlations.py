"""
Heat transfer and flow correlations. Pure functions of their arguments, all SI.

HOT GAS SIDE      h_bartz, T_adiabatic_wall, pran, Re
COOLANT SIDE      hCoolant (Hausen laminar / Petukhov-Gnielinski turbulent), calc_velocity, update_temp
CHANNEL FRICTION  f_chruch (Churchill), channel_pressure_drop, update_press, E_FRIC
RESISTANCES       RthConv, RthBW (cylindrical wall), RthFin (insulated-tip fin)   [K/W]
"""

import math as m

import numpy as np

E_FRIC = 15e-6  # channel wall roughness [m] - hard coded for now


# =====================================================================================================
# Dimensionless groups
# =====================================================================================================
def pran(cp, mu, k):
    """Prandtl number from specific heat, dynamic viscosity and thermal conductivity."""
    return (cp * mu) / k


def Re(rho, v, L, mu):
    """Reynolds number from density, velocity, characteristic length and dynamic viscosity."""
    return (rho * v * L) / mu


# =====================================================================================================
# Hot gas side
# =====================================================================================================
def T_adiabatic_wall(T_static, Mach, gamma, Pr):
    """
    Adiabatic wall temperature of the hot gas [K] - the wall temperature you would get with zero
    heat flux. This IS the recovery temperature: the recovery factor r = Pr^(1/3) (turbulent
    boundary layer) says how much of the gas' kinetic energy is recovered as heat at the wall.

    T_static = local static gas temperature [K] (scalar or array)
    Mach     = local Mach number (scalar or array)
    gamma    = ratio of specific heats
    Pr       = gas Prandtl number

    returns T_aw = T_static * (1 + r*(gamma-1)/2*M^2). At M = 0 it is the static temperature and
    for r = 1 it would be the full stagnation temperature.
    """
    recovery = Pr**(1 / 3)
    return T_static * (1 + recovery * (gamma - 1) / 2 * Mach**2)


def h_bartz(T_hw, T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A):
    """
    Bartz hot-gas heat transfer coefficient [W/m^2-K].

    T_hw    hot wall temperature [K]          T_s     stagnation temperature [K]
    gamma   ratio of specific heats           M       local Mach number
    D_star  throat diameter [m]               rad     throat radius of curvature [m]
    mu, cp, Pr  gas viscosity, specific heat, Prandtl number
    P_c     chamber pressure [Pa]             c_star  characteristic velocity [m/s]
    A_star  throat area [m^2]                 A       local area [m^2]
    """
    sigma = 1 / ((0.5 * (T_hw/T_s) *(1 + ((gamma-1)/2)*M**2) + 0.5)**0.68 * (1+((gamma-1)/2)*M**2)**0.12)
    h_bartz = ((0.026 / D_star**0.2) * ((mu**0.2 * cp)/ Pr**0.6) * (P_c / c_star)**0.8 * (D_star / rad)**0.1) * (A_star / A)**0.9 * sigma
    return h_bartz


# =====================================================================================================
# Coolant side
# =====================================================================================================
def calc_velocity(mdot, rho, a, b):
    """Coolant velocity [m/s] in a rectangular channel of width a and height b."""
    A = a*b
    v = mdot/(rho*A)
    return v


def update_temp(T_i, q, mdot, cp):
    """Coolant temperature after picking up heat q [W]: T_o = T_i + q / (mdot cp)."""
    T_o = T_i + (q / (mdot * cp))
    return T_o


def hCoolant(mu, kf, cp, rho, v, a, b, L):
    """
    Coolant side heat transfer coefficient [W/m^2-K] in a rectangular channel (a x b), a distance L
    along the coolant path from the inlet.
    Re < 2300: Hausen laminar (local value, from the derivative of the mean)
    Re > 2300: Petukhov friction factor in the Gnielinski correlation
    """
    Pr = cp * mu/kf
    Dh = 4 * (a*b) / (2*(a+b))
    Re = rho * v * Dh / mu
    dx = 0.000001
    if not 0.5 <= Pr <= 2000:
        raise ValueError(f"Pr number of {Pr} is out of range for Gnielinski, use different correlation")

    def nu_Hausen(Re_):

        def _F(x, Re, Pr, Dh):
            """x * mean Hausen Nu over length x (= integral of local Nu); F(0) = 0."""
            if x <= 0:
                return 0.0
            Gz = Re * Pr * Dh / x
            return x * (3.66 + 0.0668*Gz/(1 + 0.04*Gz**(2/3)))

        return (_F(L + dx, Re_, Pr, Dh) - _F(L , Re_, Pr, Dh)) / dx

    def nu_turbulent(Re_):
        f = (0.790*np.log(Re_) - 1.64)**-2          # Petukhov, smooth tube
        return (f/8)*(Re_ - 1000)*Pr / (1 + 12.7*np.sqrt(f/8)*(Pr**(2/3) - 1))

    Re_lam = 2300.0
    if Re < Re_lam:
        Nu = nu_Hausen(Re)
    elif Re > Re_lam:
        Nu = nu_turbulent(Re)

    return Nu * kf/Dh


# =====================================================================================================
# Channel friction
# =====================================================================================================
def f_chruch(Re, Dh, E):
    """Darcy friction factor from the Churchill equation (Re, hydraulic diameter Dh [m], roughness E [m])."""
    A = (2.457 * m.log(1/((7/Re)**0.9+(0.27*E/Dh))))**16
    B = (37530/ Re)**16
    f = 8 * (((8/Re)**12 + (1/(A+B)**(3/2)))**(1/12))
    return f


def channel_pressure_drop(rho, v, mu, a, b, L, E=E_FRIC):
    """
    Darcy-Weisbach (major losses only) frictional pressure drop [Pa] over an axial length L of a
    rectangular channel (width a, height b), with the Churchill friction factor.
    """
    Dh = 4 * (a*b) / (2*(a+b))  # hydraulic diameter
    fric = f_chruch(Re(rho, v, Dh, mu), Dh, E)
    return (fric * rho * v**2 * L)/(2*Dh)


def update_press(P_i, f, rho, v, L, Dh):
    """Pressure after one cell of Darcy-Weisbach loss (major losses only), friction factor f given."""
    dp1 = (f * rho * v**2 * L)/(2*Dh)
    P_o = P_i - dp1
    return P_o


# =====================================================================================================
# Thermal resistances [K/W], per channel, per axial cell of length dx
# =====================================================================================================
def RthConv(h, wc, dx):
    """Convection over an area wc x dx."""
    A = wc*dx
    return(1/(h*A))


def RthBW(kc, r_hot, tBW, dx, n_channels):
    """Exact cylindrical-wall conduction resistance for one channel's share of the circumference
    (wall conductivity kc, hot-gas radius r_hot, wall thickness tBW)."""
    r1 = r_hot
    r2 = r_hot + tBW
    return np.log(r2/r1) * n_channels / (2*np.pi*kc*dx)


def RthFin(h, kf, L, finw, dx):
    """
    Fin with an insulated tip: h = coolant heat transfer coefficient, kf = fin (wall) conductivity,
    L = fin height, finw = fin width, dx = depth into the page.

    P = 2*dx, not 2*(finw + dx): in the fin derivation P splits the area exposed to convection
    along the fin length, and our fin only sees coolant on its two dx faces.
    """
    A = finw*dx
    P = 2*(dx)
    m = np.sqrt((h*P/(kf * A)))
    return( 1/(np.tanh(m*L) * (h*P*kf*A)**0.5) )
