import numpy as np
import math as m

def RthFin(h,kf,L,finw,dx):

    #Assuming fin with insulated tip

    #h = heat transfer coeff from DB
    #kf = thermal conductivity of fluid
    #L = height of fin
    #finw = width of fin
    #dx = depth of channel into page
    #P = perimeter of fin

    #NOTE: P used to be 2*(finw+dx). However, in the actual derivation for the thermal resistance of a fin, P originates in the convection term to split up the surface area exposed to convection into P along the length of the fin L. Since our fin is only exposed to the fluid on the dx side, this is a more correct definition of "perimeter"

    A = finw*dx
    P = 2*(dx)
    m = np.sqrt((h*P/(kf * A)))

    return( 1/(np.tanh(m*L) * (h*P*kf*A)**0.5) )

def RthBW(kc, r_hot, tBW, dx, n_channels):
    # Exact cylindrical-wall conduction resistance for one channel's share of the circumference
    #   kc = wall conductivity, r_hot = hot-gas radius, tBW = wall thickness,
    #   dx = axial station length, n_channels = number of channels
    r1 = r_hot
    r2 = r_hot + tBW

    return np.log(r2/r1) * n_channels / (2*np.pi*kc*dx)

def RthConv(h,wc,dx):

    #h = heat transfer coeff
    #wc = width of channel
    #dx = depth of channel into page

    A = wc*dx
    return(1/(h*A))

def calculate_kc(T_ref1, T_ref2, mat="Inco"):
    #write a function to calculate thermal conductivity of inconel 718 at avg of T2, T3
    # https://iopscience.iop.org/article/10.1088/1742-6596/1382/1/012175/pdf

    T = (T_ref1+T_ref2)/2

    if mat == "Inco":

        Tlis = [298, 400, 500, 600, 700, 800, 1100, 1200, 1300, 1400]
        klis = [9.94, 11.59, 13.24, 14.91, 16.61, 18.34, 22.72, 23.61, 24.47, 25.32]

        TK_table = [[Tlis[i], klis[i]] for i in range(len(klis))]

        # Below range
        if T <= Tlis[0]:
            #print("Temp below k val range!")
            return klis[0]

        # Above range
        if T >= Tlis[-1]:
            #print("Temp above k val range!")
            return klis[-1]

        # Linear interpolation
        for i in range(len(TK_table) - 1):
            T1, k1 = TK_table[i]
            T2, k2 = TK_table[i + 1]

            if T1 <= T <= T2:
                return k1 + (k2 - k1) * (T - T1) / (T2 - T1)

    if mat == "Al":
        return 300 # w / mk of AL alloy



def pran(cp, mu, k):
    """
    cp = specific heat
    mu = dynamic viscosity
    k = thermal conductivity

    returns Prandtl Num
    """

    Pr = (cp * mu) / k

    return Pr


def Re(rho, v, L, mu):
    """
    rho = denisty
    v = velocity
    L = characterisitc length
    mu = dynamic viscosity

    returns Re
    """

    Re = (rho * v * L) / mu

    return Re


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

    recovery = Pr**(1/3)

    return T_static * (1 + recovery * (gamma - 1)/2 * Mach**2)


def h_bartz(T_hw, T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A):
    """
    T_hw, temp of hot wall
    T_s, stag temp
    gamma, ratio of sh
    M, Mach num
    D_star, diameter at throat
    mu, viscosity of gas
    cp, specific heat of gas
    Pr, prandtl num of gas
    P_c, chamber pressure
    c_star, characterisitc vel
    rad, radius of curv at throat
    A_star, throat area
    A, current areaa
    """

    sigma = 1 / ((0.5 * (T_hw/T_s) *(1 + ((gamma-1)/2)*M**2) + 0.5)**0.68 * (1+((gamma-1)/2)*M**2)**0.12)
    h_bartz = ((0.026 / D_star**0.2) * ((mu**0.2 * cp)/ Pr**0.6) * (P_c / c_star)**0.8 * (D_star / rad)**0.1) * (A_star / A)**0.9 * sigma

    return h_bartz

def calc_velocity(mdot, rho, a, b):
    """
    mdot = mass flow rate
    a = width of channel
    b = height of channel

    returns velocity of fluid in channel
    """

    #print(f"mdot: {mdot}")

    A = a*b

    v = mdot/(rho*A)

    return v

def update_temp(T_i, q, mdot, cp):
    """
    Uses q = mcdT to get the next fluid temp T_inf(i+1)

    P_i = temp of current cell
    q = heat transfer rate
    mdot = mass flow rate in chan
    cp = specific heat (isobaric)

    returns T_o -> outlet temp that sets the fluid temp of the next cell
    """

    T_o = T_i + (q / (mdot * cp))

    return T_o

def update_press(P_i, f, rho, v, L, Dh):
    """
    NOTE: Only calcs major losses from Darcy - Wbach

    P_i = pressure in curr cell
    f  = friction factor
    rho = density
    v = velocity
    L = lenght of cell in axial dir
    Dh = hydraulic diameter

    returns P_0 Pressure out and into next cell
    """

    dp1 = (f * rho * v**2 * L)/(2*Dh)

    P_o = P_i - dp1

    return P_o

def hCoolant(mu, kf, cp, rho, v, a, b, L):
    # Re < 2300: Hausen laminar | Re > 4000: Gnielinski | 2300-4000: linear blend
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

# NO LONGER USED !!!!!!!!
def get_fluid_props(fluid):
    """
    Populates constant fluid properties.

    FLuids Availble:

    Name: "IPA"
    Des: 100% IPA

    Name: "IPA70"
    Des: IPA Water mixure, 70% IPA by volume

    Name: "Water"
    Des: regular degular water

    """

    if fluid == "IPA":
        cp_fluid = 2.68e3 # J / kg-K
        k_f = 0.13 # W / m K
        viscosity_fluid = 2.4e-3 # Pa s
        rho_fluid = 785 # kg / m3 (const.)
        return cp_fluid, k_f, viscosity_fluid, rho_fluid

    if fluid == "Water":
        cp_fluid = 4.18e3 # J / kg-K
        k_f = 0.6 # W / m K
        viscosity_fluid = 1e-3 # Pa s
        rho_fluid = 1000 # kg / m3 (const.)

        return cp_fluid, k_f, viscosity_fluid, rho_fluid
    if fluid == "IPA70":
        cp_fluid = 3.2e3 # J/kg-K
        k_f = 0.2 # W/mK
        viscosity_fluid = 3.0e-3 # Pa s
        rho_fluid = 858 # kg/m3

        return cp_fluid, k_f, viscosity_fluid, rho_fluid

    raise ValueError(f"Fluid: {fluid} is NOT suported by this program!")


def f_chruch(Re, Dh, E):
    """
    Re = Reynold number
    Dh = hydraluic diameter (m)
    E = pipe roughness (m)

    returns f (friction factor) using Churchill Equation
    """

    A = (2.457 * m.log(1/((7/Re)**0.9+(0.27*E/Dh))))**16
    B = (37530/ Re)**16
    f = 8 * (((8/Re)**12 + (1/(A+B)**(3/2)))**(1/12))

    return f


E_FRIC = 15e-6  # channel wall roughness [m] - hard coded for now

def channel_pressure_drop(rho, v, mu, a, b, L, E=E_FRIC):
    """
    Darcy-Weisbach (major losses only) frictional pressure drop [Pa] over an axial length L of a
    rectangular channel. Same math update_press has always done, with the hydraulic diameter,
    Reynolds number and Churchill friction factor wrapped in so every solver gets them the same way.

    rho = coolant density, v = velocity, mu = viscosity
    a = channel width, b = channel height
    L = axial length of the cell
    E = wall roughness
    """

    Dh = 4 * (a*b) / (2*(a+b))  # hydraulic diameter
    fric = f_chruch(Re(rho, v, Dh, mu), Dh, E)

    return (fric * rho * v**2 * L)/(2*Dh)


#func to vary viscosity of coolant - NO LONGER USED !!!!!!!
def viscosity_wt_temp(fluid, T):
    #Coolant dynamic viscosity as func of temp

    if fluid == "Water":
        mu = 2.414e-5 * 10**(247.8/(T - 140))

    else:
        mu_ref, B = {"IPA": (2.4e-3, 2770.0), "IPA70": (3.0e-3, 2800.0)}[fluid]
        mu = mu_ref * np.exp(B*(1/T - 1/293.15))

    return max(mu,2e-4)

#Sat temps
def T_sat_coolant(P, Tc=508.3, Pc=4.764e6, omega=0.665):
    """
    Saturation (boiling) temperature [K] of the coolant at pressure P [Pa].

    Lee-Kesler vapor-pressure correlation with isopropanol's critical constants
    (Tc = 508.3 K, Pc = 4.764 MPa, acentric factor 0.665). For IPA/water mixtures this is
    the conservative choice: IPA is the lower-boiling component, and the 70/30 mixture's
    bubble point sits close to pure IPA's (the IPA-water azeotrope is at 87 wt% IPA).
    Above the critical pressure there's no boiling in the usual sense; Tc is returned.
    Check: 1 atm -> ~355 K (IPA boils at 355.4 K).
    """
    if P >= Pc:
        return Tc

    def ln_pr(T):
        Tr = T / Tc
        f0 = 5.92714 - 6.09648/Tr - 1.28862*np.log(Tr) + 0.169347*Tr**6
        f1 = 15.2518 - 15.6875/Tr - 13.4721*np.log(Tr) + 0.43577*Tr**6
        return f0 + omega*f1

    lo, hi = 200.0, Tc
    target = np.log(P / Pc)
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if ln_pr(mid) < target:
            lo = mid
        else:
            hi = mid
    return 0.5*(lo + hi)


# ---- 70% IPA / 30% water coolant: temperature-dependent properties (T in K) ----
K_COOLANT = 0.14  # W/m-K, held constant # Make 


def k_ipa(T):
    temps = [291.5, 294.3, 297.0, 299.8, 302.6, 305.4, 308.1, 310.9, 313.7, 316.5, 319.3]
    ks = [0.1357, 0.1351, 0.1346, 0.1340, 0.1334, 0.1328, 0.1323, 0.1318, 0.1312, 0.1307, 0.1301]
    if(T>=291.5 and T<=319.3):
        k = np.interp(T, temps, ks)
    elif (T<291.5):
        k = 0.1357 + (291.5 - T) * (0.1357 - 0.1351) / (294.3 - 291.5)
    else:
        k = 0.1301 - (T - 319.3) * (0.1307 - 0.1301) / (319.3 - 316.5)
    return k

def k_water(T):
    if T < 383.15:
        T_star = T/300
        ci = [1.663, -1.7781, 1.1567, -0.432115]
        di = [-1.15, -3.4, -6.0, -7.6]
        k = 0
        for i in range(4):
            k += ci[i] * T_star**di[i]
        return k
    else:
        return 0.68  # W/m-K, held constant for T >= 383.15 K

def k_ipa70(T):
    #implementing the Li mixing rule. phi is volume frac and k is thermal conductivity
    phi_w = 0.3
    phi_IPA = 0.7
    k_w = k_water(T)
    k_IPA = k_ipa(T)
    k_w_IPA = (2*k_w*k_IPA)/(k_w + k_IPA)

    k = (phi_w**2)*k_w + 2*phi_w*phi_IPA*k_w_IPA + (phi_IPA**2)*k_IPA

    return k

def rho_ipa70(T):
    return -0.853*T + 1122                                   # kg/m^3

def cp_ipa70(T):
    return 5639 - 19.4*T + 0.0421*T**2                       # J/kg-K

# ---- 70% IPA viscosity: Andrade fit  mu = A*exp(B/T)  to measured data ----
_MU_DATA = np.array([3.59e-3, 2.97e-3, 2.48e-3, 2.10e-3, 1.80e-3,
                     1.55e-3, 1.35e-3, 1.19e-3, 1.05e-3])            # Pa-s
_T_DATA  = np.array([293.15, 298.15, 303.15, 308.15, 313.15,
                     318.15, 323.15, 328.15, 333.15])                # K
_B, _lnA = np.polyfit(1.0/_T_DATA, np.log(_MU_DATA), 1)              # ln(mu) = ln(A) + B/T
_A = np.exp(_lnA)

def mu_ipa70(T):
    mu = _A*np.exp(_B/T)
    return max(mu, 2e-4)   # same floor as before