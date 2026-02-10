import numpy as np
from scipy.optimize import newton
from Geometry import n_channels

# Hydraulic Diameter Equation
# in: width, height of regen channel
# out: hydraulic diameter
def hydraulic_d(x,y):
    return 4*x*y/(2*(x+y))

# Reynolds Number Equation
# in: flow velocity, width and height of regen channel, and kinematic viscosity of flow
# out: reynolds number
def reynolds(u,D_h,V):
    return u*D_h/V

# Prandtl Number Equation
# in: fluid viscosity mu, specific heat constant pressure C_p, thermal conductivity k
# out: Pr
def prandtl(mu,C_p,k):
    return mu*C_p/k

# Darcy Weisbach Equation
# in: density, flow velocity, width and height of regen channel, flow resistance coefficient
# out: decrease of pressure per length
def dw_pressureloss(rho,u,D_h,f):
    return rho*u*u/2/D_h*f

# Colebrook White Equation:
# in: roughness, hydraulic diameter, reynolds number
# out: resistance coefficient
def cw_resist(E,D_h,Re):
    def cw_equation(f,E,D_h,Re):
        return -2*np.log(E/(3.7*D_h) + 2.51/(Re*f**0.5))/np.log(10)-1/f**0.5
    return newton(cw_equation, 0.008, args=(E,D_h,Re))

# Nusselt Number Equation
# in: heat transfer coefficient, hydraulic diameter, thermal conductivity
# out: nu number
def nusselt(h,D_h,k):
    return h*D_h/k

# Single Phase Dittus Boelter correlation
# in: Reynold's number Re, Prandtl number Pr, hydraulic diameter D_h, thermal conductivity k
# out: single phase heat trans coef h
def onePhaseH(Re, Pr, D_h, k):
    return 0.023*(Re**0.8)*(Pr**0.4)*k/D_h

# Subcooled H / Single Phase H ratio
# in: wall heat flux qw, mass velocity G kg/m2s, latent heat vaporization h_fg, 
#     bulk liquid specific heat const P c_pf, saturation temp Tsat, bulk liquid temp Tf
# out: subcooled heat transfer coefficient h / single phase h
def subcoolHRatio(qw, G, h_fg, c_pf, Tsat, Tf):
    return 312.8*((qw/(G*h_fg))**0.769)*(0.1+(c_pf*(Tsat-Tf))/h_fg)**(-0.632)

# multiply above two equations to get subcooled heat transfer coefficient

# Combined subcooled heat transfer function
def subcoolHeatTranCoef(qw, Tf, x, y):
    
    # replace filler variables or make a global variable when integrated with the main code
    D_h = hydraulic_d(x,y) #channel dimension
    G = (1.64/n_channels) / (x*y) #mass velocity kg/m^2s aka u*density 
    u = G / 422.6 #flow vel m/s = kg/m2s / kg/m3
    mu = 11.13*10**(-6) #dynamic viscosity
    C_p = 2.232 #spec heat @ const P
    k = 130.7 #thermal conductivity
    Re = reynolds(u,D_h,mu) 
    Pr = prandtl(mu,C_p,k)
    #heat flux; solid will give
    h_fg = 510830 #latent heat vaporization, J/kg
    Tsat = 111.51 #saturation (boil) temp, K
    #bulk liquid temp; solid will give
    return onePhaseH(Re, Pr, D_h, k) * subcoolHRatio(qw, G, h_fg, C_p, Tsat, Tf)

# 0.4786 kg/a = tot fuel mass flow rate
    

# GERMAN ENGINEERING IS THE WORLDS FINEST BUT PURDUE ENGINEERING IS THE MOST COMPLEX

# Critical Heat Flux Equation by *** Purdue
# in: cyanide pill, crayons, mass vel G, latent heat vapor h_fg, length before CHF L_CHF (inner-side channel length w/ margin),
#       hydraulic d D_h, inlet enthalpy h_in, saturated enthalpy @ inlet h_f_in, latent heat vapor @ inlet h_fg_in,
#       liquid density rho_f, surface tension sigma, vapor density rho_g, vodka, whiskey
# middle outputs: Weber number We, inlet thermodynamic equilibrium quality based on pressure at inlet x_e_in, Boiling number Bo
# out: qCHF 
def qCHF_Purdue(G, h_fg, L_CHF, D_h, h_in, h_f_in, h_fg_in, rho_f, sigma, rho_g):
    We = G**2 * D_h / (rho_f / sigma)
    x_e_in = (h_in - h_f_in) / h_fg_in
    # DNB Type Vertical Flow coefficients (see Univ. CHF Correlations for Cryo Flow Boiling in Uniformly Heated Tubes)
    c1 = 0.19
    c2 = -0.22
    c3 = -0.29
    c4 = 1.11
    c5 = 0.57
    Bo = (c1 * (We**c2) * (rho_f/rho_g)**c3 * (1-x_e_in)**(c4+1) * (L_CHF/D_h)**(c5-1)) / 4
    qCHF = Bo * G * h_fg
    return qCHF