import numpy as np
import os
import sys
from contour_parser import parse_contour
from hot_gas_temp import calculate_parameters
from geometric_functions import calculate_geometry
import matplotlib.pyplot as plt
from HeatTransferFunct import *
from gasproperties import calculate_mu_gas, calculate_k_gas, calculate_cp_gas  # must come AFTER the star-import above, or it silently overwrites these with the old 2-arg stubs
 
"""
The purpose of this script is to analyze the heat transfer of our regeneratively cooled engine, Encore
 
INPUTS
----------
        n_channels: number of regen channels in an axial cross-section
        c_star: characteristic velocity of the propellant combination
        t_BW: thickness of the bottom wall [mm]
        P0: stagnation pressure [psia]
        T0: stagnation temperature [K]
        contour_file_name: the name of the csv file containing the contour of the engine
        min_fin_width: the minimum fin width - should be found from DFM for 3D printing [mm]
        h_c: channel height [mm]
        gamma: ratio of specific heats
        R: specific gas constant [J/kg-K]
        M: mass fractions of: CO, CO2, H20, O, OH, O2, in that order
        T_inf_0: initial temperature of the coolant fluid [K]
 
OUTPUTS
-------
    T2, T3, T_inf
 
ASSUMPTIONS
-----------
The csv file is a CONSTANT DX file showing radius vs x as defined by the contour_parser file
 
"""
#Global constants that we do not control (Checking if we can assume these as constant - Alec)
cp_fluid = 2.68e3 # J / kg-K
k_f = 0.13 # W / m K
viscosity_fluid = 2.4e-3 # Pa s
rho_fluid = 785 # kg / m3 (const.)
 
class Engine:
    def __init__(self, n_channels, c_star, t_BW, P0, T0, contour_file_name,
                 min_fin_width, h_c, gamma, R, M, T_inf_0):
        self.n_channels = n_channels            # number of channels
        self.c_star = c_star
        self.t_BW = t_BW                        # mm - bottom wall thickness
        self.P0 = P0                            # psia - chamber/stagnation pressure
        self.T0 = T0                            # K - chamber/stagnation temperature
        self.contour_file_name = contour_file_name
        self.min_fin_width = min_fin_width      # mm - minimum fin width per DFM or structural requirements
        self.h_c = h_c                          # mm - channel height (AKA b)
        self.gamma = gamma
        self.R = R                              # J/kg K - specific gas constant for our molecular weights
        self.M = M                              # Mass fractions of: CO, CO2, H20, O, OH, O2, in that order
        self.T_inf_0 = T_inf_0                  # K - initial temperature of the coolant fluid
 
##Claude CSV overlay
def overlay_contour_on_axes(axes, x, A):
    r = np.sqrt(A / np.pi)
    r_max = r.max()
    for ax in np.ravel(axes):
        ax_r = ax.twinx()
        ax_r.plot(x, r, color="gray", linewidth=0.8, alpha=0.35, linestyle=":")
        ax_r.fill_between(x, r, 0, color="lightgray", alpha=0.08)
        ax_r.set_ylim(0, r_max * 2)
        ax_r.set_yticks([])
        ax_r.spines["right"].set_visible(False)


def run_graphs(T1, T2, T3, T_inf, x,A=None):
    """Plot each temperature profile on its own axes in a 2x2 grid."""
    series = [
        (T1, "T1 - hot gas"),
        (T2, "T2 - wall"),
        (T3, "T3 - wall"),
        (T_inf, "T_inf - coolant bulk"),
    ]

    print("\n")
    print(f"Max Temp Values:")
    print(f"T2 - Wall Gas Max: {max(T2)} k")
    print(f"T3 - Wall Fluid Max: {max(T3)} k")
    print(f"T_inf - Coolant Max: {max(T_inf)} k")

    material_limit_K = 925
    boiling_point_K = 508.88  # water @ 450 psia (stand-in for IPA until real high-pressure IPA data is available)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    for ax, (T, label) in zip(axes.flat, series):
        ax.plot(x, T, linewidth=2, color="#1f4e79")
        ax.set_title(label)
        ax.grid(True, linewidth=0.5, alpha=0.3)

    line_limit = axes.flat[1].axhline(material_limit_K, color="red", linestyle="--", label="Material limit (925 K)")
    axes.flat[2].axhline(material_limit_K, color="red", linestyle="--")
    line_boil = axes.flat[3].axhline(boiling_point_K, color="orange", linestyle="--", label="Boiling point (water @ 450 psia)")

    if A is not None:
        overlay_contour_on_axes(axes, x, A)

    for ax in axes[-1, :]:
        ax.set_xlabel("x [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Temperature [K]")

    fig.suptitle("Temperature Profiles Along Engine Contour")
    fig.legend(handles=[line_limit, line_boil], loc="lower center", ncol=2,
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout()
    plt.show()
 
def run_section(A, Dt, Rc_throat, a, b, fin_width, t_BW, R, gamma, Y_gas, P0, T0, T1, T_inf, Mach, mdot, c_star, dx):
    #define gas constant per station
    mu_gas = calculate_mu_gas(Y_gas, T1, P0 * 6894.76)
    k_gas = calculate_k_gas(Y_gas, T1, P0 * 6894.76)
    cp_gas = calculate_cp_gas(Y_gas, T1, P0 * 6894.76)
 
    P0 = P0*6894.76             #psia to Pa 
 
    #Define residual tolerance for T2 for iteration
    residual_tol = 1e-3
 
    #Calculating all relevant geometric quantities. rt and At are at the throat while r and d are the instantaneous radius and diameter
    r = np.sqrt(A/np.pi)
    d = 2*r
    rt = Dt/2
    At = np.pi*rt**2
 
    u_fluid = calc_velocity(mdot, rho_fluid, a, b) #Fluid velocity in the channel
 
    Pr = pran(cp_gas, mu_gas, k_gas) #Gas Prandtl number
 
    h2 = hCoolantG(viscosity_fluid,k_f,cp_fluid,rho_fluid,u_fluid,a,b) #Heat transfer coefficient from the base wall into the coolant
 
    #Defining variables so they're in scope for after the loop
    T2_guess_prev = 0
    T3_guess_prev = 0
    T2_guess = T1
    T3_guess = T1
    Rconv_1 = 0
    R_bw = 0
    R_fin = 0
    R_tot = 0
    Q = 0
 
    while(abs(T2_guess_prev - T2_guess) > residual_tol):
        T2_guess_prev = T2_guess
        T3_guess_prev = T3_guess
        kc = calculate_kc(T2_guess, T3_guess) #Thermal conductivity of inconel 718
 
        h1 = h_bartz(T2_guess, T0, gamma, Mach, Dt, mu_gas, cp_gas, Pr, P0, c_star, Rc_throat, At, A)
 
        Rconv_1 = RthConv(h1, a+fin_width, dx)
        R_bw = RthBW(kc, d, t_BW, dx)
        R_fin = RthFin(h2,kc,b,fin_width,dx)
        Rconv_2 = RthConv(h2, a, dx)
        R_tot = Rconv_1 + R_bw + 1/((1/R_fin)+(1/Rconv_2))
 
        Q = (T_inf - T1)/R_tot #This is the heat flux
        T2_guess = Q*Rconv_1 + T1
        T3_guess = Q*R_bw + T2_guess
 
    T2 = T2_guess
    T3 = T3_guess
 
    m = rho_fluid * a * b * dx
    t = dx/u_fluid
    R_fluid = (R_fin * Rconv_2) / (R_fin + Rconv_2) #Total thermal resistance from base and fin to fluid
    Q_fluid = (T3 - T_inf)/R_fluid #Heat rate into the fluid
    A_fluid = dx*(a+2*b)
    T_inf_next = T_inf + (Q_fluid) / (mdot * cp_fluid) # ALECS VERSION
 
    return T2, T3, T_inf_next
 
 
def run_engine(engine):
    #Parsing the given contour and turning it into A(x)
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, engine.contour_file_name)
    chamber_geo = parse_contour(path)
    x, A = chamber_geo["x"], chamber_geo["A"]
    dx = x[1]-x[0]
 
    M, A_star, mdot, res = calculate_parameters(A, x, engine.P0*6894.76, engine.T0, engine.gamma, engine.R)
 
    OF = 1.3 # define this elsewhere - FIX ME
    mdot_f = mdot / (OF + 1)
    mdot_f_c = mdot_f / engine.n_channels
 
    a, w_fin, P_fin, Ac_fin = calculate_geometry(A, x, engine.n_channels, engine.t_BW, engine.min_fin_width)
 
    T1 = [r[5] for r in res]
    T2 = np.ones(len(x)) * engine.T0
    T3 = np.ones(len(x)) * engine.T0
    T_inf = np.ones(len(x)) * engine.T_inf_0
    for i in range(len(x)):
        T2[-1-i], T3[-1-i], Tinf_next = run_section(A[-1 - i], chamber_geo["D_t"], chamber_geo["Rc_throat_up"], a[-1-i], engine.h_c, w_fin[-1-i], engine.t_BW, engine.R, engine.gamma, engine.M, engine.P0, engine.T0, T1[-1-i], T_inf[-1-i], M[-1-i], mdot_f_c, engine.c_star, dx)
        if i < len(x)-1:
            T_inf[-2-i] = Tinf_next
 
    run_graphs(T1, T2, T3, T_inf, x,A)
 
if __name__ == "__main__":
    Encore = Engine(
        n_channels=20,
        c_star=1900,
        t_BW= 0.0625 * 0.0254,
        P0=450,
        T0=2500,
        contour_file_name="engine_contour.csv",
        min_fin_width=1/10000,
        h_c = 0.375 * 0.0254,
        gamma=1.22,
        R=320,
        M=[0.05, 0.36, 0.29, 0.01, 0.05, 0.24],
        T_inf_0=270
    )
 
    run_engine(Encore)
