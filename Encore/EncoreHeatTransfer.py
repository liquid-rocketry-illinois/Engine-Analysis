import numpy as np
import os
import sys
from contour_parser import parse_contour
from hot_gas_temp import calculate_parameters
from geometric_functions import calculate_geometry
import matplotlib.pyplot as plt
from HeatTransferFunct import *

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
    """
    Overlay the engine's radius profile (derived from the same contour-based
    area array A used everywhere else in this script) onto each subplot in
    `axes`, on its own secondary y-axis, so you can visually line up each
    temperature curve against the nozzle shape (chamber / throat / bell).

    axes : array of matplotlib Axes (the 2x2 grid from run_graphs)
    x    : axial position array [m] -- same x already used for T1/T2/T3/T_inf
    A    : cross-sectional area array [m^2] -- same A parsed from the contour
           CSV in run_engine(); radius is derived the same way it already is
           in run_section() (r = sqrt(A/pi)), so this uses no new assumptions.

    The radius axis is deliberately GROUNDED at 0 and drawn symmetrically
    (+r and -r, with a light fill between) rather than left to auto-scale.
    Auto-scaling zooms tightly around just [r.min(), r.max()], which crops
    out the zero baseline and makes a normal, gentle nozzle taper look like
    an exaggerated sharp spike -- grounding it restores the actual
    proportions so the converging/throat/diverging shape reads correctly.
    """
    r = np.sqrt(A / np.pi)
    r_max = r.max()
    for ax in np.ravel(axes):
        ax_r = ax.twinx()
        ax_r.plot(x, r, color="gray", linewidth=1.2, alpha=0.7)
        ax_r.plot(x, -r, color="gray", linewidth=1.2, alpha=0.7)
        ax_r.fill_between(x, r, -r, color="lightgray", alpha=0.15)
        ax_r.set_ylim(-r_max * 1.15, r_max * 1.15)
        ax_r.set_ylabel("Radius [m]", color="gray", fontsize=8)
        ax_r.tick_params(axis="y", labelcolor="gray", labelsize=7)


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

    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True)
    for ax, (T, label) in zip(axes.flat, series):
        ax.plot(x, T, linewidth=2, color="#1f4e79")
        ax.set_title(label)
        ax.grid(True, linewidth=0.5, alpha=0.3)

    if A is not None:
        overlay_contour_on_axes(axes, x, A)

    for ax in axes[-1, :]:
        ax.set_xlabel("x [m]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Temperature [K]")

    fig.suptitle("Temperature Profiles Along Engine Contour")
    fig.tight_layout()
    plt.show()

def run_section(A, Dt, Rc_throat, a, b, fin_width, t_BW, R, gamma, cp_gas, P0, T0, T1, T_inf, M, mdot, c_star, dx):
    #Redefining all our inputs to standard metric units - (getting rid of all this bc we now only in meters)
    '''
    A = A/1000000               #mm2 to m2 ----------------- Is this right ?????????
    Dt = Dt/1000                #mm to m
    Rc_throat = Rc_throat/1000  #mm to m
    a = a/1000                  #mm to m
    b = b/1000                  #mm to m
    fin_width = fin_width/1000  #mm to m
    t_BW = t_BW/1000            #mm to m
    '''
    P0 = P0*6894.76             #psia to Pa 

    #Define residual tolerance for T2 for iteration
    residual_tol = 1e-3

    #Calculating all relevant geometric quantities. rt and At are at the throat while r and d are the instantaneous radius and diameter
    r = np.sqrt(A/np.pi)
    d = 2*r
    rt = Dt/2
    At = np.pi*rt**2

    u_fluid = calc_velocity(mdot, rho_fluid, a, b) #Fluid velocity in the channel 
    #print(f"a is : {a} and b is : {b}")

    mu_gas = calculate_mu_gas(M, T1) #Gas dynamic viscosity
    k_gas = calculate_k_gas(M, T1) #Gas thermal conductivity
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
        kc = calculate_kc(T2_guess, T3_guess) #Thermal conductivity of inconel 718 - 0.2

        h1 = h_bartz(T2_guess, T0, gamma, M, Dt, mu_gas, cp_gas, Pr, P0, c_star, Rc_throat, At, A)

        Rconv_1 = RthConv(h1, a+fin_width, dx)
        R_bw = RthBW(kc, d, t_BW, dx)
        R_fin = RthFin(h2,kc,b,fin_width,dx) # causing ERROR - div by zero 
        Rconv_2 = RthConv(h2, a, dx)
        R_tot = Rconv_1 + R_bw + 1/((1/R_fin)+(1/Rconv_2))

        Q = (T_inf - T1)/R_tot #This is the heat flux
        T2_guess = Q*Rconv_1 + T1
        T3_guess = Q*R_bw + T2_guess

    T2 = T2_guess
    T3 = T3_guess

    m = rho_fluid * a * b * dx #DEFINE THIS SHIT LATER THIS SHOULD BE MASS PER UNIT SECTION
    t = dx/u_fluid #Time it takes for fluid to travel through the section
    R_fluid = 1/((1/R_fin)+(1/Rconv_2)) #Total thermal resistance from base and fin to fluid  ---- R_fin is ZERO - div by ZERO ERROR !!
    Q_fluid = (T3 - T_inf)/R_fluid #Heat rate into the fluid
    A_fluid = dx*(a+2*b)
    # T_inf_next = T_inf + (Q_fluid*A_fluid*t)/(m*cp_fluid) #The next section's T_inf is the current section's T_inf plus the heat added to the fluid over the time it takes to travel through the section
    T_inf_next = T_inf + (Q_fluid) / (mdot * cp_fluid) # ALECS VERSION

    return T2, T3, T_inf_next


def run_engine(engine):
    #Parsing the given contour and turning it into A(x)
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, engine.contour_file_name)
    chamber_geo = parse_contour(path)
    x, A = chamber_geo["x"], chamber_geo["A"]
    dx = x[1]-x[0]

    #Running the hot gas calculations based on our defined inputs and the contour from the csv. Included in the "res" variable are x, A, area ratio, M, p, and T in that order
    M, A_star, mdot, res = calculate_parameters(A, x, engine.P0*6894.76, engine.T0, engine.gamma, engine.R)
    #print(f"calc params variables: A:{A} ; x:{x} ; P0:{engine.P0} ; T0:{engine.T0} ; gamma:{engine.gamma} ; R: {engine.R}")
    #print(f"Mach fro calc params func: {M}")

     # calculate the m dot of fuel and in each chan
    # mdot var is chocked mass flow thru the throat 
    #print(f"Mdot total is {mdot} kg/s")
    # manual overide 
    #mdot = 2
    OF = 1.3 # define this elsewhere - FIX ME
    mdot_f = mdot / (OF + 1)
    mdot_f_c = mdot_f / engine.n_channels

    #Running the geometry functions on our contour based on our defined channel parameters to get the channel dimensions at every station
    a, w_fin, P_fin, Ac_fin = calculate_geometry(A, x, engine.n_channels, engine.t_BW, engine.min_fin_width)

    cp_gas = 0.2*1000 #Gas specific heat !!!FIX THIS!!! GET THIS VALUE FROM A CALCULATE_CP FUNCTION

    T1 = [r[5] for r in res]
    T2 = np.ones(len(x)) * engine.T0
    T3 = np.ones(len(x)) * engine.T0
    T_inf = np.ones(len(x)) * engine.T_inf_0
    #We now have all required inputs to run through our stations. We will start at the back end and go towards the injector. They will be zero-indexed.
    for i in range(len(x)):
        T2[-1-i], T3[-1-i], Tinf_next = run_section(A[-1 - i], chamber_geo["D_t"], chamber_geo["Rc_throat_up"], a[-1-i], engine.h_c, Ac_fin[-1-i], engine.t_BW, engine.R, engine.gamma, cp_gas, engine.P0, engine.T0, T1[-1-i], T_inf[-1-i],M[-1-i], mdot_f_c, engine.c_star, dx)
        if i < len(x)-1:
            T_inf[-2-i] = Tinf_next

    run_graphs(T1, T2, T3, T_inf, x,A)

if __name__ == "__main__":
    # All of our input parameters are defined here
    Encore = Engine(
        n_channels=40,
        c_star=1900, #"idk bruh change this",
        t_BW= 0.15 * 0.0254, #m
        P0=450, # in psia
        T0=3200, # in K
        contour_file_name="engine_contour.csv", # This is in m !!!!!!!!!!
        min_fin_width=1/1000,
        h_c = 0.375 * 0.0254, # in meters 
        gamma=1.22,
        R=320,
        M=[0.05, 0.36, 0.29, 0.01, 0.05, 0.24], # mass fractions 
        T_inf_0=300
    )

    run_engine(Encore)