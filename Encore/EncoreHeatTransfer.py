import numpy as np
import os
import sys
from contour_parser import parse_contour
from hot_gas_temp import calculate_parameters, calculate_power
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
        P0: stagnation pressure [Pa]
        T0: stagnation temperature [K]
        contour_file_name: the name of the csv file containing the contour of the engine
        fin_width: the minimum fin width - should be found from DFM for 3D printing [mm]
        h_c: channel height [mm]
        gamma: ratio of specific heats
        R: specific gas constant [J/kg-K]
        M: mass fractions of: CO, CO2, H20, O, OH, O2, in that order
        T_inf_0: initial temperature of the coolant fluid [K]

        NOTE: the coolant's starting (inlet) pressure is no longer a required input - it is
        calculated in run_engine() as chamber_pressure*1.2 + the channel's own frictional
        pressure loss, so the fluid always arrives at the injector end with a 20% margin over
        chamber pressure.
 
OUTPUTS
-------
    T2, T3, T_inf
 
ASSUMPTIONS
-----------
The csv file is a CONSTANT DX file showing radius vs x as defined by the contour_parser file
 
"""
#Global constants that we do not control (Checking if we can assume these as constant - Alec)
 
class Engine:
    def __init__(self, n_channels, c_star, t_BW, P0, T0, contour_file_name,
                 fin_width, h_c, gamma, R, M, T_inf_0, OF, coolant,inj_stiffness=0.20):
        self.n_channels = n_channels            # number of channels
        self.c_star = c_star
        self.t_BW = t_BW                        # mm - bottom wall thickness
        self.P0 = P0                            # Pa - chamber/stagnation pressure
        self.T0 = T0                            # K - chamber/stagnation temperature
        self.contour_file_name = contour_file_name
        self.fin_width = fin_width      # mm - minimum fin width per DFM or structural requirements
        self.h_c = h_c                          # mm - channel height (AKA b)
        self.gamma = gamma
        self.R = R                              # J/kg K - specific gas constant for our molecular weights
        self.M = M                              # Mass fractions of: CO, CO2, H20, O, OH, O2, in that order
        self.T_inf_0 = T_inf_0                  # K - initial temperature of the coolant fluid
        self.OF = OF                            # OF - ox to fuel ratio by mass - make sure it is up to date with the CEA
        self.coolant = coolant                  # The coolant fluid that is run thru the channels (str) ex:"IPA"
        self.inj_stiffness = inj_stiffness      # required injector dP as a fraction of P0 (0.15-0.25 typical)
 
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


def run_graphs(T1, T2, T3, T_inf, x, Q_fluid=None, P_chan=None, u_fluid=None, p_gas=None, A=None,
               T_sat=None, OF=None, mdot=None, n_channels=None, h_c=None):
    """Plot temperature, heat, pressure and velocity profiles on a 3x3 grid."""
    psi = 6894.76
    P_chan_psi    = P_chan / psi if P_chan is not None else None
    P_chamber_psi = p_gas / psi if p_gas is not None else None
    dP_chan_psi   = (P_chan - p_gas) / psi if (P_chan is not None and p_gas is not None) else None

    series = [
        (T1, "T1 - hot gas", "Temperature [K]"),
        (T2, "T2 - wall (gas side)", "Temperature [K]"),
        (T3, "T3 - wall (coolant side)", "Temperature [K]"),
        (T_inf, "T_inf - coolant bulk", "Temperature [K]"),
        (Q_fluid, "Heat flux to fluid", "q [MW/m\u00b2]"),
        (dP_chan_psi, "Channel - chamber pressure diff", "\u0394P [psi]"),
        (P_chan_psi, "Channel pressure", "P [psi]"),
        (u_fluid, "Coolant velocity", "u [m/s]"),
        (P_chamber_psi, "Chamber (hot-gas) pressure", "P [psi]"),
    ]

    print("\n")
    print(f"Max Temp Values:")
    print(f"T2 - Wall Gas Max: {max(T2)} k")
    print(f"T3 - Wall Fluid Max: {max(T3)} k")
    print(f"T_inf - Coolant Max: {max(T_inf)} k")

    material_limit_K = 925

    fig, axes = plt.subplots(3, 3, figsize=(14, 11), sharex=True)

    for ax, (data, title, ylabel) in zip(axes.flat, series):
        if data is None:
            ax.axis("off")
            continue
        ax.plot(x, data, linewidth=2, color="#1f4e79")
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.grid(True, linewidth=0.5, alpha=0.3)

    line_limit = axes.flat[1].axhline(material_limit_K, color="red", linestyle="--", label="Material limit (925 K)")
    axes.flat[2].axhline(material_limit_K, color="red", linestyle="--")
    handles = [line_limit]
    if T_sat is not None:
        line_boil = axes.flat[3].plot(x, T_sat, color="orange", linestyle="--", label="Coolant saturation temp (local pressure)")[0]
        axes.flat[2].plot(x, T_sat, color="orange", linestyle="--")
        handles.append(line_boil)

    if A is not None:
        overlay_contour_on_axes(axes, x, A)

    for ax in axes[-1, :]:
        ax.set_xlabel("x [m]")

    info_bits = []
    if OF is not None:
        info_bits.append(f"O/F = {OF:.2f}")
    if mdot is not None:
        info_bits.append(f"m\u0307 = {mdot:.3f} kg/s")
    if n_channels is not None:
        info_bits.append(f"n_channels = {n_channels}")
    if h_c is not None:
        info_bits.append(f"h_c = {h_c*1000:.2f} mm")
    subtitle = "   |   ".join(info_bits)

    title = "Engine Thermal, Pressure, and Velocity Profiles Along Contour"
    if subtitle:
        title += f"\n{subtitle}"
    fig.suptitle(title)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles),
               bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout()
    plt.show()
    
 
def run_section(A, Dt, Rc_throat, a, b, fin_width, t_BW, R, gamma, M, P0, T0, T1, T_inf, Mach, mdot, c_star, dx, L, n_channels, p_curr):
    #define gas constant per station
    mu_gas = calculate_mu_gas(M, T0, P0)
    k_gas = calculate_k_gas(M, T0, P0)
    cp_gas = calculate_cp_gas(M, T0, P0)
 
    #Define residual tolerance for T2 for iteration
    residual_tol = 1e-3
 
    #Calculating all relevant geometric quantities. rt and At are at the throat while r and d are the instantaneous radius and diameter
    r = np.sqrt(A/np.pi)
    d = 2*r
    rt = Dt/2
    At = np.pi*rt**2
 
    u_fluid = calc_velocity(mdot, rho_fluid, a, b) #Fluid velocity in the channel m/s
    mu_fluid = viscosity_wt_temp(coolant_name, T_inf) #Coolant viscosity at local bulk temp
 
    Pr = pran(cp_gas, mu_gas, k_gas) #Gas Prandtl number

    #claude recovery fix, replaced T1 with T_aw everywhere
    recovery = Pr**(1/3)
    T_aw = T1 * (1 + recovery * (gamma - 1)/2 * Mach**2) 

    h2 = hCoolant(mu_fluid,k_f,cp_fluid,rho_fluid,u_fluid,a,b,L) #Heat transfer coefficient from the base wall into the coolant
    

    #Defining variables so they're in scope for after the loop
    T2_guess_prev = 0
    T3_guess_prev = 0
    T2_guess = T_aw
    T3_guess = T_aw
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
 
        pitch_hot = 2*np.pi*r/n_channels
        Rconv_1 = RthConv(h1, pitch_hot, dx)
        R_bw = RthBW(kc, r, t_BW, dx, n_channels)
        R_fin = RthFin(h2,kc,b,fin_width,dx)
        Rconv_2 = RthConv(h2, a, dx)
        R_tot = Rconv_1 + R_bw + 1/((1/R_fin)+(1/Rconv_2))
 
        Q = (T_inf - T_aw)/R_tot #This is the heat flux
        T2_guess = Q*Rconv_1 + T_aw
        T3_guess = Q*R_bw + T2_guess

    T2 = T2_guess
    T3 = T3_guess
 
    R_fluid = (R_fin * Rconv_2) / (R_fin + Rconv_2) #Total thermal resistance from base and fin to fluid
    Q_fluid = (T3 - T_inf)/R_fluid #Heat rate into the fluid
    T_inf_next = T_inf + (Q_fluid) / (mdot * cp_fluid) # ALECS VERSION
    #print(T1, T2, T3, T_inf, T_inf_next)

    # pressure drop calculations 
    E_fric = 15e-6 # hard coded for now [m] 
    Dh = 4 * (a*b) / (2*(a+b)) # hydraliuc diameter 
    fric = f_chruch(Re(rho_fluid, u_fluid, Dh, mu_fluid), Dh, E_fric)
    
    press_out = update_press(p_curr, fric, rho_fluid, u_fluid, dx, Dh)

    return T2, T3, T_inf_next, Q_fluid, press_out, u_fluid
 
 
def run_engine(engine):
    #Set global fluid props 
    global cp_fluid, k_f, viscosity_fluid, rho_fluid, coolant_name
    coolant_name = engine.coolant
    cp_fluid, k_f, viscosity_fluid, rho_fluid = get_fluid_props(engine.coolant)

    #Parsing the given contour and turning it into A(x)
    here = os.path.dirname(os.path.abspath(__file__))
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, engine.contour_file_name)
    chamber_geo = parse_contour(path)
    x, A = chamber_geo["x"], chamber_geo["A"]
    dx = x[1]-x[0]

    Mach, A_star, mdot, res = calculate_parameters(A, x, engine.P0, engine.T0, engine.gamma, engine.R)    
    p_gas = np.array([r[4] for r in res])  # local hot-gas static pressure at each x station [Pa]
    
    OF = engine.OF
    mdot_f = mdot / (OF + 1)
    mdot_f_c = mdot_f / engine.n_channels
 
    a, P_fin, Ac_fin = calculate_geometry(A, x, engine.n_channels, engine.t_BW, engine.fin_width)
 
    T1 = [r[5] for r in res]
    T2 = np.ones(len(x)) * engine.T0
    T3 = np.ones(len(x)) * engine.T0
    T_inf = np.ones(len(x)) * engine.T_inf_0
    # Placeholder inlet pressure just to get the trace's SHAPE - the Darcy-Weisbach loss at each
    # station only depends on rho, mu, v and Dh (all fixed fluid/geometry values here), not on the
    # absolute pressure level, so this trace is identical up to a constant offset regardless of
    # what we start it at. The real starting pressure is solved for and applied below.
    P_chan_placeholder = 0.0
    P_chan = np.ones(len(x)) * P_chan_placeholder

    L = 0 #m Current length along the engine contour - used for Hauser correlation
    Q_fluid = 0
    Q_fluid_total = 0
    output_power = 0
    Q_fluid_arr = np.zeros(len(x))   # heat transfer rate to fluid at each station [W]
    vel_arr = np.zeros(len(x))       # coolant velocity at each station [m/s]

    for i in range(len(x)):
        L += dx
        T2[-1-i], T3[-1-i], Tinf_next, Q_fluid, P_chan_next, u_fluid = run_section(A[-1 - i], chamber_geo["D_t"], chamber_geo["Rc_throat_up"], a[-1-i], engine.h_c, engine.fin_width, engine.t_BW, engine.R, engine.gamma, engine.M, engine.P0, engine.T0, T1[-1-i], T_inf[-1-i], Mach[-1-i], mdot_f_c, engine.c_star, dx, L, engine.n_channels, P_chan[-1-i])
        if i < len(x)-1:
            T_inf[-2-i] = Tinf_next
            P_chan[-2-i] = P_chan_next 
        pitch_hot = 2*np.pi*np.sqrt(A[-1-i]/np.pi) / engine.n_channels      # hot-wall width per channel [m]
        Q_fluid_arr[-1-i] = Q_fluid / (pitch_hot * dx) / 1e6                  # heat flux [MW/m^2]
        vel_arr[-1-i] = u_fluid
        Q_fluid_total += Q_fluid
    
    fluid_power = engine.n_channels*Q_fluid_total
    cp_gas_0 = calculate_cp_gas(engine.M, engine.T0, engine.P0)
    output_power = calculate_power(mdot, cp_gas_0, T1[-1], Mach[-1], engine.gamma, engine.R)

    # Solve for the real coolant inlet (starting) pressure, then shift the whole placeholder
    # trace up to it. channel_pressure_loss is the total frictional drop end-to-end and, per the
    # note above, is the same number no matter what P_chan_placeholder was set to.
    channel_pressure_loss = P_chan[-1] - P_chan[0]
    starting_fluid_pressure = engine.P0 * (1 + engine.inj_stiffness) + channel_pressure_loss
    P_chan = P_chan + (starting_fluid_pressure - P_chan_placeholder)

    print(f"Power to Fluid =     {fluid_power/1000000:.4f} MW")
    print(f"Total power =        {output_power/1000000:.4f} MW")
    print(f"Pct power to fluid = {100*fluid_power/output_power:.4f} %") # FIX ME !!
    print("\n")
    print(f"Chamber Pressure:                    {engine.P0*(1/6894.76):.2f} psi")
    print(f"Required Coolant Starting Pressure:   {starting_fluid_pressure*(1/6894.76):.2f} psi  "f"(= chamber P + {100*engine.inj_stiffness:.0f}% injector dP + channel pressure loss)")
    print(f"Total Pressure Drop In Each Channel:  {channel_pressure_loss*(1/6894.76):.2f} psi")

        # --- Check: coolant-side wall vs. coolant boiling point (after P_chan is shifted to real values) ---
    T_sat = np.array([T_sat_coolant(p) for p in P_chan])
    boiling = T3 > T_sat
    if boiling.any():
        xs = x[boiling]
        print(f"WARNING: T3 above coolant saturation temp at {boiling.sum()} of {len(x)} stations "
              f"(x = {xs.min()*1000:.1f} to {xs.max()*1000:.1f} mm; worst by {np.max(T3 - T_sat):.0f} K)")
    if (T_inf > T_sat).any():
        print("WARNING: coolant BULK temperature exceeds saturation - bulk boiling in the channels.")

    run_graphs(T1, T2, T3, T_inf, x, Q_fluid_arr, P_chan, vel_arr, p_gas, A, T_sat=T_sat,
               OF=engine.OF, mdot=mdot, n_channels=engine.n_channels, h_c=engine.h_c)