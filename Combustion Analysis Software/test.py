import cantera as ct
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# --- 1. Updated Influence Functions ---
def dNdx(N, area, heat, gamma, fric, mass, dgammadx, dw_w):
    den = 1 - N
    return N * (
        (-2*(1 + ((gamma-1)/2)*N)/den) * area
        + (1 + gamma*N)/den * heat
        + (gamma*N*(1 + ((gamma-1)/2)*N)/den) * fric
        + (-1 - gamma*N)/den * mass
        - dgammadx/gamma
        + (2*(1 + gamma*N)/den) * dw_w  
    )

def dTdx(N, area, heat, gamma, fric, mass, T, dw_w):
    den = 1 - N
    return T * (
        ((gamma-1)*N/den) * area
        + (1 - gamma*N)/den * heat
        + (-(gamma*(gamma-1)*N**2)/(2*den)) * fric
        + ((gamma-1)*N/den) * mass
        + (-(gamma-1)*N/den) * dw_w     
    )

def dpdx(N, area, heat, gamma, fric, mass, p, dw_w):
    den = 1 - N
    return p * (
        (gamma*N/den) * area
        + (-gamma*N/den) * heat
        + (-(gamma*N*(1 + (gamma-1)*N))/(2*den)) * fric
        + (gamma*N/den) * mass
        + (-2*gamma*N/den) * dw_w       
    )

# --- 2. Injector Model Function ---
def calculate_pintle_injector(mdot_total, OF_overall, A_ox_m2, A_fuel_m2, rho_ox, rho_fuel):
    """
    Calculates the physics of a Pintle Injector, including O/F shift, 
    velocities, Total Momentum Ratio (TMR), and Vaporization Length.
    """
    # Using your provided EXPERIMENTAL Discharge Coefficients
    Cd_ox = 0.823
    Cd_fuel = 0.657
    
    # Base Mass Flow Split
    mdot_ox = mdot_total * (OF_overall / (OF_overall + 1))
    mdot_fuel_tot = mdot_total * (1 / (OF_overall + 1))
    
    # Film Cooling Split (10% fuel to walls)
    mdot_fuel_film = mdot_fuel_tot * 0.10
    mdot_fuel_core = mdot_fuel_tot * 0.90
    
    mdot_core_total = mdot_ox + mdot_fuel_core
    
    # The actual O/F ratio that the Cantera kinetics solver will see in the core!
    OF_core = mdot_ox / mdot_fuel_core
    
    # Injection Velocities (m/s) -> v = mdot / (rho * Area * Cd)
    v_ox = mdot_ox / (rho_ox * A_ox_m2 * Cd_ox)
    v_fuel = mdot_fuel_core / (rho_fuel * A_fuel_m2 * Cd_fuel)
    
    # Total Momentum Ratio (TMR)
    momentum_ox = mdot_ox * v_ox
    momentum_fuel = mdot_fuel_core * v_fuel
    TMR = momentum_ox / momentum_fuel
    
    # Droplet Sizing & Vaporization (Sauter Mean Diameter - SMD)
    v_relative = np.sqrt(v_ox**2 + v_fuel**2) 
    
    # TWEAK 1: More aggressive sheer shattering (typical for pintles)
    SMD_microns = 8000 / v_relative 
    
    # Vaporization Length (L_vap) using the D^2 Law
    # TWEAK 2: Increased evaporation constant due to high-temp radiation
    K_evap = 1.5 * 1e6 # microns^2 / sec
    t_evap = (SMD_microns**2) / K_evap
    v_gas_avg = 30.0 
    L_vap = max(t_evap * v_gas_avg, 0.05)
    
    return {
        "mdot_core": mdot_core_total,
        "mdot_film": mdot_fuel_film,
        "OF_core": OF_core,
        "v_ox": v_ox,
        "v_fuel": v_fuel,
        "TMR": TMR,
        "SMD_microns": SMD_microns,
        "L_vap": L_vap
    }


# --- 3. Base Inputs ---
p_chamber = 250 
D_chamber_m = 3 * 0.0254 
step_size_in = 0.01      
dx = step_size_in * 0.0254
p_chamber_pa = p_chamber * 6894.76
h_evap_mix = 500000 

mdot_total = 1.0  # kg/s overall engine mass flow
OF = 1.2          # Overall engine O/F ratio

# Load Chemical Mechanism
base_path = Path(__file__).parent
yaml_file = base_path / "PROCI_alcohols.yaml"

# --- 4. Call Injector Physics FIRST ---
# Actual Oxidizer Area from Pintle Modification Plan PDF (35.88 mm^2)
A_ox_m2 = 3.588e-5    

# Actual Fuel Area from Pintle Sizing.xlsx (16.18 mm^2)
A_fuel_m2 = 1.618e-5  

rho_ox = 1141       
rho_fuel = 840      

inj = calculate_pintle_injector(mdot_total, OF, A_ox_m2, A_fuel_m2, rho_ox, rho_fuel)

L_vap = inj['L_vap']
OF_core = inj['OF_core']
mdot_core = inj['mdot_core']

print("\n--- Injector Performance ---")
print(f"Overall O/F:     {OF:.3f}")
print(f"Core O/F Ratio:  {OF_core:.3f} (Shifted due to 10% film cooling)")
print(f"TMR:             {inj['TMR']:.2f}")
print(f"Ox Velocity:     {inj['v_ox']:.1f} m/s")
print(f"Fuel Velocity:   {inj['v_fuel']:.1f} m/s")
print(f"Droplet SMD:     {inj['SMD_microns']:.1f} microns")
print(f"Calc. L_vap:     {L_vap:.3f} meters")
print("----------------------------\n")


# --- 5. Initialize Kinetics Using CORE Physics ---
pilot_fraction = 0.02 
mdot_gas = mdot_core * pilot_fraction
mdot_liquid = mdot_core * (1.0 - pilot_fraction)

# Get the exact mass fractions of the UNBURNED liquid being injected
gas_inj = ct.Solution(yaml_file)
gas_inj.set_mixture_fraction(1.0 / (1.0 + OF_core), 'IC3H7OH:0.7, H2O:0.3', 'O2:1.0')
Y_inj = gas_inj.Y  

# Set up the MAIN gas and burn it to equilibrium to act as the Pilot Flame
gas = ct.Solution(yaml_file)
gas.set_mixture_fraction(1.0 / (1.0 + OF_core), 'IC3H7OH:0.7, H2O:0.3', 'O2:1.0')
gas.TP = 298.15, p_chamber_pa
gas.equilibrate('HP')

A_chamber = np.pi * (D_chamber_m/2)**2
rho_start = gas.density
u_start = mdot_gas / (rho_start * A_chamber) 
gamma_start = gas.cp / gas.cv
mach_start = u_start / np.sqrt(gamma_start * (ct.gas_constant / gas.mean_molecular_weight) * gas.T)


# --- 6. The Euler Integration Loop ---
x_history, T_history, P_history, M_history, m_gas_history = [], [], [], [], []
state = [[0.0, A_chamber, mach_start, u_start, gas.T, p_chamber_pa, rho_start, gamma_start, gas.Y, mdot_gas, mdot_liquid]]

print(f"Starting Vaporization Loop...")
print(f"Pilot Flame Anchor Temp: {gas.T:.1f} K")
print(f"Initial Core Velocity:   {u_start:.2f} m/s | Initial Mach: {mach_start:.4f}")

step_count = 0
max_steps = 1000000

while state[-1][10] > 0.005 and step_count < max_steps:
    
    x, A, M, u, T, P, rho, gamma_val, Y, current_mdot_gas, current_mdot_liq = state[-1]
    gas.TPY = T, P, Y
    
    # 1. Vaporization & Mass Transfer (Linear Model)
    # Important: Vaporization rate is based on the CORE mass flow now
    if current_mdot_liq > 0:
        dm_gas_dx = mdot_core / L_vap  
    else:
        dm_gas_dx = 0.0
        
    dw_w_dx = dm_gas_dx / current_mdot_gas
    
    # 2. Raw Chemistry
    wdot = gas.net_production_rates          
    W_list = gas.molecular_weights           
    W_mix = gas.mean_molecular_weight        
    h_molar = gas.partial_molar_enthalpies   
    
    dY_dx_chem = (wdot * W_list) / (rho * u)
    dY_dx_vap = dw_w_dx * (Y_inj - Y)
    dY_dx_total = dY_dx_chem + dY_dx_vap
    
    # Reaction Rate Limiter
    depletion_rates = np.where(dY_dx_total < 0, -dY_dx_total / np.maximum(Y, 1e-16), 0)
    max_depletion_rate = np.max(depletion_rates)
    
    safe_dx = 0.5 / max(max_depletion_rate, 1e-16) 
    actual_dx = min(dx, safe_dx)
    actual_dx = max(actual_dx, 5e-6)
    
    dY_step = dY_dx_total * actual_dx
    depletion_fractions = np.where(dY_step < 0, -dY_step / np.maximum(Y, 1e-16), 0)
    max_depletion = np.max(depletion_fractions)
    
    if max_depletion > 0.9: 
        scale_factor = 0.9 / max_depletion
        dY_dx_chem *= scale_factor
        wdot *= scale_factor 
        dY_dx_total = dY_dx_chem + dY_dx_vap 
    
    # 3. Source Terms 
    dW_dx = -(W_mix**2) * np.sum(dY_dx_total / W_list)
    mass_term = dW_dx / W_mix
    
    chem_heat = -np.sum(wdot * h_molar) / (rho * u)
    vap_penalty = h_evap_mix * dw_w_dx 
    dQ_dx_mass = chem_heat - vap_penalty
    heat_term = dQ_dx_mass / (gas.cp_mass * T) 
    
    fric_term_val = 0.02 / D_chamber_m 
    N = M**2
    if N >= 0.99: 
        print("Choked flow limit reached.")
        break

    # 4. Shapiro Gradients
    dn_dx = dNdx(N, 0.0, heat_term, gamma_val, fric_term_val, mass_term, 0.0, dw_w_dx)
    dt_dx = dTdx(N, 0.0, heat_term, gamma_val, fric_term_val, mass_term, T, dw_w_dx)
    dp_dx = dpdx(N, 0.0, heat_term, gamma_val, fric_term_val, mass_term, P, dw_w_dx)
    
    # 5. Gas Dynamics Limiters (TIGHTENED FOR SMOOTHNESS)
    dT_proposed = abs(dt_dx * actual_dx)
    dP_proposed = abs(dp_dx * actual_dx)
    dN_proposed = abs(dn_dx * actual_dx)
    
    # Force the solver to take microscopic steps during violent ignition
    if dT_proposed > 5.0: actual_dx *= (5.0 / max(dT_proposed, 1e-9))
    if dP_proposed > 0.02 * P: actual_dx *= ((0.02 * P) / max(dP_proposed, 1e-9))
    if dN_proposed > 0.02 * N: actual_dx *= ((0.02 * N) / max(dN_proposed, 1e-9))

    # Liquid Depletion Limiter
    if current_mdot_liq > 0:
        max_dx_for_liquid = current_mdot_liq / dm_gas_dx
        actual_dx = min(actual_dx, max_dx_for_liquid)

    # 6. Euler Step
    x_new = x + actual_dx
    T_new = T + dt_dx * actual_dx
    P_new = P + dp_dx * actual_dx
    N_new = N + dn_dx * actual_dx
    
    mdot_gas_new = current_mdot_gas + dm_gas_dx * actual_dx
    mdot_liq_new = current_mdot_liq - dm_gas_dx * actual_dx
    
    Y_new = Y + dY_dx_total * actual_dx
    Y_new = np.clip(Y_new, 0.0, 1.0) 
    Y_new = Y_new / np.sum(Y_new) 
    T_new = max(T_new, 300) 

    # 7. Sync & Log
    try:
        gas.TPY = T_new, P_new, Y_new
    except Exception as e:
        print(f"Cantera crashed at step {step_count}: {e}")
        break

    rho_new = gas.density
    gamma_new = gas.cp / gas.cv
    u_new = mdot_gas_new / (rho_new * A)
    M_new = np.sqrt(max(N_new, 1e-6))
    
    state.append([x_new, A, M_new, u_new, T_new, P_new, rho_new, gamma_new, Y_new, mdot_gas_new, mdot_liq_new])
    x_history.append(x_new); T_history.append(T_new); P_history.append(P_new); M_history.append(M_new); m_gas_history.append(mdot_gas_new)
    
    step_count += 1
    
    if step_count % 10000 == 0:
        # Measure vaporization percentage against the CORE flow
        gas_pct = (mdot_gas_new / mdot_core) * 100
        print(f"Step {step_count}: x={x_new:.4f}m, dx={actual_dx:.1e}m, T={T_new:.0f}K, Core Vaporized={gas_pct:.1f}%")

print(f"--- Test Finished ---")
print(f"Total Chamber length required: {x_history[-1]:.4f}m")

# --- Calculate C* (Characteristic Velocity) ---
# We use the final thermodynamic state of the gas at the end of the chamber.
# Cantera's gas object holds the state of the very last integration step.

gamma_final = gas.cp / gas.cv
MW_final = gas.mean_molecular_weight        # kg/kmol
R_universal = ct.gas_constant               # J/(kmol*K)
R_specific = R_universal / MW_final         # J/(kg*K)
T_final = gas.T                             # K

# Calculate the Vandenkerckhove function (the gamma term in the denominator)
gamma_term = gamma_final * np.sqrt((2.0 / (gamma_final + 1.0)) ** ((gamma_final + 1.0) / (gamma_final - 1.0)))

# Calculate theoretical C*
c_star_simulated = np.sqrt(gamma_final * R_specific * T_final) / gamma_term

print(f"\n--- Performance Analysis ---")
print(f"Final Chamber Temp:    {T_final:.0f} K")
print(f"Final Gamma (cp/cv):   {gamma_final:.4f}")
print(f"Final Molecular Wt:    {MW_final:.2f} kg/kmol")
print(f"Simulated C*:          {c_star_simulated:.1f} m/s")
print(f"Excel Theoretical C*:  1838.7 m/s")
print(f"C* Efficiency:         {(c_star_simulated / 1838.7) * 100:.1f} %")
print(f"----------------------------\n")


# Plotting
fig, axs = plt.subplots(3, 1, figsize=(8, 10))
axs[0].plot(x_history, T_history, 'r'); axs[0].set_ylabel("Temperature (K)")
axs[1].plot(x_history, np.array(P_history)/6894.76, 'b'); axs[1].set_ylabel("Pressure (PSI)")
# Plot gas percentage relative to the CORE mass
axs[2].plot(x_history, np.array(m_gas_history)/mdot_core*100, 'g'); axs[2].set_ylabel("Core Gas Mass Fraction (%)")
axs[2].set_xlabel("Chamber Length (m)")
plt.tight_layout()
plt.show()