# Engine Kinetic Solver (EKS)
# By Zachary Yashar
# Updated to Include Pintle Injector Physics & Stiff Vaporization Kinetics

import cantera as ct
import numpy as np
from pathlib import Path

# --- 1. Inputs ---
p_chamber = 250  # PSI
p_ambient = 14.7 # PSI
Target_Thrust = 2500 # Newtons
D_chamber = 3 # Inches
D_chamber_m = D_chamber * 0.0254 # Meters
round_val = 0.01  # Smallest tolerance on any part
contraction = np.deg2rad(45) # Chamber contraction angle
combustion_pct = 0.95  # Percentage of fuel combusted before throat
rough = 0.001 # Roughness for friction factor

# Injector Geometry
A_ox_m2 = 3.588e-5    # Area of radial oxidizer holes
A_fuel_m2 = 1.618e-5  # Area of annular fuel gap
rho_ox = 1141         # kg/m^3 (LOX)
rho_fuel = 840        # kg/m^3 (Fuel Blend)
h_evap_mix = 500000   # Heat of vaporization J/kg

# Liquid properties lookup: cp (J/kg-K), h_evap (J/kg), t_ref (K)
liquid_props = {
    'IC3H7OH': {'cp': 2600, 'h_evap': 660000,  't_ref': 298.15},
    'H2O':     {'cp': 4184, 'h_evap': 2260000, 't_ref': 298.15},
    'O2':      {'cp': 1700, 'h_evap': 213000,  't_ref': 90.18}
}

fuel_blend = 'IC3H7OH:0.7, H2O:0.3'
oxidizer = 'O2:1.0'

base_path = Path(__file__).parent
yaml_file = base_path / "PROCI_alcohols.yaml"

OF_sweep = np.linspace(1.0, 1.8, num=1) 
max_chamber_temp = 3000  # Kelvin

# --- 2. Define Functions ---
def calculate_pintle_injector(mdot_total, OF_overall, A_ox, A_fuel, r_ox, r_fuel):
    Cd_ox = 0.823
    Cd_fuel = 0.657
    mdot_ox = mdot_total * (OF_overall / (OF_overall + 1))
    mdot_fuel_tot = mdot_total * (1 / (OF_overall + 1))
    
    mdot_fuel_film = mdot_fuel_tot * 0.10
    mdot_fuel_core = mdot_fuel_tot * 0.90
    mdot_core_total = mdot_ox + mdot_fuel_core
    OF_core = mdot_ox / mdot_fuel_core
    
    v_ox = mdot_ox / (r_ox * A_ox * Cd_ox)
    v_fuel = mdot_fuel_core / (r_fuel * A_fuel * Cd_fuel)
    TMR = (mdot_ox * v_ox) / (mdot_fuel_core * v_fuel)
    
    v_relative = np.sqrt(v_ox**2 + v_fuel**2) 
    SMD_microns = 8000 / v_relative  #From Arthur Lefebvre's textbook Atomization and Sprays, combined with TRW's historical pintle data
    
    K_evap = 1.5 * 1e6 
    t_evap = (SMD_microns**2) / K_evap
    v_gas_avg = 30.0 
    L_vap = max(t_evap * v_gas_avg, 0.05) 
    
    return {
        "mdot_core": mdot_core_total,
        "OF_core": OF_core,
        "v_ox": v_ox,
        "v_fuel": v_fuel,
        "TMR": TMR,
        "SMD_microns": SMD_microns,
        "L_vap": L_vap
    }

def Cantera_equilibrium(of_ratio, p_chamber_psi, fuel_str, ox_str):
    gas = ct.Solution(yaml_file)
    p_pa = p_chamber_psi * 6894.76
    gas.set_mixture_fraction(1.0 / (1.0 + of_ratio), fuel_str, ox_str)
    mass_fractions = gas.mass_fraction_dict()
    h_gas_ref = gas.h 
    penalty = 0.0
    for species, y in mass_fractions.items():
        if species in liquid_props:
            p = liquid_props[species]
            warming = p['cp'] * (298.15 - p['t_ref'])
            penalty += y * (warming + p['h_evap'])
    h_liquid_total = h_gas_ref - penalty
    gas.TP = 1200.0, p_pa 
    gas.equilibrate('HP') 
    gas.HP = h_liquid_total, p_pa
    gas.equilibrate('HP')
    return {'T0': gas.T, 'R_spec': ct.gas_constant / gas.mean_molecular_weight, 'gamma': gas.cp_mass / gas.cv_mass}

def Reynolds(rho, mdot, A, Dh, mu):
    u = mdot/(rho*A)
    return rho * u * Dh/mu

def fric_term(Dh, Re, rough=rough):
    f = 0.02 
    if Re < 2300: return 64/Re
    for i in range(20):
        term = rough/(3.7*Dh) + 2.51/(Re*np.sqrt(f))
        g = 1/np.sqrt(f) + 2*np.log10(term)
        dgdf = (-1/(2*f**1.5) + 2 * (1/(term * np.log(10))) * (-2.51/(2*Re*f**1.5)))
        f = f - g/dgdf
        if f <= 0: f = 1e-6
    return f/Dh  

# Updated Shapiro Influence Equations
def dNdx(N, area, heat, gamma, fric, mass, dgammadx, dw_w):
    den = 1 - N
    return N * ((-2*(1 + ((gamma-1)/2)*N)/den) * area + (1 + gamma*N)/den * heat + (gamma*N*(1 + ((gamma-1)/2)*N)/den) * fric + (-1 - gamma*N)/den * mass - dgammadx/gamma + (2*(1 + gamma*N)/den) * dw_w)

def dTdx(N, area, heat, gamma, fric, mass, T, dw_w):
    den = 1 - N
    return T * (((gamma-1)*N/den) * area + (1 - gamma*N)/den * heat + (-(gamma*(gamma-1)*N**2)/(2*den)) * fric + ((gamma-1)*N/den) * mass + (-(gamma-1)*N/den) * dw_w)

def dpdx(N, area, heat, gamma, fric, mass, p, dw_w):
    den = 1 - N
    return p * ((gamma*N/den) * area + (-gamma*N/den) * heat + (-(gamma*N*(1 + (gamma-1)*N))/(2*den)) * fric + (gamma*N/den) * mass + (-2*gamma*N/den) * dw_w)


# --- 3. Main Engine Solver Sweep ---
for OF in OF_sweep:
    print(f"\n=========================================")
    print(f"Solving Chamber for Overall O/F = {OF:.2f}")
    print(f"=========================================")
    
    # a) Initial mdot guess using ideal gas equilibrium
    equ = Cantera_equilibrium(OF, p_chamber, fuel_blend, oxidizer)
    ideal_gamma, ideal_T0, R_spec = equ['gamma'], equ['T0'], equ['R_spec']
    ideal_Ve = np.sqrt((2*ideal_gamma*R_spec*ideal_T0)/(ideal_gamma-1) * (1- (p_ambient/p_chamber)**((ideal_gamma-1)/ideal_gamma)))
    mdot_total = Target_Thrust / ideal_Ve

    # b) Loop over mdots until we reach Target Thrust
    Thrust = 0
    iteration = 0
    
    while abs(Target_Thrust - Thrust) > 10.0 and iteration < 20:
        iteration += 1
        print(f"\n--- Thrust Iteration {iteration} (Guessing Total mdot = {mdot_total:.3f} kg/s) ---")
        
        # 1. Injector Physics
        inj = calculate_pintle_injector(mdot_total, OF, A_ox_m2, A_fuel_m2, rho_ox, rho_fuel)
        L_vap = inj['L_vap']
        OF_core = inj['OF_core']
        mdot_core = inj['mdot_core']
        
        # 2. Setup Kinetics & Pilot Flame
        gas_inj = ct.Solution(yaml_file)
        gas_inj.set_mixture_fraction(1.0 / (1.0 + OF_core), fuel_blend, oxidizer)
        Y_inj = gas_inj.Y  
        
        # Total fuel mass injected into core
        fuel_idx = gas_inj.species_index('IC3H7OH')
        total_fuel_injected = mdot_core * Y_inj[fuel_idx]

        gas = ct.Solution(yaml_file)
        gas.set_mixture_fraction(1.0 / (1.0 + OF_core), fuel_blend, oxidizer)
        p_chamber_pa = p_chamber * 6894.76
        gas.TP = 298.15, p_chamber_pa
        gas.equilibrate('HP') # Pilot Flame
        
        pilot_fraction = 0.02
        mdot_gas = mdot_core * pilot_fraction
        mdot_liq = mdot_core * (1.0 - pilot_fraction)
        mdot_liq_init = mdot_liq
        
        # 3. Chamber Initial Conditions
        A_chamber = np.pi * (D_chamber_m/2)**2
        rho_start = gas.density  
        u_start = mdot_gas / (rho_start * A_chamber) 
        gamma_start = gas.cp/gas.cv
        mach_start = u_start / np.sqrt(gamma_start * (ct.gas_constant / gas.mean_molecular_weight) * gas.T)
        
        state = [[0.0, A_chamber, mach_start, u_start, gas.T, p_chamber_pa, rho_start, gamma_start, gas.Y, mdot_gas, mdot_liq]]
        
        dx = 0.01 * 0.0254 
        fuel_fraction = 1.0
        step_count = 0
        
        # 4. Chamber Integration Loop
        while fuel_fraction > (1.0 - combustion_pct) and state[-1][0] < 2.0:
            x, A, M, u, T, P, rho, gamma_val, Y, current_mdot_gas, current_mdot_liq = state[-1]
            gas.TPY = T, P, Y
            
            # Shrinking Droplet Vaporization Model
            if current_mdot_liq > 0:
                liq_frac = current_mdot_liq / mdot_liq_init
                dm_gas_dx = (mdot_core / L_vap) * (liq_frac**(2/3)) * 1.5
            else:
                dm_gas_dx = 0.0
                
            dw_w_dx = dm_gas_dx / current_mdot_gas
            
            # Chemistry Limiters
            wdot = gas.net_production_rates          
            W_list = gas.molecular_weights           
            W_mix = gas.mean_molecular_weight        
            h_molar = gas.partial_molar_enthalpies   
            
            dY_dx_chem = (wdot * W_list) / (rho * u)
            dY_dx_vap = dw_w_dx * (Y_inj - Y)
            dY_dx_total = dY_dx_chem + dY_dx_vap
            
            depletion_rates = np.where(dY_dx_total < 0, -dY_dx_total / np.maximum(Y, 1e-16), 0)
            safe_dx = 0.5 / max(np.max(depletion_rates), 1e-16) 
            actual_dx = max(min(dx, safe_dx), 5e-6)
            
            dY_step = dY_dx_total * actual_dx
            max_depletion = np.max(np.where(dY_step < 0, -dY_step / np.maximum(Y, 1e-16), 0))
            if max_depletion > 0.9: 
                scale_factor = 0.9 / max_depletion
                dY_dx_chem *= scale_factor
                wdot *= scale_factor 
                dY_dx_total = dY_dx_chem + dY_dx_vap 
            
            # Gradients
            dW_dx = -(W_mix**2) * np.sum(dY_dx_total / W_list)
            mass_term = dW_dx / W_mix
            dQ_dx_mass = (-np.sum(wdot * h_molar) / (rho * u)) - (h_evap_mix * dw_w_dx)
            heat_term = dQ_dx_mass / (gas.cp_mass * T) 
            
            Re = Reynolds(rho, current_mdot_gas, A, D_chamber_m, gas.viscosity)
            fric_term_val = fric_term(D_chamber_m, Re, rough) 
            
            N = M**2
            if N >= 0.99:
                print(f"Choked flow limit reached in chamber at x={x:.3f}m.")
                break

            dn_dx = dNdx(N, 0.0, heat_term, gamma_val, fric_term_val, mass_term, 0.0, dw_w_dx)
            dt_dx = dTdx(N, 0.0, heat_term, gamma_val, fric_term_val, mass_term, T, dw_w_dx)
            dp_dx = dpdx(N, 0.0, heat_term, gamma_val, fric_term_val, mass_term, P, dw_w_dx)
            
            # Step limiters
            dT_proposed = abs(dt_dx * actual_dx)
            dP_proposed = abs(dp_dx * actual_dx)
            dN_proposed = abs(dn_dx * actual_dx)
            if dT_proposed > 5.0: actual_dx *= (10.0 / max(dT_proposed, 1e-9))
            if dP_proposed > 0.02 * P: actual_dx *= ((0.05 * P) / max(dP_proposed, 1e-9))
            if dN_proposed > 0.02 * N: actual_dx *= ((0.05 * N) / max(dN_proposed, 1e-9))
            if current_mdot_liq > 0: actual_dx = min(actual_dx, current_mdot_liq / max(dm_gas_dx, 1e-9))

            # Step
            x_new = x + actual_dx
            T_new = max(T + dt_dx * actual_dx, 300)
            P_new = P + dp_dx * actual_dx
            N_new = N + dn_dx * actual_dx
            
            mdot_gas_new = current_mdot_gas + dm_gas_dx * actual_dx
            mdot_liq_new = current_mdot_liq - dm_gas_dx * actual_dx
            
            Y_new = np.clip(Y + dY_dx_total * actual_dx, 0.0, 1.0) 
            Y_new = Y_new / np.sum(Y_new) 
            
            gas.TPY = T_new, P_new, Y_new
            
            rho_new = gas.density
            u_new = mdot_gas_new / (rho_new * A)
            
            state.append([x_new, A, np.sqrt(max(N_new, 1e-6)), u_new, T_new, P_new, rho_new, gas.cp/gas.cv, Y_new, mdot_gas_new, mdot_liq_new])
            
            # Evaluate Fuel Fraction (Gas phase unburned fuel + Liquid unvaporized fuel)
            unburned_gas_fuel = mdot_gas_new * Y_new[fuel_idx]
            unvaporized_fuel = mdot_liq_new * Y_inj[fuel_idx]
            fuel_fraction = (unburned_gas_fuel + unvaporized_fuel) / total_fuel_injected
            
            step_count += 1
            
        
        # 5. End of Chamber Thrust Calculation
        final_state = state[-1]
        T_e = final_state[4]
        P_e = final_state[5]
        gamma_e = final_state[7]
        R_spec_e = ct.gas_constant / gas.mean_molecular_weight
        
        # Isentropic Expansion to Ambient Pressure
        P_ratio = P_e / (p_ambient * 6894.76)
        
        if P_ratio > 1.0:
            V_exit = np.sqrt((2 * gamma_e * R_spec_e * T_e) / (gamma_e - 1) * (1 - (1.0 / P_ratio)**((gamma_e - 1) / gamma_e)))
        else:
            V_exit = 0.0 
            
        # Total Thrust (Assumes core expansion velocity applies generally to the film cooling as well)
        Thrust = mdot_total * V_exit
        
        print(f"   => Integration complete. L* Required: {final_state[0]:.3f} m")
        print(f"   => Chamber Exit Temp: {T_e:.0f} K, Exit Velocity: {V_exit:.1f} m/s")
        print(f"   => Calculated Thrust: {Thrust:.1f} N")
        
        # 6. Newton Step Update for next mass flow iteration
        if abs(Target_Thrust - Thrust) > 10.0:
            mdot_total = mdot_total * (Target_Thrust / Thrust)

    print(f"\n=========================================")
    print(f"CONVERGED FOR O/F = {OF:.2f}")
    print(f"Final Required Engine Mass Flow: {mdot_total:.3f} kg/s")
    print(f"Final Required Chamber Length:   {state[-1][0]:.3f} m")
    print(f"Final Thrust:                    {Thrust:.1f} N")
    print(f"=========================================")

print("Solver Completed Successfully.")