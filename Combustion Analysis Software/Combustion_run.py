#This is the main file that will optimize the chamber, output the best profile, and output the temperature profile


# ------ Run in terminal ------------
#  python -m pip install rocketcea
#  pip install cantera

import numpy as np
from pathlib import Path
import cantera as ct


base_path = Path(__file__).parent
yaml_file = base_path / "PROCI_alcohols.yaml"

# ------- Input constants, these will not be iterated over  -------------

p_e = 14.7     # Exit Pressure, psi
contraction_angle = 45 #Set the contraction angle of the chamber to the throat (deg)
NumElementsStraight = 10  #Number of elements in the straight section of the chamber, decrease to improve run time
NumElementsConv = 15 #Number of elements in the converging section of the chamber
L_star = 1     # L Star, m. This and initial value/guess, 1 m typ
OF_ratio = 1.216   #mass of oxidizer/mass of fuel  *future improvement, add cantara solver for this. Adiabatic flame temp
p_c = 250     # Chamber Pressure psi

# ------- Input values to test over -------------

ChamberDiaRange = [0,4] #Range of acceptible chamber diameters in inches
ChamberLenRange = [0,12] #Range of acceptible chamber lenghts in inches
CombustionPercentage = 0.95
#note, add something that gives mdot of perfectly expanded cea engine so user can go +- of that
mdot_range = [0,3] #target mass flow rate (kg/s), this will set your thrust
r_of = 1.216   # OF Ratio, get this value from Optimize OF ratio script. Mass fraction

def ablative_equilibrium(of_ratio, p_chamber_psi):
    p_chamber = p_chamber_psi * 6894.76 # Convert to Pascals
    t_LOX = 90.18               # Storage temp of LOX (K)
    t_fuel = 298.15             # Storage temp of IPA/Water (K)

  
    # --- 2. LIQUID PROPERTIES (For Enthalpy Balance) ---
    # Specific Heat Capacities (J/kg-K)
    cp_l_o2 = 1700
    cp_l_ipa = 2600
    cp_l_h2o = 4184

    # Latent Heat of Vaporization (J/kg)
    h_evap_o2 = 213000
    h_evap_ipa = 660000
    h_evap_h2o = 2260000

    # --- 3. CALCULATE MASS FRACTIONS ---
    # Fuel is 70% IPA (IC3H7OH), 30% Water (H2O)
    total_mass = 1.0 + of_ratio
    y_ipa = 0.7 / total_mass
    y_h2o_fuel = 0.3 / total_mass
    y_o2 = of_ratio / total_mass
    mass_fractions = {'IC3H7OH': y_ipa, 'H2O': y_h2o_fuel, 'O2': y_o2}

    # --- 4. CALCULATE LIQUID ENTHALPY ---
    gas = ct.Solution(yaml_file)
    # Set gas to reference temperature to get gas-phase baseline enthalpy
    gas.TPY = 298.15, p_chamber, mass_fractions
    h_gas_ref = gas.h 

    # Calculate the "penalty" (energy needed to warm LOX and vaporize all the liquids)
    # This isn't very big, I just wanted to see the effect and it is technically more accurate
    penalty = (
        y_o2 * (cp_l_o2 * (298.15 - t_LOX) + h_evap_o2) +
        y_ipa * (h_evap_ipa) + 
        y_h2o_fuel * (h_evap_h2o)
    )
    h_liquid_total = h_gas_ref - penalty

    # --- 5. COMBUSTION EQUILIBRIUM ---
    # Instead of finding T_inlet_eff (which fails), we jump to a hot state
    # and then force the enthalpy to match our liquid reactants.
    gas.TPY = 1000.0, p_chamber, mass_fractions # Start vaporized
    gas.equilibrate('TP')                       # Get initial combustion products

    # Now set the enthalpy to the liquid value and find the true flame temperature
    gas.HPY = h_liquid_total, p_chamber, gas.Y
    gas.equilibrate('HP')

    # --- 6. EXTRACT RESULTS ---
    t0 = gas.T
    r_spec = ct.gas_constant / gas.mean_molecular_weight
    cp = gas.cp_mass
    cv = gas.cv_mass
    gamma = cp / cv
    mw = gas.mean_molecular_weight

    return t0, r_spec, cp, cv, gamma, mw

def throat_diameter(mdot, p_c_psi, T0, gamma, R):
    """
    Compute throat diameter for choked flow.
    """
    p_c = p_c_psi*6894.76
    # Critical (choked) temperature and pressure
    T_star = T0 / (1 + (gamma-1)/2)
    P_star = p_c * (1 + (gamma-1)/2)**(-gamma/(gamma-1))
    rho_star = P_star / (R * T_star)

    # Speed of sound at throat
    c_star = (gamma * R * T_star)**.5

    # Throat area and diameter
    A_throat = mdot / (rho_star * c_star)
    D_throat = 2 * (A_throat / 3.141592)**.5
    return D_throat

def initialize(ChamberDiaMeters, mdot, NumSpecies, Espace, OF_ratio, p_c_psi, NumElementsConv, NumElementsStraight, contraction_angle_deg=45):
    """
    Initialize engine geometry and state vectors.
    
    Returns:
        prints Throat diameter
        StateVecs: np.ndarray with shape (NumElements, 8 + NumSpecies)
    """
    contraction_angle = np.deg2rad(contraction_angle_deg)

    p_c = p_c_psi*6894.76  #psi to Pa

    T0,R,cp,cv,gamma,MW =  ablative_equilibrium(OF_ratio,p_c_psi)

    # --- Compute throat diameter ---
    ThroatDia = throat_diameter(mdot, p_c_psi, T0, gamma, R)

    print(f'Throat Diameter: {ThroatDia} m')

    # --- Prepare state vector array ---
    state_size = 8 + NumSpecies  # [x, area, Pstag, P, Tstag, T, Mach^2, k, species]

    # --- Converging section ---
    ConvSect = np.zeros((NumElementsConv, state_size))
    lenConv = ((ChamberDiaMeters - ThroatDia) / 2) / np.tan(contraction_angle)
    for i in range(NumElementsConv):
        x = -i / NumElementsConv * lenConv
        radius = ThroatDia/2 - x * np.tan(contraction_angle)
        A = np.pi * radius**2
        ConvSect[i,0] = x
        ConvSect[i,1] = A

    # --- Straight section ---
    StraightSect = np.zeros((NumElementsStraight, state_size))
    for i in range(NumElementsStraight):
        x = -i / NumElementsStraight * Espace - lenConv
        A = np.pi * (ChamberDiaMeters/2)**2
        StraightSect[i,0] = x
        StraightSect[i,1] = A
        if i == NumElementsStraight - 1:  #initalize injector face
             StraightSect[i,2] = p_c
             StraightSect[i,3] = p_c

    # --- Combine sections ---
    StateVecs = np.flipud(np.vstack((ConvSect, StraightSect)))

    return StateVecs

def Reynolds(rho,mdot,A,Dh,mu):
    u = mdot/(rho*A)
    return rho * u * Dh/mu

def fric_term(rough, Dh, Re):
    f = 0.02  # good turbulent initial guess
    if Re < 2300:
        return 64/Re
    else:
        for i in range(20):
                term = rough/(3.7*Dh) + 2.51/(Re*np.sqrt(f))

                # Colebrook equation
                g = 1/np.sqrt(f) + 2*np.log10(term)

                # derivative
                dgdf = (-1/(2*f**1.5)+ 2 * (1/(term * np.log(10))) * (-2.51/(2*Re*f**1.5)))

                #NR
                f = f - g/dgdf

                if f <= 0:
                        f = 1e-6
        return f/Dh  

def dNdx(N, area, heat, gamma, fric, mass, dgammadx):
    den = 1 - N
    
    return N * (
        (-2*(1 + ((gamma-1)/2)*N)/den) * area
        + (1 + gamma*N)/den * heat
        + (gamma*N*(1 + ((gamma-1)/2)*N)/den) * fric
        + (-1 - gamma*N)/den * mass
        - dgammadx/gamma
    )

def dTdx(N, area, heat, gamma, fric, mass, T):
    den = 1 - N
    
    return T * (
        ((gamma-1)*N/den) * area
        + (1 - gamma*N)/den * heat
        + (-(gamma*(gamma-1)*N**2)/(2*den)) * fric
        + ((gamma-1)*N/den) * mass
    )

def dpdx(N, area, heat, gamma, fric, mass, p):
    den = 1 - N
    
    return p * (
        (gamma*N/den) * area
        + (-gamma*N/den) * heat
        + (-(gamma*N*(1 + (gamma-1)*N))/(2*den)) * fric
        + (gamma*N/den) * mass
    )

def drhodx(N, area, heat, gamma, fric, mass, rho):
    den = 1 - N
    
    return rho * (
        (N/den) * area
        + (-1/den) * heat
        + (-(gamma*N)/(2*den)) * fric
        + (1/den) * mass
    )


print(ablative_equilibrium(1.2,250))

