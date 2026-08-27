from pathlib import Path
import cantera as ct
import numpy as np

# --- 1. INPUT PARAMETERS ---
of_ratio = 1.216            # Oxidizer-to-Fuel mass ratio
p_psi = 300                 # Chamber pressure in psi
p_chamber = p_psi * 6894.76 # Convert to Pascals
t_LOX = 90.18               # Storage temp of LOX (K)
t_fuel = 298.15             # Storage temp of IPA/Water (K)

# File setup
base_path = Path(__file__).parent
yaml_file = base_path / "PROCI_alcohols.yaml"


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

# --- 5. COMBUSTION EQUILIBRIUM (The "Kickstart" Fix) ---
# Instead of finding T_inlet_eff (which fails), we jump to a hot state
# and then force the enthalpy to match our liquid reactants.
gas.TPY = 1000.0, p_chamber, mass_fractions # Start hot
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

print(f"--- Ablative Engine Analysis ---")
print(f"O/F Ratio:           {of_ratio:.3f}")
print(f"Chamber Pressure:    {p_psi} psi")
print(f"{'-'*32}")
print(f"Flame Temperature (T0):    {t0:.2f} K")
print(f"Specific Gas Constant (R): {r_spec:.2f} J/kg-K")
print(f"Gamma (Cp/Cv):             {gamma:.4f}")
print(f"Exhaust Mol. Weight:       {mw:.2f} kg/kmol")

def throat_diameter(mdot, p_c, T0, gamma, R):
    """
    Compute throat diameter for choked flow.
    """
    # Critical (choked) temperature and pressure
    T_star = T0 / (1 + (gamma-1)/2)
    P_star = p_c * (1 + (gamma-1)/2)**(-gamma/(gamma-1))
    rho_star = P_star / (R * T_star)

    # Speed of sound at throat
    c_star = (gamma * R * T_star)**.5

    # Throat area and diameter
    A_throat = mdot / (rho_star * c_star)
    D_throat = 2 * (A_throat / np.pi)**.5
    return D_throat

print(throat_diameter(1,p_chamber,t0,gamma,r_spec))