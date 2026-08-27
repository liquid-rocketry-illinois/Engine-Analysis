import cantera as ct
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt


print(ct.gas_constant)
base_path = Path(__file__).parent
yaml_file = base_path / "PROCI_alcohols.yaml"

# 1. Load the mechanism and set initial conditions
gas = ct.Solution(yaml_file)
P_chamber = 250 * 6894.76  # 250 psi to Pascals
T_init = 1000.0            # Initial 'kick' temperature to start kinetics
OF_ratio = 1.216           # Mass of OX / Mass of Fuel
target_completion = 0.95   # 95% combustion target
mdot = 1.5                 # Mass flow rate (kg/s)
D_chamber = 3.0 * 0.0254   # 3 inch chamber diameter to meters
A_chamber = np.pi * (D_chamber**2) / 4

# 2. Define the Fuel Blend (70% IPA, 30% Water by mass)
fuel_blend = 'IC3H7OH:0.7, H2O:0.3'
oxidizer = 'O2:1.0'

# Set the gas state based on O/F ratio
# Total mass = 1 (Fuel) + OF_ratio (OX). 
gas.set_mixture_fraction(1 / (1 + OF_ratio), fuel_blend, oxidizer)
gas.TP = T_init, P_chamber

print(gas.partial_molar_enthalpies / gas.molecular_weights)

of_ratios = np.linspace(0.70,2.00,num=14)
print(of_ratios)