import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cantera as ct

#Initialize
r_of_list = np.linspace(1, 5, 41)
Pc_list  = np.linspace(300, 550, 21) * 6894.76
Pe = 101325
Pc_csv = []
OF_csv = []
ISP_csv = []
T_csv = []
mdot_csv = []
Ru = ct.gas_constant
thrust_target = 7500

species = ct.Species.list_from_file("/Users/kaishinyao/Documents/GitHub/Engine-Analysis/Engine Parameter Study/sandiego2016.yaml")
gas_eq = ct.Solution(thermo="ideal-gas", kinetics = "none", species = species)

def exitMach(P0, gamma):
    #Perfect Expansion
    P_exit = 101325
    return np.sqrt((2 / (gamma - 1)) * ((P0 / P_exit)**((gamma - 1) / gamma) - 1))

for i in range(len(r_of_list)):
    for j in range(len(Pc_list)):
        r_of = r_of_list[i]
        Pc = Pc_list[j]
        gas_eq.TPY = 298.15, Pc, {"C3H8O":0.7, 'H2O':0.3, "O2":r_of}
        print(gas_eq.Y)
        gas_eq.equilibrate("HP")
        Tc = gas_eq.T
        MW = gas_eq.mean_molecular_weight
        Rsp = Ru/MW
        gamma = gas_eq.cp_mass / gas_eq.cv_mass

        Me = exitMach(Pc, gamma)
        a = np.sqrt(gamma*Rsp*Tc)
        ve = np.sqrt(((Tc * Ru) / MW) *
                     (2 * gamma / (gamma - 1)) *
                     (1 - (Pe / Pc)**((gamma - 1) / gamma))
                     )
        mdot = thrust_target/ve
        Isp = thrust_target/(mdot * 9.81)
        
        Pc_csv.append(Pc)
        OF_csv.append(r_of)
        ISP_csv.append(Isp)
        T_csv.append(Tc)
        mdot_csv.append(mdot)


df1 = pd.DataFrame({
    'Pc': Pc_csv,
    'OF': OF_csv,
    'ISP': ISP_csv
})

df2 = pd.DataFrame({
    'Pc': Pc_csv,
    'OF': OF_csv,
    'Tc': T_csv
})

df3 = pd.DataFrame({
    'Pc': Pc_csv,
    'OF': OF_csv,
    'mdot': mdot_csv
})

df1.to_csv(f'ISPMap{thrust_target/1000}kN.csv', index=False)
df2.to_csv(f'TempMap{thrust_target/1000}kN.csv', index=False)
df3.to_csv(f'mdotMap{thrust_target/1000}kN.csv', index=False)

print(f'Done for {thrust_target/1000}kN!')