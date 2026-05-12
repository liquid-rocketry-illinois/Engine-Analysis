#By Zachary Yashar 3/11/26

import numpy as np
import matplotlib.pyplot as plt
from rocketcea.cea_obj import CEA_Obj
from rocketcea.cea_obj import add_new_fuel


# ----------- INPUTS ----------

card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """

add_new_fuel('IPA70', card)

cea = CEA_Obj(oxName='LOX', fuelName='IPA70')

Pc = 350       # chamber pressure, psi
Pa = 14.7      # ambient pressure, psi
MR_range = np.linspace(0.1, 4.0, 1000)  #range of OF ratios to sweep through
MaxChamberTemp = 3000  # Max allowed chamber temp, K



#-------- Sweep/Plot ----------

Isp = []
Eps = []
Tchamb = []

for MR in MR_range:
    eps = cea.get_eps_at_PcOvPe(Pc, MR, PcOvPe=Pc/Pa)
    Eps.append(eps)
    isp = cea.get_Isp(Pc=Pc, MR=MR, eps=eps)
    Isp.append(isp)
    Tchamb.append(cea.get_Temperatures(Pc, MR, eps=eps)[0])

Tchamb_K = np.array(Tchamb) * 5/9  # Convert R -> K
Isp = np.array(Isp)
Eps = np.array(Eps)

# --- Mask the values above max temp ---
Isp_masked = Isp.copy()
Isp_masked[Tchamb_K > MaxChamberTemp] = np.nan  # keep x-axis full, remove points visually

opt_index = np.nanargmax(Isp_masked)
opt_MR = MR_range[opt_index]
opt_Isp = Isp_masked[opt_index]
opt_temp = Tchamb_K[opt_index]

print(f"Optimal OF ratio under {MaxChamberTemp} K:", opt_MR)
print(f"Max Isp under {MaxChamberTemp} K:", opt_Isp)
print(f"Max Isp temp", opt_temp)

# --- Plot ---
fig, axs = plt.subplots(2, 2, figsize=(12, 8))

axs[0, 0].plot(MR_range, Isp)
axs[0, 0].set_xlabel("Mixture Ratio (O/F)")
axs[0, 0].set_ylabel("Isp (s)")
axs[0, 0].set_title("Isp vs Mixture Ratio")

axs[0, 1].plot(MR_range, Eps)
axs[0, 1].set_xlabel("Mixture Ratio (O/F)")
axs[0, 1].set_ylabel("Optimal Expansion ratio Ae/At")
axs[0, 1].set_title("Optimal Expansion Ratio vs Mixture Ratio")

axs[1, 0].plot(MR_range, Tchamb_K)
axs[1, 0].set_xlabel("Mixture Ratio (O/F)")
axs[1, 0].set_ylabel("Temp (K)")
axs[1, 0].set_title("Temp vs Mixture Ratio")

# Bottom-right: Isp under Max Chamber Temp (masked)
axs[1, 1].plot(MR_range, Isp_masked)
axs[1, 1].set_xlabel("Mixture Ratio (O/F)")
axs[1, 1].set_ylabel("Isp (s)")
axs[1, 1].set_title(f"Isp vs Mixture Ratio Under {MaxChamberTemp} K")

plt.tight_layout()
plt.show()