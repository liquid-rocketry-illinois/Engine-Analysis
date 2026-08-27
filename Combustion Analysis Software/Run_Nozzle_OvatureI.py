from rocketcea.cea_obj import CEA_Obj, add_new_fuel
import numpy as np

# --- 1. Engine Geometry & Ambient Pressure ---
Dt, De = 1.5362, 2.39  #keep same units, otherwise dosen't matter
At = np.pi * (Dt/2)**2
Ae = np.pi * (De/2)**2
eps = Ae / At
P_amb = 14.7   # Sea Level

# --- 2. Propellant Setup ---
ox = 'LOX'
card = """
        fuel C3H8O-2propanol C 3 H 8 O 1  wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)
cea = CEA_Obj(oxName=ox, fuelName='IPA70')

# --- 3. Run Analysis ---
test_pressures = np.arange(200,302,step=1)
of_ratios = np.arange(0.8,2,step=0.1)

print(f"{'Pc(psi)':<7} | {'O/F':<4} | {'Tc(K)':<6} | {'Mode':<14} | {'m_dot(kg/s)':<11} | {'Thrust(lbf)':<11} | {'Thrust(kN)'}")
print("-" * 100)

for pc in test_pressures:
    for of in of_ratios:
        # Get Ambient Isp and Flow Mode
        isp_sl, mode = cea.estimate_Ambient_Isp(Pc=pc, MR=of, eps=eps, Pamb=P_amb, frozen=0)
        
        # Characteristic Velocity for mass flow (returns ft/s)
        cstar = cea.get_Cstar(Pc=pc, MR=of)
        
        # Chamber Temperature (Returns Rankine, converted to Kelvin)
        tc_rankine = cea.get_Tcomb(Pc=pc, MR=of)
        tc_kelvin = tc_rankine * (5.0 / 9.0)
        
        # m_dot = (Pc * At * 32.174 (unit conversion lbf to lbm)) / Cstar
        mdot_Im = (pc * At * 32.174) / cstar
        mdot = mdot_Im * 0.453592 # Conversion to kg/s
        
        # Thrust Calculation
        thrust_lbf = isp_sl * mdot_Im
        thrust_kN = thrust_lbf * 0.00444822
        
        if " " in mode:
            print(f"{pc:<7} | {of:<4.1f} | {tc_kelvin:<6.0f} | {mode:<14} | {mdot:<11.3f} | {thrust_lbf:<11.1f} | {thrust_kN:.3f}")
            
print("-" * 100)
print(f"{'Pc(psi)':<7} | {'O/F':<4} | {'Tc(K)':<6} | {'Mode':<14} | {'m_dot(kg/s)':<11} | {'Thrust(lbf)':<11} | {'Thrust(kN)'}")