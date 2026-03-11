#This is the main file that will optimize the chamber, output the best profile, and output the temperature profile


# ------ Run in terminal ------------
#  python -m pip install rocketcea

import numpy as np
from Engine_Generation import EngineContour
from rocketcea.cea_obj import add_new_fuel

# ------- Input guess engine parameters  -------------
card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)

Thrust =  # N
r_of =    # OF Ratio, get this value from Optimize OF ratio script
p_c =     # Chamber Pressure psi
L = 1     # L Star, m. This i
p_e = 14.7     # Exit Pressure, psi
oxidizer = "LOX"
fuel = "IPA70"


# ------- Input values to test over -------------

ChamberDiaRange = [0,4] #Range of acceptible chamber diameters in inches
ChamberLenRange = [0,12] #Range of acceptible chamber lenghts in inches
CombustionPercentage = 0.95
Contraction_angle_range = [15,50]  #Range of contraction angles in degrees


# --------- Create first guess engine ----------
engine = EngineContour(Thrust, r_of=r_of, p_c=p_c, L=L, p_e=p_e*14.5038,
                 chamberdia=6, Contraction_angle=np.deg2rad(35),
                 L_f=1, digits=10, oxidizerName=oxidizer, fuel_Name=fuel)

engine.size_engine()