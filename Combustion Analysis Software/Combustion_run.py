#This is the main file that will optimize the chamber, output the best profile, and output the temperature profile


# ------ Run in terminal ------------
#  python -m pip install rocketcea

import numpy as np
from Engine_Generation import EngineContour
from rocketcea.cea_obj import add_new_fuel

# ------- Input constants, these will not be iterated over  -------------
card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)

p_e = 14.7     # Exit Pressure, psi
oxidizer = "LOX"
fuel = "IPA70"
contraction_angle = np.deg2rad(45) #Set the contraction angle of the chamber to the throat
NumElementsStraight = 1000  #Number of elements in the straight section of the chamber, decrease to improve run time
NumElementsConv = 1500 #Number of elements in the converging section of the chamber
L_star = 1     # L Star, m. This and initial value/guess, 1 m typ

# ------- Input values to test over -------------

ChamberDiaRange = [0,4] #Range of acceptible chamber diameters in inches
ChamberLenRange = [0,12] #Range of acceptible chamber lenghts in inches
CombustionPercentage = 0.95
#note, add something that gives mdot of perfectly expanded cea engine so user can go +- of that
mdot_range = [,] #target mass flow rate (kg/s), this will set your thrust
p_c =     # Chamber Pressure psi
r_of =    # OF Ratio, get this value from Optimize OF ratio script. Mass fraction



# --------- Create first guess engine ----------
engine = EngineContour(Thrust, r_of=r_of, p_c=p_c, L=L, p_e=p_e*14.5038,
                 chamberdia=6, Contraction_angle=np.deg2rad(35),
                 L_f=1, digits=10, oxidizerName=oxidizer, fuel_Name=fuel)

engine.size_engine()

# Input chamber diameter, throatdiameter,number of compound species, and element spacing for chamber
# Output empty state vectors [position (x=0 is throat), Cross sect area, Pstag, P, Tstag, T, Mach^2, k (Arhenius), [Vector containing mass fractions]] 
def discretise(ChamberDia, ThroatDia, NumSpecies, Espace):

    state_size = 8 + NumSpecies  # [x, A, Pstag, P, Tstag, T, M2, k, Y...]

    # -------------------
    # Converging section
    # -------------------
    ConvSect = np.zeros((NumElementsConv, state_size))

    lenConv = ((ChamberDia - ThroatDia) / 2) / np.tan(contraction_angle)

    for i in range(NumElementsConv):
        x = -i / NumElementsConv * lenConv
        A = np.pi * ((ThroatDia/2) - (x * np.tan(contraction_angle)))**2

        ConvSect[i, 0] = x
        ConvSect[i, 1] = A
        # rest already zero-initialized

    # -------------------
    # Straight section
    # -------------------
    StraightSect = np.zeros((NumElementsStraight, state_size))

    for i in range(NumElementsStraight):
        x = -i / NumElementsStraight * Espace - lenConv
        A = np.pi * (ChamberDia / 2)**2

        StraightSect[i, 0] = x
        StraightSect[i, 1] = A

    # -------------------
    # Combine
    # -------------------
    return np.vstack((ConvSect, StraightSect))