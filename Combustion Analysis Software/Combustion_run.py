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
NumElementsStraight = 10  #Number of elements in the straight section of the chamber, decrease to improve run time
NumElementsConv = 15 #Number of elements in the converging section of the chamber
L_star = 1     # L Star, m. This and initial value/guess, 1 m typ

# ------- Input values to test over -------------

ChamberDiaRange = [0,4] #Range of acceptible chamber diameters in inches
ChamberLenRange = [0,12] #Range of acceptible chamber lenghts in inches
CombustionPercentage = 0.95
#note, add something that gives mdot of perfectly expanded cea engine so user can go +- of that
mdot_range = [0,3] #target mass flow rate (kg/s), this will set your thrust
p_c = 250     # Chamber Pressure psi
r_of = 1.216   # OF Ratio, get this value from Optimize OF ratio script. Mass fraction




# Input chamber diameter, throatdiameter,number of compound species, and element spacing for chamber
# Output empty state vectors [position (x=0 is throat), Cross sect area, Pstag, P, Tstag, T, Mach^2, k (Arhenius), [Vector containing mass fractions]] 
def discretise(ChamberDia, ThroatDia, NumSpecies, Espace):

    state_size = 8 + NumSpecies

    # Converging section
    ConvSect = np.zeros((NumElementsConv, state_size))

    lenConv = ((ChamberDia - ThroatDia) / 2) / np.tan(contraction_angle)

    for i in range(NumElementsConv):
        x = -i / NumElementsConv * lenConv
        A = np.pi * ((ThroatDia/2) - (x * np.tan(contraction_angle)))**2

        ConvSect[i, 0] = x
        ConvSect[i, 1] = A

    # Straight section
    StraightSect = np.zeros((NumElementsStraight, state_size))

    for i in range(NumElementsStraight):
        x = -i / NumElementsStraight * Espace - lenConv
        A = np.pi * (ChamberDia / 2)**2

        StraightSect[i, 0] = x
        StraightSect[i, 1] = A

    # Combine
    return np.flipud(np.vstack((ConvSect, StraightSect)))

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



# area = dAdx / A, heat = dQdx / hT, fric = f / Dh (output fric_term), mass = dWdx / W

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

#run through the engine, starting at the injector face to populate the first guess of state vectors, assume equliribum
#input initialized state vectors
def run_frozen(StateVecs):
    #-----------------
    # code for equliribum
    #-----------------
    Tstag = 3000
    for i in StateVecs:
        pass




    pass

