###Cheching Functions
import numpy as np

##Isentropic Relations
def isentropic_T_ratio(gamma, M):
    T0_over_T = 1 + (gamma-1)/2 *M**2
    return T0_over_T

def isentropic_P_ratio(gamma,M):
    P0_over_P = (1+(gamma-1)/2*M**2)**(gamma/(gamma-1))
    return P0_over_P

def isentropic_rho_ratio(gamma,M):
    rho0_over_rho = (1+(gamma-1)/2*M**2)**(1/(gamma-1))
    return rho0_over_rho

def critical_pressure_ratio(gamma):
    p_star_over_p = (2/(gamma+1))**(gamma/(gamma-1))
    return p_star_over_p

#Performace functions
def thrust_coeff(gamma, exit_pressure, chamber_pressure, exit_area, throat_area):
     coeff_thrust = np.sqrt((2 * gamma**2) / (gamma - 1) * (2 / (gamma + 1))**((gamma + 1) / (gamma - 1)) * (1 - (exit_pressure / chamber_pressure)**((gamma - 1) / gamma))) + ((exit_pressure / chamber_pressure) - 1) * (exit_area / throat_area)
     return coeff_thrust

