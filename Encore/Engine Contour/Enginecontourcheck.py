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

##Performace functions
def thrust_coeff(gamma, exit_pressure, chamber_pressure, exit_area, throat_area):
     coeff_thrust = np.sqrt((2 * gamma**2) / (gamma - 1) * (2 / (gamma + 1))**((gamma + 1) / (gamma - 1)) * (1 - (exit_pressure / chamber_pressure)**((gamma - 1) / gamma))) + ((exit_pressure / chamber_pressure) - 1) * (exit_area / throat_area)
     return coeff_thrust

##BROKEN CIRCULAR LOGIC
def thrust_isp(gamma, Me_local, exit_pressure, temp_chamber, R_spec, chamber_pressure, m_dot, g0, A_exit):
    T_e = temp_chamber / isentropic_T_ratio(gamma, Me_local) #me_local here is exit mach
    V_exit = Me_local * np.sqrt(gamma * R_spec * T_e)
    Pe_local = chamber_pressure / isentropic_P_ratio(gamma, Me_local) #this exit pressure is pressure of exaust at nozzle exit not ambient pressure
    thrust = m_dot *V_exit +(Pe_local - exit_pressure)*A_exit
    isp = thrust / (m_dot *g0)
    return thrust, isp

##Checking Functions

#choked at throat?
def is_it_choked(gamma, chamber_pressure, exit_pressure):
    crit_P = critical_pressure_ratio(gamma)
    actual_ratio = chamber_pressure/exit_pressure
    if crit_P < actual_ratio:
        print("Pass - Choked")
    else:
        print("Fail - Not Choked")

#Checking Massflow
def choked_mdot(gamma,R_spec, chamber_pressure, area_throat, chamber_temp, m_dot, tol_pct):
    mdot_choked_form = (chamber_pressure*area_throat/np.sqrt(chamber_temp))*np.sqrt(gamma/R_spec) * (2 / (gamma + 1)) ** ((gamma + 1) / (2 * (gamma - 1)))
    if pct_diff(mdot_choked_form, m_dot) < tol_pct:
        print("Pass - Massflows match post throat conditions")
    else:
        print("Fail - Massflows do NOT match post throat conditions")
    return mdot_choked_form

##Other useful func
#tolerance func
def pct_diff(a, b):
    return 100.0 * abs(a - b) / abs(b) if b != 0 else float("nan")


