####Unused functions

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




# ###Running Script
# import matplotlib.pyplot as plt

# ##Useful english to SI conversions
# psi_to_pa = 6894.76

# ##Sizing Params
# m_dot = 2 #kg/s
# chamber_pressure = 450 * psi_to_pa #Pa
# chamber_temp = 3000 #K
# gamma = 1.1288
# cp = 8.37*1000 #J/kg K 
# R_spec = (cp*(gamma-1))/gamma #J/kg K
# L_star = 1.5 #m
# exit_pressure = 14.7 * psi_to_pa #pa

# ##Design Inputs
# theta_n_deg = 27 #deg from rao tables
# theta_e_deg = 11 #from Rao tables
# contraction_ratio = 7 #free design choice, how stubby you want this bitch
# conv_half_angle_deg = 30 #deg, wall angle between the start of thraot and entry arc
# length_pct = 0.8 #current agreed upon values
# cone_half_angle_deg = 15 #deg
# Ru_over_Rt = 1.5 #how gently the converign section blends to throat
# Rd_over_Rt = 0.382 #curvature post throat, cant realy change this cause Rao said so
# stations_bell = 200 #fidelty of bell
# station_throat_up = 100 #upward section of throat before proper bell
# stations_throat_down = 200 #fidelity downstream of throat

# ##Other Inputs
# tol_pct = 10E-7 #tol
# g0 = 9.8 #m/s

# ##Calc Contour
# from Enginecontourfunc import c_star_func
# c_star = c_star_func(gamma, R_spec, chamber_temp)

# from Enginecontourfunc import throat_goat
# area_throat, Rt = throat_goat(m_dot, c_star,chamber_pressure)

# from Enginecontourfunc import exit_qualities
# exit_mach, eps = exit_qualities(gamma, chamber_pressure, exit_pressure)

# from Enginecontourfunc import full_engine_contour
# x,y,info = full_engine_contour(Rt, eps, theta_n_deg,theta_e_deg, contraction_ratio, L_star, conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt, Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down)

# #Plot
# from Enginecontourfunc import plot_full_contour
# fig = plot_full_contour(x, y, info, savepath="/Users/jackdean/Desktop/VSFolder/Encore/Repo Balls Bum/Engine-Analysis/Encore/Engine Contour/engine_contour.png")
# plt.show()

# #csv 
# from Enginecontourfunc import export_csv
# export_csv(x, y, filepath="engine_contour.csv")

# #DXF
# from Enginecontourfunc import export_dxf_analytic
# export_dxf_analytic(info, info["x_chamber_start"], conv_half_angle_deg, theta_n_deg,filepath="/Users/jackdean/Desktop/VSFolder/Encore/Repo Balls Bum/Engine-Analysis/Encore/Engine Contour/engine_contour.dxf", mirror=False, units="m")

# #Check Nozzle Properties
# print("CHOKED?")
# from Enginecontourcheck import critical_pressure_ratio
# crit_rt = critical_pressure_ratio(gamma)
# print(f"Critical Pressure Ratio: {crit_rt:.3f}")

# from Enginecontourcheck import is_it_choked
# is_it_choked(gamma, chamber_pressure, exit_pressure)

# #Massflow Check
# print("MASSFLOWS MATCH?")
# from Enginecontourcheck import choked_mdot
# mdot_choked_form = choked_mdot(gamma,R_spec, chamber_pressure, area_throat, chamber_temp, m_dot, tol_pct)

# #Engine Performence
# from Enginecontourcheck import thrust_isp
# isentropic_thurst,isentropic_isp = thrust_isp(gamma, exit_mach, exit_pressure, chamber_temp, R_spec, chamber_pressure, m_dot, g0, eps*area_throat)
# print(f"Engine Thrust: {isentropic_thurst}N and ISP: {isentropic_isp} s")

# ###Heat Transfer Stuff Here
