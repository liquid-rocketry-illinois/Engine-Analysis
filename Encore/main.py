###Running Script
import matplotlib.pyplot as plt

##Useful english to SI conversions
psi_to_pa = 6894.76

##Sizing Params
from Enginecontourfunc import *
m_dot = 2 #kg/s
ofratio = 1.2
exit_pressure = 101325 #Pa = 1atm
chamber_pressure = 3203993 #Pa = 464 psia

CEA = CEA_numbers(chamber_pressure,ofratio,exit_pressure,m_dot)
[eps,chamber_temp,cp,gamma,gamma2,gamma3,ISPU,ISP,exit_mach,Thrust,c_star] = CEA

R_spec = (cp*(gamma-1))/gamma #J/kg K
L_star = 1.2 #m
exit_pressure = 14.7 * psi_to_pa #pa
c_star = 1915
OF = 1.2 #Oxidizer to Fuel ratio by mass

##Regen Geo Params
n_channels=60
# c_star=1900 -- this is already calcuated with c_star func. We cna use CEA FIX THIS
t_BW= 0.0625 * 0.0254 #~1.5mm thick wall
contour_file_name="engine_contour.csv"
fin_width=0.5/1000 #m 
h_c = 0.375 * 0.0254 #m ~9.5mm
M= [0.05, 0.36, 0.29, 0.01, 0.05, 0.24]
T_inf_0=300 #K

##Design Inputs
theta_n_deg = 27 #deg from rao tables
theta_e_deg = 11 #from Rao tables
contraction_ratio = 7 #free design choice, how stubby you want this bitch
conv_half_angle_deg = 45 #deg, wall angle between the start of thraot and entry arc
length_pct = 0.8 #current agreed upon values
cone_half_angle_deg = 15 #deg
Ru_over_Rt = 1.5 #how gently the converign section blends to throat
Rd_over_Rt = 0.382 #curvature post throat, cant realy change this cause Rao said so
stations_bell = 200 #fidelty of bell
station_throat_up = 100 #upward section of throat before proper bell
stations_throat_down = 200 #fidelity downstream of throat

##Other Inputs
tol_pct = 10E-7 #tol
g0 = 9.8 #m/s

##Calc Contour
# from Enginecontourfunc import c_star_func
# c_star = c_star_func(gamma, R_spec, chamber_temp)

from Enginecontourfunc import throat_goat
area_throat, Rt = throat_goat(m_dot, c_star,chamber_pressure)

from Enginecontourfunc import full_engine_contour
x,y,info = full_engine_contour(Rt, eps, theta_n_deg,theta_e_deg, contraction_ratio, L_star, conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt, Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down)

#Plot
from Enginecontourfunc import plot_full_contour
fig = plot_full_contour(x, y, info)
plt.show()

#csv 
from Enginecontourfunc import export_csv
export_csv(x, y, filepath="engine_contour.csv")

#DXF
from Enginecontourfunc import export_dxf_analytic
export_dxf_analytic(info, info["x_chamber_start"], conv_half_angle_deg, theta_n_deg, mirror=False, units="m")

#Check Nozzle Properties
print("CHOKED?")
from Enginecontourcheck import critical_pressure_ratio
crit_rt = critical_pressure_ratio(gamma)
print(f"Critical Pressure Ratio: {crit_rt:.3f}")

from Enginecontourcheck import is_it_choked
is_it_choked(gamma, chamber_pressure, exit_pressure)

#Massflow Check
print("MASSFLOWS MATCH?")
from Enginecontourcheck import choked_mdot
mdot_choked_form = choked_mdot(gamma,R_spec, chamber_pressure, area_throat, chamber_temp, m_dot, tol_pct)

#Engine Performence
from Enginecontourcheck import thrust_isp
isentropic_thurst,isentropic_isp = thrust_isp(gamma, exit_mach, exit_pressure, chamber_temp, R_spec, chamber_pressure, m_dot, g0, eps*area_throat)
print(f"Engine Thrust: {isentropic_thurst}N and ISP: {isentropic_isp} s")

###Heat Transfer Stuff Here
from EncoreHeatTransfer import Engine, run_engine

#Class
Encore = Engine(
    n_channels=n_channels,
    c_star=c_star,
    t_BW=t_BW,
    P0=chamber_pressure,
    T0=chamber_temp,
    contour_file_name="engine_contour.csv",
    fin_width=fin_width,
    h_c=h_c,
    gamma=gamma,
    R=R_spec,
    M=M,
    T_inf_0=T_inf_0,
    OF=OF
)
 
run_engine(Encore)