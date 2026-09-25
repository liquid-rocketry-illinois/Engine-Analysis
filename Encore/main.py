###Running Script
import matplotlib.pyplot as plt
from Enginecontourfunc import *
from contour_parser import *

##Useful english to SI conversions
psi_to_pa = 6894.76
units = "mm"

##Sizing Params
m_dot = 2 #kg/s
eta_c_star = 0.95 #C* efficiency used for throat sizing 
ofratio = 1.2
<<<<<<< HEAD
=======
#ofratio = 1.0
>>>>>>> test/cstar-efficiency
exit_pressure = 101325 #Pa = 1atm
ambient_pressure = 101325 #Pa, sea-level ambient pressure for thrust calc
chamber_pressure = 464*psi_to_pa #Pa
starting_fluid_pressure = 650*psi_to_pa #Pa

CEA = CEA_numbers(chamber_pressure,ofratio,exit_pressure,m_dot)
[eps,chamber_temp,cp,gamma,gamma2,gamma3,ISPU,ISP,exit_mach,Thrust,c_star] = CEA
c_star_adjusted = eta_c_star * c_star
cp = cp*1000 #convert to J/kg K
R_spec = (cp*(gamma-1))/gamma #j/kg K
L_star = 1.2 #m

# Channel FLuid - only used in heat transfer calcs not chamber design. Mdot still controlled 
coolant_fluid = "IPA"

##Regen Geo Params
n_channels= 180
t_BW= 0.0015875 #TRUST
contour_file_name="engine_contour.csv"
fin_width=0.5/1000 #m 
h_c = 0.001#m 
M= [0.05, 0.36, 0.29, 0.01, 0.05, 0.24]
T_inf_0= 300 #K

##Design Inputs
theta_n_deg = 23 #deg from rao tables
theta_e_deg = 13 #from Rao tables
contraction_ratio = 7 #free design choice, how stubby you want this bitch
conv_half_angle_deg = 45 #deg, wall angle between the start of thraot and entry arc
length_pct = 0.8 #current agreed upon values
cone_half_angle_deg = 15 #deg
Ru_over_Rt = 1.5 #how gently the converign section blends to throat
Rd_over_Rt = 0.382 #curvature post throat, cant realy change this cause Rao said so
stations_bell = 100 #fidelty of bell
station_throat_up = 100 #upward section of throat before proper bell
stations_throat_down = 100 #fidelity downstream of throat

##Other Inputs
tol_pct = 10E-7 #tol
g0 = 9.81 #m/s^2, matching CEA_numbers' Isp-to-thrust conversion

##Calc Contour
area_throat, Rt = throat_goat(m_dot, c_star_adjusted,chamber_pressure)

x,y,info = full_engine_contour(Rt, eps, theta_n_deg,theta_e_deg, contraction_ratio, L_star, conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt, Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down)

# Performance: retain ideal CEA vacuum Isp; efficiency adjusts geometry only.
# The ambient pressure correction assumes attached nozzle flow.
area_exit = eps * area_throat
vacuum_isp = ISP
vacuum_thrust = vacuum_isp * m_dot * g0
sea_level_thrust = vacuum_thrust - area_exit * ambient_pressure
sea_level_isp = sea_level_thrust / (m_dot * g0)
print(f"Adjusted C*: {c_star_adjusted:.2f} m/s (efficiency = {eta_c_star:.3f})")
print(f"CEA ideal vacuum thrust: {vacuum_thrust:.2f} N")
print(f"CEA ideal vacuum Isp: {vacuum_isp:.2f} s")
print(f"Sea-level thrust: {sea_level_thrust:.2f} N")
print(f"Sea-level Isp: {sea_level_isp:.2f} s")

#Plot
fig = plot_full_contour(x, y, info)
plt.show()

#csv 
export_csv(x, y, filepath="engine_contour.csv")

#DXF
export_dxf_analytic(info, info["x_chamber_start"], conv_half_angle_deg, theta_n_deg, mirror=False, units="mm")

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
    OF=ofratio,
    coolant = coolant_fluid,
    P_chan_0= starting_fluid_pressure
)
 
run_engine(Encore)

##Crossection Plot
chamber_geo = parse_contour("engine_contour.csv")

# plot_channel_cross_section(chamber_geo, Encore)            # defaults to the throat station
# plt.show()

# plot_channel_cross_section(chamber_geo, Encore, x_station=0.0)     # or slice at a specific x [m]
# plt.show()
# plot_channel_cross_section_unrolled(chamber_geo, Encore)           # flat, dimensioned strip view
# plt.show()