###Running Script
import os
import matplotlib.pyplot as plt
from Enginecontourfunc import *
from contour_parser import *
from EncoreHeatTransfer import Engine, run_engine
import channel_dims
import stress_analysis
from film_holes import size_coolant_holes, print_hole_table

here = os.path.dirname(os.path.abspath(__file__))

##Useful english to SI conversions
psi_to_pa = 6894.76
in_to_m = 0.0254
units = "mm" #for dxf only

##Sizing Params
m_dot = 2 #kg/s
ofratio = 1
eta_c_star = 0.90 #C* efficiency used for throat sizing
exit_pressure = 101325 #Pa = 1atm
ambient_pressure = 101325 #Pa = 1atm
chamber_pressure = 150*psi_to_pa #Pa

#calced CEA params
CEA = CEA_numbers(chamber_pressure,ofratio,exit_pressure,m_dot)
[eps,chamber_temp,cp,gamma,gamma2,gamma3,ISPU,ISP,exit_mach,Thrust,c_star,MW_chamber,Y_chamber] = CEA
c_star_adjusted = eta_c_star * c_star
cp = cp*1000 #convert to J/kg K
R_spec = 8314.46/MW_chamber #j/kg K
L_star = 1.0 #m changed from 1.2

# Channel FLuid - NO LONGER USED
coolant_fluid = "IPA70"

##Regen Geo Params
n_channels= 150
contour_file_name="engine_contour.csv"

t_closure = 0.25 * 0.0254 # in m

# Wall thickness, fin width and channel height vary along the engine (all in m): constant along the
# chamber barrel, linear down to the throat value where the wall starts to converge, then linear
# out to the exit value. Channel width is NOT an input - it is derived from the circumference:
# n_channels*(a + fin_width) = 2*pi*(r + t_BW). See channel_dimensions.py
min_wall_thickness = 0.4/1000 #m - hard floor, an error is raised if t_BW goes below it anywhere - got rid of this 
channel_zone_values = {
    #               chamber   throat    exit
    "t_BW":      {"chamber": 0.4/1000, "throat": 0.4/1000, "exit": 0.55/1000},
    "fin_width": {"chamber": 0.8/1000, "throat": 0.4/1000, "exit": 0.60/1000}, #min per DFM
    "h_c":       {"chamber": 0.85/1000, "throat": 0.4/1000, "exit": 0.4/1000},
}
channel_csv_dir = os.path.join(here, "channel_csvs")
M = Y_chamber
T_inf_0= 300 #K
inj_stiffness = 0.20 #injector stiffness

##Axial conduction solver inputs (see axial_conduction.py) -> Is this even used anymore ???
#axial_conduction = True #True: solve with axial conduction in the wall, False: axially insulated baseline only
axial_max_iter = 100 #max iterations of the axial conduction fixed point iteration
axial_tol = 1e-8 #convergence tolerance, applied to BOTH residual norms: r1 [W] (wall node energy balance) and r2 [K] (coolant march)

#Film Cooling Inputs - Only analyize the channel with a film cooling hole


#Film Cooling Inputs - coolant bled out of each channel through holes

hole_Cd = 0.65          # sharp-edged orifice discharge coefficient
holes_per_channel = 1     # identical holes per channel at each x                      

from film_heat_transfer import FilmRow, FilmParams, rows_to_mdot_drops
film_rows = [
    FilmRow(x=-0.01, mdot_hole=0.12e-3, n_holes=n_channels//2),  
    FilmRow(x=0.0, mdot_hole=0.12e-3, n_holes=n_channels//2),   # row 3: even channels
    FilmRow(x=0.01, mdot_hole=0.12e-3, n_holes=n_channels//2)
]
film_params = FilmParams(entrain_eff=0.6)
mdot_drops = rows_to_mdot_drops(film_rows, n_channels)

##Design Inputs
theta_n_deg = 23 #deg from rao tables
theta_e_deg = 13 #from Rao tables
contraction_ratio = 5 #free design choice, how stubby you want this bitch
conv_half_angle_deg = 35 #deg, wall angle between the start of thraot and entry arc
length_pct = 0.8 #current agreed upon values
cone_half_angle_deg = 15 #deg
Ru_over_Rt = 1.5 #how gently the converign section blends to throat
Rd_over_Rt = 0.382 #curvature post throat, cant realy change this cause Rao said so
stations_bell = 100 #fidelty of bell
station_throat_up = 100 #upward section of throat before proper bell
stations_throat_down = 100 #fidelity downstream of throat

##Other Inputs
tol_pct = 10E-7 #tol
g0 = 9.81 #m/s

##Calc Contour
area_throat, Rt = throat_goat(m_dot, c_star_adjusted, chamber_pressure)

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

#Plot Contour
fig = plot_full_contour(x, y, info)
plt.show()

#csv
export_csv(x, y, filepath="engine_contour.csv")

#DXF
# -----------------------------------------------------------------------------
# Contour Export & Channel Dimension Generation
# -----------------------------------------------------------------------------
contour_path = os.path.join(here, "engine_contour.csv")
export_csv(x, y, filepath=contour_path)

export_dxf_analytic(info, info["x_chamber_start"], conv_half_angle_deg, theta_n_deg, mirror=False, units="mm")

# Regenerate channel CSVs explicitly on the fresh contour file path
channel_dims.generate(
    contour_path, 
    n_channels=n_channels, 
    zone_values_m=channel_zone_values,
    min_wall_m=min_wall_thickness, 
    out_dir=channel_csv_dir, 
    plot=True
)
plt.show()

# -----------------------------------------------------------------------------
# Heat Transfer Solver Initialization
# -----------------------------------------------------------------------------
Encore = Engine(
    n_channels=n_channels,
    c_star=c_star,
    t_BW=os.path.join(channel_csv_dir, "t_BW.csv"),
    P0=chamber_pressure,
    T0=chamber_temp,
    contour_file_name="engine_contour.csv",
    fin_width=os.path.join(channel_csv_dir, "fin_width.csv"),
    h_c=os.path.join(channel_csv_dir, "channel_height.csv"),
    gamma=gamma,
    R=R_spec,
    M=M,
    T_inf_0=T_inf_0,
    OF=ofratio,
    coolant=coolant_fluid,
    mdot_true=m_dot, 
    inj_stiffness=inj_stiffness,
    min_wall_thickness=min_wall_thickness,
    mdot_drops=mdot_drops,
    film_rows=film_rows,
    film_params=film_params,
    
    # Mode Configuration:
    axial_conduction=False,   # Must be False when transient=True
    transient=False,           # Enables transient solver sweep
    n_nodes=30,
    dt_fine=0.005, 
    dt_coarse=0.02,
    
    axial_max_iter=axial_max_iter,
    axial_tol=axial_tol
)

if __name__ == "__main__":
    run_engine(Encore)

    mdot_cool_in = m_dot / (ofratio + 1)               # all fuel goes through the channels
    mdot_bled = sum(r.mdot_row for r in film_rows)      # total out of every hole in every row
    mdot_cool_exit = mdot_cool_in - mdot_bled
    print(f"Total coolant at channel exit (all {n_channels} channels): {mdot_cool_exit:.4f} kg/s "
          f"(inlet {mdot_cool_in:.4f} kg/s, bled {mdot_bled:.4f} kg/s)")

    hot, cold = stress_analysis.run_stress(n_channels=n_channels, t_closure=t_closure, show=True)



##Crossection Plot
# chamber_geo = parse_contour("engine_contour.csv")

# plot_channel_cross_section(chamber_geo, Encore)            # defaults to the throat station
# plt.show()

# plot_channel_cross_section(chamber_geo, Encore, x_station=0.0)     # or slice at a specific x [m]
# plt.show()
# plot_channel_cross_section_unrolled(chamber_geo, Encore)           # flat, dimensioned strip view
# plt.show()