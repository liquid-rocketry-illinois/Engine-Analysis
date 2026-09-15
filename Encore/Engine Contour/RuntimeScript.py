###Running Script

##Knowns
Rt = 0.382 #radius of throat downstream of M=1 part
eps =  #expansion ratio
theta_n_deg = 27 #deg from rao tables
theta_e_deg = 11 #from Rao tables
contraction_ratio = 9 #contraction ratio
L_star = 1 #m
conv_half_angle_deg = 30 #deg, wall angle between the start of thraot and entry arc
length_pct = 
cone_half_angle_deg = 15 #deg
Ru_over_Rt = 
Rd_over_Rt = 
stations_bell = 200 #fidelty of bell
station_throat_up = 100 #upward section of throat before proper bell
stations_throat_down = 200 #fidelity downstream of throat

#Calc
from Enginecontourfunc import full_engine_contour
x,y,info = full_engine_contour(Rt, eps, theta_n_deg,theta_e_deg, contraction_ratio, L_star, conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt, Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down)

#Plot
from Enginecontourfunc import plot_full_contour
fig = plot_full_contour(x, y, info, savepath="engine_contour.png")