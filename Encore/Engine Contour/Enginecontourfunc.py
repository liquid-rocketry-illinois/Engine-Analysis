##Libraries
import numpy as np
import matplotlib.pyplot as plt
import ezdxf

###Functions

##Converging Section Arc
def conv_arc(Rc, Tx, Ty, conv_half_angle_deg, stations):

    ##slope calc
    conv_half_angle_rad = np.radians(conv_half_angle_deg) #convertign to radians
    m2 = -np.tan(conv_half_angle_rad) #slope required at point T

    ##Radius of arc (converging cause that the whole point of the func)
    R = (Rc - Ty)/(1 - np.cos(conv_half_angle_rad)) #radius of arc

    ##Drop distance
    k = Ty - Rc + R #drop distance

    ##Arc Center
    x1 = Tx +m2 + k

    ##Circle Center
    ox, oy = x1, Rc - R

    ##Drawing
    ang1 = np.radians(90) #angle of point T
    ang2 = np.radians(90 - conv_half_angle_deg) #angle of point
    ang= np.linspace(ang1, ang2, stations) #angle array with fidelity
    x = ox + R * np.cos(ang) #x array
    y = oy + R * np.sin(ang) #y array

    return x,y,dict(R=R,x1=x1)

##Chmaber plus arc geometry
def chamber_geometry(Rt, contraction_ratio, L_star, Tx, Ty, conv_half_angle_deg, stations);

    ##Radius of Chamber
    Rc = Rt * np.sqrt(contraction_ratio) #radius of chamber as function of throat radius and contraction ratio

    #Grabbing upstream converging arc
    x_arx, y_arc, arc_info = conv_arc(Rc, Rt, Tx, Ty, conv_half_angle_deg, stations)
    x1 = arc_info['x1']

    #Volume of chamber
    trapz = getattr(np, "trapezoid", None) or np.trapz
    Vol_chamber = trapz(np.pi * y_arc**2, x_arx) #volume
    Vol_chamber = abs(Vol_chamber) #always pos

    ##Vol as func of L_star
    At = np.pi * Rt**2 #throat area
    V_total = L_star * At #total volume of CHAMBER ONLY

    ##Length chamber plus converging arc
    Ac = np.pi *Rc**2
    L_c = (V_total - Vol_chamber)/Ac #length of chamber including conv arc

    ##Errors
    if L_c <= 0:
        raise ValueError("L_star is too small for the given geometry. Increase L_star or adjust other parameters.")

    return dict(Rc = Rc, L_c = L_c, x_arx = x_arx, y_arc = y_arc, x1 = x1, R_conv = arc_info['R'], Vol_chamber = Vol_chamber, V_total = V_total)

# ##Bell
def rao_bell(Rt, eps, theta_n_deg, theta_e_deg, length_pct, Ru_over_Rt, Rd_over_Rt, conv_half_angle_deg, cone_half_angle_deg, station_throat_up, stations_throat_down, stations_bell):

    #conver shit to radians
    theta_n = np.radians(theta_n_deg)
    theta_e = np.radians(theta_e_deg)
    alpha = np.radians(conv_half_angle_deg)
    conv_angle = np.radians(cone_half_angle_deg)

    #Exit Radius
    Re = Rt * np.sqrt(eps)
    Ru = Ru_over_Rt * Rt
    Rd = Rd_over_Rt * Rt

    ##Upstream Throat
    ang_up_start = -(np.pi / 2 + conv_angle) #Start angle
    ang_up_end = -np.pi / 2 #End angle
    ang_up = np.linspace(ang_up_start, ang_up_end, station_throat_up) # array of angles
    x_up = Ru * np.cos(ang_up) #x array
    y_up = Ru * np.sin(ang_up) +Ru +Rt #y array

    Tx, Ty = x_up[0], y_up[0] #Point where arc is handed off to the cone

    ##Bell
    ang_down_start = -np.pi/2 #Start angle
    ang_down_end = theta_n - np.pi/2 #End angle
    ang_down = np.linspace(ang_down_start, ang_down_end, stations_throat_down) # array of angles
    x_down = Rd * np.cos(ang_down) #x array
    y_down = Rd * np.sin(ang_down) +Rd +Rt #y array

    Nx, Ny = x_down[-1], y_down[-1] #start of the BELLLLL

    x_throat = np.concatenate([x_up, x_down[1:]]) #get rid of duplicate point
    y_throat = np.concatenate([y_up, y_down[1:]]) #get rid of duplicate point

    #Quadratic Bezier Cruve
    L = length_pct * (Rt * (np.sqrt(eps) -1))/np.tan(alpha) #length of bell
    Ex, Ey = L, Re #end of bell

    #Control Point
    m1, m2 = np.tan(theta_n), np.tan(theta_e) #slopes
    C1 = Ny-m1*Nx
    C2 = Ey - m2*Ex
    Qx = (C2 - C1)/(m1 - m2)
    Qy = m1 * Qx +C1

    #calulating Bezier curve
    t= np.linspace(0,1, stations_bell)
    x_bell = (1-t)**2 *Nx+2*t*(1-t) *Qx+t**2*Ex
    y_bell = (1-t)**2 *Ny+2*t*(1-t) *Qy+t**2*Ey

    #drop duplicate points
    x = np.concatenate([x_throat, x_bell[1:]]) #get rid of duplicate point
    y = np.concatenate([y_throat, y_bell[1:]]) #get rid of duplicate point

    info = dict(Ru = Ru, Rd = Rd, Re = Re, Nx = Nx, Ny = Ny, Ex = Ex, Ey = Ey, Qx = Qx, Qy = Qy)  
    return x, y, info

##Engine Contour
def full_engine_contour(Rt, eps, theta_n_deg,theta_e_deg, contraction_ratio, L_star, conv_half_angle_deg, length_pct, cone_half_angle_deg, Ru_over_Rt, Rd_over_Rt, stations_bell, station_throat_up, stations_throat_down):

    #draw the bell
    x_bell_part, y_bell_part, bell_info = rao_bell(Rt, eps, theta_n_deg, theta_e_deg, length_pct, Ru_over_Rt, Rd_over_Rt, conv_half_angle_deg, cone_half_angle_deg, station_throat_up, stations_throat_down, stations_bell)

    Tx, Ty = bell_info["T"]

    #chamber geomtery
    chamber = chamber_geometry(Rt, contraction_ratio, L_star, Tx, Ty, conv_half_angle_deg, stations_bell)
    Rc, L_c = chamber["Rc"], chamber["L_c"]
    x_arc, y_arc, x1 = chamber["x_arc"], chamber["y_arc"], chamber["x1"]

    #Chamber straight
    x_chamber_start = x1-L_c
    x_chamber = np.linspace(x_chamber_start, x1, stations_throat_down)
    y_chamber = np.full_like(x_chamber, Rc)

    x = np.concatenate([x_chamber, x_arc[1:], x_bell_part])
    y = np.concatenate([y_chamber, y_arc[1:], y_bell_part])

    info = dict(chamber, **bell_info, x_chamber_star=x_chamber_start, total_length= bell_info["E"][0]-x_chamber_start )

    return x,y,info






    
