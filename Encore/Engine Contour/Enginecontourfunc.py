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

    ##
    if L_c <= 0:
        raise ValueError("L_star is too small for the given geometry. Increase L_star or adjust other parameters.")

    return dict(Rc = Rc, L_c = L_c, x_arx = x_arx, y_arc = y_arc, x1 = x1, R_conv = arc_info['R'], Vol_chamber = Vol_chamber, V_total = V_total)

# ##Bell
# def rao_bell():
