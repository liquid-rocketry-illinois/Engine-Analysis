import numpy as np

"""
The purpose of this script is to get our geometric quantities associated with the regen channels as a function of x (as they change in size along the engine contour)

INPUTS
----------
A, x            : equal-length sequences - area [m^2] at each axial station [m]
n_channels      : the total number of channels (radially)
wall_th         : Thickness of the bottom wall (from hot gas to coolant) [m]
h_c             : channel height [m]
min_fin_width   : the minimum fin width - should be found from DFM for 3D printing [m]

OUTPUTS
-------
As functions of x:
w_c     : channel width
P_fin   : fin perimeter for h_fin calculations
L_fin   : fin length
Ac_fin  : fin cross-sectional area

ASSUMPTIONS
-----------
Channels modeled as rectangular
n_channels remains constant over x
Bottom wall thickness remains constant over x
"""

def calculate_geometry(A, x, n_channels, wall_th, h_c, min_fin_width):
    dx = x[1] - x[0]
    A_star = min(A)


    
    return w_c, P_fin, L_fin, Ac_fin

if __name__ == "__main__":
    # example: 5:1 contraction to a 4:1 expansion, hot gas
    x = [00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40]
    A = [50e-4, 30e-4, 15e-4, 11e-4, 10e-4, 12e-4, 18e-4, 28e-4, 40e-4]
 
    n_channels = 20
    wall_th = 0.0025        # m
    h_c = 0.002             # m
    min_fin_width = 0.0002  # m
 
    w_c, P_fin, L_fin, Ac_fin = calculate_geometry(A, x, n_channels, wall_th, h_c, min_fin_width)