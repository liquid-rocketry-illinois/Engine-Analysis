import numpy as np
import sympy as sp
import csv
import matplotlib.pyplot as plt
t = sp.symbols("t")

# ---------------- INPUT VALUES HERE IN INCHES AND DEG ------------------ #
# ----------RETURNS CSV FILE OF CONTOUR AND SURFACE AREAS --------------- #
D_c = 4.0                                   #chamber diameter
L_c = 5.0                                   #chamber length
R_1 = 1.0                                   #radius of first curve
R_2 = 1.0                                   #radius of curve into throat
R_3 = 0.5                                   #radius of curve out of throat 
D_t = 1.0                                   #diameter throat
L_n = 4.0                                   #length of nozzle
D_n = 4.0                                   #diameter nozzle
theta_c = np.radians(40)                    #angle of the diagonal line
theta_bez1 = np.radians(30.0)               #start angle of bezier
theta_bez2 = np.radians(8.0)                #end angle of bezier


# ---------------- CHANNEL CONTROL VARIABLES HERE IN INCHES AND DEG ------------------ #
n_channels = 10                             #adust to control number of channels
wall_thickness = .5                         #adjust to control wall thickness (t)
fin_thickness = .3                          #adjust to control fin length (h)
fin_ratio = 0.3                             #adjust to control ratio of fin thickness to total channel + fin thickness



n_cells = 100                               
file_name = "Contours/engine_contour_test6.csv"

#calculated variables
R_c = D_c / 2
R_t = D_t / 2
R_n = D_n / 2
increment = (L_c + L_n) / n_cells           

theta_slice = np.radians(360 / n_channels) 
theta_fin = theta_slice * fin_ratio         #in radians
#all points on piecewise curve
points = [(-L_c, R_c), 
          (-(1 / np.tan(theta_c)) * ((R_c + R_1 * (np.cos(theta_c) - 1)) - (R_t + R_2 * (1 - np.cos(theta_c))))
            - R_1 * np.sin(theta_c) - R_2 * np.sin(theta_c), R_c), 
          (-(1 / np.tan(theta_c)) * ((R_c + R_1 * (np.cos(theta_c) - 1)) - (R_t + R_2 * (1 - np.cos(theta_c))))
            -R_2 * np.sin(theta_c), R_c + R_1 * (np.cos(theta_c) - 1)), 
          (-R_2 * np.sin(theta_c), R_t + R_2 * (1 - np.cos(theta_c))), 
          (0, R_t), 
          (R_3 * np.sin(theta_bez1), R_t + R_3 * (1 - np.cos(theta_bez1))),
          (L_n, R_n),]

# determines P2 for the bezier curve
m_bez_top = (np.tan((np.pi/2) - theta_bez1))
m_bez_bot = (np.tan((np.pi/2) - theta_bez2))
b_top = points[5][0] - m_bez_top * (points[5][1])
b_bot = L_n - m_bez_bot*R_n
y_intersection = ((b_top*m_bez_bot) - (b_bot*m_bez_top)) / (m_bez_bot - m_bez_top)
x_intersection = (y_intersection - b_bot) / m_bez_bot

# the chamber as a function of x and y for each section
def wall_y(x):
    if points[0][0] <= x and x <= points[1][0]:                             #flat part of chamber
        return R_c
    
    if points[1][0] < x and x <= points[2][0]:                              #curve out of flat section
        return np.sqrt(R_1**2 - (x - points[1][0])**2) + (points[0][1] - R_1)
    
    if points[2][0] < x and x <= points[3][0]:                              #straight section down to throat
        return points[3][1] + (points[3][0] - x) * np.tan(theta_c)
    
    if points[3][0] < x and x <= points[4][0]:                              #curve into throat
        return -np.sqrt(R_2**2 - x**2) + points[4][1] + R_2
    
    if points[4][0] < x and x <= points[5][0]:                              #curve out of throat
        return -np.sqrt(R_3**2-x**2) + points[4][1] + R_3
    
    if points[5][0] < x and x <= points[6][0]:                              #nozzle
        toSolve = (points[5][0] - x) + (2 * y_intersection - 2 * points[5][0]) * t + (points[5][0] - 2 * y_intersection + L_n) * (t ** 2)
        ans = sp.solve(toSolve, t)[0]
        return ((1 - ans) ** 2) * (points[5][1]) + 2 * (1 - ans) * x_intersection * ans + (ans ** 2)*R_n
    

# make list of contour points and surface areas
csv_rows = [["cell_n ", "x ", "y ", "inner wall SA ", "wall to fin SA ", "wall to channel SA ", "fin to channel SA ", "fin width ", "channel width ", "channel height "]] 

for i in enumerate(np.linspace(-L_c, L_n - increment, n_cells)):
    index = i[0]
    x = i[1]
    y = wall_y(x)
    x2 = x + increment           
    y2 = wall_y(x2)              
    wall = 2 * np.pi * ((y + y2) / 2) * np.abs(x2 - x) * (1 / n_channels)
    wall_fin = 2 * np.pi * (((y + y2) / 2) + wall_thickness) * np.abs(x2 - x) * (theta_fin / 360)
    wall_channel = 2 * np.pi * (((y + y2) / 2) + wall_thickness) * np.abs(x2 - x) * ((theta_slice - theta_fin) / 360)
    fin_channel = fin_thickness * np.abs(x2 - x)


    #THESE FIND CHANNEL WIDTH AND HEIGHTS and FIN WIDTH, PLEASE DOUBLE CHECK
    fin_width = 2 * np.pi * (((y + y2) / 2) + wall_thickness)
    channel_width = 2 * np.pi * (((y + y2) / 2) + wall_thickness) * np.abs(x2 - x) * ((theta_slice - theta_fin) / 360)
    channel_height = fin_thickness


    csv_rows.append([index,x,y,wall,wall_fin,wall_channel,fin_channel,fin_width,channel_width,channel_height]) #

#create csv
with open(file_name, "w", newline='') as file:
   csv.writer(file).writerows(csv_rows)

