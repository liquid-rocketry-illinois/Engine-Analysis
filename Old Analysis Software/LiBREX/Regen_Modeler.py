import pandas as pandas
import Geometry as geo
from EngineHF import *
from solid_solver import *
from Cell import *


#   GEOMETRY   MUST ALLOW FOR VARIATION OF:

Pineapple = TCA("engine_contour_test6.csv", 1.168, 18.418/1000, 4.0142*1000, 3134.37, 4136800)

print('Pineapple Grown')

cells = 100

#defining surface area, should be passed thorugh in master   | FIGURE OUT INTEGRATION
geo_df = pandas.read_csv("./Contours/" + "engine_contour_test6")
geo = geo_df.to_numpy()
geo = geo.T

channel_height = geo[9]
channel_width = geo[8]
fin_width = geo[7]
A_fc_list = geo[6] #cross sectional surface area of the fin-channel
A_wc_list = geo[5] #cross sectional surface area of the wall-regen channel
A_wf_list = geo[4] #cross sectional surface area of wall-fin 


Tc_init = 50 #initial coolant temperature (*K)
enthalpy_0 = 50 #specific enthalpy of coolant

cell_cross_sections = {} #dictionary where key = cell #, value = cell

cell_cross_sections[0] = Cell(Pineapple, Tc_init, enthalpy_0,  A_wf_list[0], A_wc_list[0], A_fc_list[0], channel_height[0], fin_width[0], channel_width[0], 0)
for i in range(1, cells):

    T_c = cell_cross_sections[i-1].T_coolant
    enthalpy_0 = cell_cross_sections[i-1].enthalpy
    cell_cross_sections[i] = Cell(Cell(Pineapple, T_c, enthalpy_0, A_wf_list[i], A_wc_list[i], A_fc_list[i], channel_height[i], fin_width[i], channel_width[i], i))


Tc_list = Cell.isolate_temp(cell_cross_sections)
x_contour = Pineapple.x_list
y_contour = Pineapple.y_list

Cell.plot(Tc_list, x_contour, y_contour)
plt.show()
#STILL NEED TO 
    #in Cell.py
        #CALCULATE NEW COOLANT TEMPERATURE BASED ON ENTHALPY VALUE (Pranet Will do)
        #it would also be nice if there was a function that plotted the coolant temperature values along the contour, but not needed
    #in solid_solver.py
        #make the get_Bartz function (line 120) work
            #Pineapple object already passed into the function, but I'm not sure what to put in for mach or A_ratio
    
    #once these are completed, start testing code
    #hope it works