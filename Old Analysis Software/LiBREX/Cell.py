import numpy as np
import pandas as pd
from solid_solver import *



methane_csv = pd.read_csv('./Propellant_Thermodynamic_Tables/methane_500psia_slimmed.csv')


class Cell:

    #h should be initial enthalpy of coolant
    def __init__(self, Pineapple, Tc_init, enthalpy_0, A_wf, A_wc, A_fc, h, w, b, cell_index):
                #INITIAL COOLANT TEMPERATURE
                #SURFACE AREAS OF DIFFERENT SECTIONS
                #h = fin & channel cross sectional height
                #w = fin width
                #b = channel width

        print("Beginning Cell Analysis")

        self.T_coolant = Tc_init
        self.A_wf = A_wf  #Area 0f wall-fin
        self.A_wc = A_wc  #Area of wall-channel
        self.A_fc = A_fc  #Area of fin-channel

        self.T_w, self.T_f, delta_enthalpy = solid_solving(Pineapple, Tc_init, A_fc, A_wf, A_wc, h , w, b, cell_index)

        self.enthalpy = enthalpy_0 + delta_enthalpy

        self.T_coolant = self.find_temp(self.enthalpy) #FIND COOLANT TEMPERATURE FROM ENTHALPY AND LOOKUP TABLE OR WHATEVERS APPROPRIATE

    def find_temp(self, enthalpy):

        pos_diff = methane_csv[((methane_csv['Enthalpy (kJ/kg)'] - enthalpy) >= 0)]
        neg_diff = methane_csv[((methane_csv['Enthalpy (kJ/kg)'] - enthalpy) < 0)]

        x = (enthalpy - neg_diff['Enthalpy (kJ/kg)'].iloc[-1])/(pos_diff['Enthalpy (kJ/kg)'].iloc[0] - neg_diff['Enthalpy (kJ/kg)'].iloc[-1])

        temp = neg_diff['Temperature (K)'].iloc[-1] + x * (pos_diff['Temperature (K)'].iloc[0] - neg_diff['Temperature (K)'].iloc[-1])

        return temp
    
    @staticmethod
    def isolate_temp(cell_list):

        T_list = []
        for key in cell_list:
            T_list.append(cell_list[key].T_coolant)

        return T_list


    @staticmethod
    def plot(Tc_list, x_contour, y_contour):
                
        fig, ax1 = plt.subplots()


        ax1.plot(x_contour, y_contour, 'black', linewidth=2.5)
        ax1.axis("equal")
        ax1.set_xlabel('Axial Position')  # Replace with your X-axis label
        ax1.set_ylabel('Engine Contour', color='black')  # Replace with your Y-axis label
        ax1.set_aspect('equal', adjustable='box')
        ax1.tick_params('y', colors='black')
        ax1.grid(linestyle=':')
        ax1.axvline(0, color='black', linestyle=':', linewidth=1.25, label="Nozzle Throat")
        ax1.axhline(0, color='black', linestyle='-.', linewidth=1.25, label="Axis of Rotation")

        ax2 = ax1.twinx()
        ax2.plot(x_contour, Tc_list, 'r-')  # Plotting the Mach Number set of Y-values in red
        ax2.set_ylabel('Coolant Temperature', color='red', )
        ax2.tick_params('y', colors='r')
        ax2.grid(linestyle=':')
        
        return plt
