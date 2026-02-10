# Hi Can, please add some documentation! -- Pranet
# I Can and will - Can\

#----------------Read Me-------------------   
#please open this folder under 'LiBREX' directory
#please create an TCA instance with a computer with memory > 16GB

import numpy as np
from scipy.optimize import newton
import matplotlib
import matplotlib.pyplot as plt
import csv
import tempfile
import pandas as pd

matplotlib.rcParams['font.style'] = 'italic'

R_U = 8.314     #Universal Gas Constant R


def in2m(inches):
    return inches / 39.37

class TCA:
    def __init__(self, contour, gamma, mm, c_p, t_stag, p_stag):

        self.CONTOUR =  "./Contours/" + contour

        closest_value = None
        value_next_to_closest = None
        min_distance = float('inf')  # Initialize with infinity
        
        with open(self.CONTOUR, mode='r') as csv_file:
            csv_reader = csv.reader(csv_file)
            
            for row in csv_reader:
                try:
                    # Convert the first column to float and calculate distance from 0
                    current_value = float(row[0])
                    distance = abs(current_value - 0)
                    
                    # Update the closest value if the current distance is smaller
                    if distance < min_distance:
                        min_distance = distance
                        closest_value = current_value
                        value_next_to_closest = float(row[1]) if len(row) > 1 else None
                except ValueError:
                    # Skip rows where conversion to float fails
                    continue

        self.D_THROAT = in2m(2*value_next_to_closest)

        self.GAMMA = gamma      #Specific Heat Ratio of the Engine Combustion Gas, CEA
        self.M = mm             #Molar Mass of the Engine Combustion Gas, CEA (kg/mol)
        C_P = c_p               #Specific Heat at Constant Pressure, CEA (J/(kg K))
        self.R = R_U / self.M   #Gas Constant R of the Engine Combustion Gas (J/(kg K))
        C_V = C_P - self.R      #Specific Heat at Constant Volume (J/(kg K))
        
        self.T_STAG = t_stag    #Stagnation Temperature of the Engine Combustion Gas, CEA-Temperature at Mach=0 (K)
        self.P_STAG = p_stag    #Stagnation Pressure of the Engine Combustion Gas, CEA-Pressure at Mach=0 (Pa)
        
        #actual values needed
        R_2 = 1                 #upper radius of throat curve
        R_3 = 1                 #lower radius of throat curve
        D_t = 5                 #diameter of throat
        mu = 0.001                 #viscosity of gases
        p_c = 500                 #chamber pressure, N/m^2
        C_star = 20              #characteristic velocity, m/s
        G = 9.81                #gravity, m/s^2
        #GAMMA = C_P/C_V         #ratio of specific heats
        r_c = (R_2+R_3)/2       #average radius throat curve
        Pr = 4*self.GAMMA/(9*self.GAMMA-5)#replacement prandtl num calculation
            
        self.h_g_constantpart = (0.026/D_t**0.2)*(mu**0.2*C_P/Pr**0.6)*((p_c*G/C_star)**0.8)*((D_t/r_c)**0.1)

        

        print("C_P:", C_P)
        print("C_V:", C_V)
        print("R:", self.R)

        self.x_list = []
        self.y_list = []
        self.M_list = []
        self.T_list = []
        self.P_list = []


                # Open and read the CSV file
        with open(self.CONTOUR, 'r') as csvfile:
            csvreader = csv.reader(csvfile)

            # Skip the first row
            next(csvreader)

            # Read the data from the first two columns
            for row in csvreader:
                self.x_list.append(float(row[0]))  # Convert to float if your data is numeric
                self.y_list.append(float(row[1]))  # Convert to float if your data is numeric

        M_guess = 0.01

        print(len(self.x_list))

        for i in range(0, len(self.x_list)):
            if self.x_list[i] > 0:
                M_guess = 2

            diam = in2m(self.y_list[i]) * 2

            M_curr = self.machFunc(diam, M_guess) 
            T_curr = self.temperatureFunc(M_curr)
            P_curr = self.pressureFunc(M_curr)

            self.M_list.append(M_curr)
            self.T_list.append(T_curr)
            self.P_list.append(P_curr/1000)
            
            print(i)
            
        self.Set_CorrF_Table()
        self.df_CorrF_Table = pd.read_csv('CorrF_Table.csv')



        print(self.M_list[0])
        print(self.T_list[0])


    def sonicVelocityFunc(self, T):
        return np.sqrt(self.GAMMA * self.R * T) #m/s

    def machFunc(self, D_curr, M_guess):
        
        def machF0(M, D_curr):
            A_curr = np.pi * ((D_curr/2)**2)

            A_ratio = A_curr/(np.pi * ((self.D_THROAT/2)**2))

            temp = ((self.GAMMA + 1)/(2*(self.GAMMA-1)))

            result = -((((self.GAMMA + 1)/2)**(-temp)) * (((1 + ((self.GAMMA - 1)/2) * (M**2))**temp)/M)) + A_ratio

            return result

        def machF1(M, D_curr):
            return -(2 * (M**2 - 1) * (((self.GAMMA - 1) * M**2 + 2)/(self.GAMMA + 1))**((1/(self.GAMMA - 1) - 1/2)))/((self.GAMMA + 1) * M**2)
        
        M_curr = newton(machF0, M_guess, fprime=machF1, args=(D_curr,))

        return M_curr
    
    def temperatureFunc(self, M):
        T = self.T_STAG/(1 + ((self.GAMMA-1)/2) * (M**2))
        return T

    def pressureFunc(self, M):
        P = self.P_STAG * ((1 + ((self.GAMMA-1)/2) * (M**2))**(-self.GAMMA/(self.GAMMA - 1)))
        return P

    def plotAll(self):

        # Plotting the data
        fig, ax1 = plt.subplots()


        ax1.plot(self.x_list, self.y_list, 'black', linewidth=2.5)
        ax1.axis("equal")
        ax1.set_xlabel('Axial Position')  # Replace with your X-axis label
        ax1.set_ylabel('Engine Contour', color='black')  # Replace with your Y-axis label
        ax1.set_aspect('equal', adjustable='box')
        ax1.tick_params('y', colors='black')
        ax1.grid(linestyle=':')
        ax1.axvline(0, color='black', linestyle=':', linewidth=1.25, label="Nozzle Throat")
        ax1.axhline(0, color='black', linestyle='-.', linewidth=1.25, label="Axis of Rotation")
        

        ax2 = ax1.twinx()
        ax2.plot(self.x_list, self.M_list, 'r-')  # Plotting the Mach Number set of Y-values in red
        ax2.set_ylabel('Mach Number', color='red', )
        ax2.tick_params('y', colors='r')
        ax2.grid(linestyle=':')
        

        ax3 = ax1.twinx()
        ax3.plot(self.x_list, self.T_list, 'b-')  # Plotting the Temperature set of Y-values in blue
        ax3.set_ylabel('Temperature (K)', color='blue', )
        ax3.tick_params('y', colors='b')
        ax3.grid(linestyle=':')
        ax3.spines['right'].set_visible(True)
        ax3.spines['right'].set_position(('axes', 1.075))


        ax4 = ax1.twinx()
        ax4.plot(self.x_list, self.P_list, 'g-')  # Plotting the Temperature set of Y-values in blue
        ax4.set_ylabel('Pressure (kPa)', color='green', )
        ax4.tick_params('y', colors='g')
        ax4.grid(linestyle=':')
        ax4.spines['right'].set_visible(True)
        ax4.spines['right'].set_position(('axes', 1.15))

        fig.patch.set_facecolor('lightgray')
        fig.legend()
        plt.subplots_adjust(left=0.05, right=0.7, top=0.95, bottom=0.35)

        Mach_exh = "Exit Mach: " + str(round(self.M_list[-1], 3))
        SV_exh = self.sonicVelocityFunc(self.T_list[-1])
        Vel_exh = "Exhaust Velocity: " + str(round((self.M_list[-1] * SV_exh), 2)) + "m/s"

        plt.title("Engine Isentropic Flow and Heat")

        fig.text(0.05, 0.24, Mach_exh, fontweight="bold")
        fig.text(0.05, 0.20, Vel_exh, fontweight="bold")

        
        plt.show()
    
    #correction factor function for bartz-correlation
    def CorrF(self, mach, T_w):
        GAMMA = self.GAMMA
        T_c_ns = 3427.52
        return 1/((0.5*(T_w/T_c_ns)*(1+(GAMMA-1)/2*mach**2)+0.5)**0.68)*(1+(GAMMA-1)/2*mach**2)**0.12
    
    #set Correction factor look-up table
    def Set_CorrF_Table(self):

        #initial setting
        mach_range = [0, 6]
        mach_stepSize = 0.01
        T_w_range = [2000, 3600]
        T_w_stepSize = 0.01
        
        #set up a temp file
        CorrF_Table = tempfile.TemporaryFile() 
        #maybe we need a name for that.
        CorrF_Table.name = 'CorrF_Table.csv'


        # set array based on range and stepsize we got: eg. 0, 0.05, 0.1, 0.15...1
        mach_V = np.arange(mach_range[0], mach_range[1], mach_stepSize).round(5)
        T_w_V = np.arange(T_w_range[0], T_w_range[1], T_w_stepSize).round(5)
        #A_ratio_V = np.arange(A_ratio_range[0], A_ratio_range[1], A_ratio_stepSize).round(5)
        #for checking reason
            
        #open the file and write into it
        with open(CorrF_Table.name, mode='w') as csv_Table:
            fieldnames = ['mach', 'T_w', 'CorrF']
            writer = csv.DictWriter(csv_Table, fieldnames=fieldnames)
            writer.writeheader()
            
            #write into file as a loop
            for mach in mach_V:
                for T_w in T_w_V:
                    writer.writerow({'mach': mach, 'T_w': T_w, 'CorrF': self.CorrF(mach, T_w)})
    

    #the get function for correction coefficient
    def get_CorrF(self, mach, T_w):
        df = self.df_CorrF_Table
        row = df.loc[(df['mach'] == mach) & (df['T_w'] == T_w)]
        #need for sake of getting single value, not all type thing
        CorrF =  row.iloc[0]['CorrF']
        return CorrF

    #Get function for Bartz heat transfer coefficient
    def get_Bartz(self, mach, T_w, A_ratio):
        self.h_g_constantpart  *  ((A_ratio)**0.9) *  self.get_CorrF(round(mach, ndigits=2), round(T_w, ndigits=2))



        

#Pineapple = TCA("engine_contour_test4.csv", 1.168, 18.418/1000, 4.0142*1000, 3134.37, 4136800)

#print(Pineapple.M_list)

#Pineapple.plotAll()

#Pineapple.get_Bartz(3, 2000, 3)