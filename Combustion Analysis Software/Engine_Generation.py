#Authored by Zachary Yashar, class implementation by Alec Wojcik

import numpy as np
from math import *
import matplotlib.pyplot as plt
from rocketcea.cea_obj_w_units import CEA_Obj
from rocketcea.cea_obj import add_new_fuel
import csv


class EngineContour:
    def __init__(self, Thrust=2500, r_of=2.2, p_c=300, L=1.2, p_e=0.9,
                 chamberdia=3, Contraction_angle=np.deg2rad(45),
                 L_f=1, digits=10, oxidizerName="LOX", fuel_Name="Isopropanol"):

        self.Thrust = Thrust  # Thrust in Newtons
        self.r_of = r_of  # OF ratio
        self.p_c = p_c * 6894.76  # Chamber Pressure converted to Pascals
        self.L = L  # Characteristic Length in meters
        self.p_e = p_e * 100000  # Exit Pressure converted to Pascals
        self.chamberdia = chamberdia * 0.0254  # Chamber diameter in meters
        self.Contraction_angle = Contraction_angle  # Contraction angle in radians
        self.L_f = max(0.6, L_f)  # Ensuring nozzle percentage is above 0.6
        self.digits = digits  # Rounding precision
        self.oxidizerName = oxidizerName  # Name of oxidizer
        self.fuel_Name = fuel_Name  # Name of fuel

    def display_in_parameters(self):
        """Prints out the stored engine parameters."""
        print(f"Thrust: {self.Thrust} N")
        print(f"O/F Ratio: {self.r_of}")
        print(f"Chamber Pressure: {self.p_c} Pa")
        print(f"Characteristic Length: {self.L} m")
        print(f"Exit Pressure: {self.p_e} Pa")
        print(f"Chamber Diameter: {self.chamberdia} m")
        print(f"Contraction Angle: {np.rad2deg(self.Contraction_angle)} degrees")
        print(f"Nozzle Length Factor: {self.L_f}")
        print(f"Rounding Digits: {self.digits}")
        print(f"Oxidizer: {self.oxidizerName}")
        print(f"Fuel: {self.fuelName}")


    def size_engine(self):
        #getting CEA data from rocketcea (LOX and liqud CH4)
        rcea = CEA_Obj(oxName = self.oxidizerName,fuelName = self.fuel_Name,cstar_units='m/s',pressure_units='Pa',temperature_units='K',sonic_velocity_units='m/s',specific_heat_units='kJ/kg-K')
        p_c = self.p_c
        r_of = self.r_of
        p_e = self.p_e
        Thrust = self.Thrust

        eps = rcea.get_eps_at_PcOvPe(Pc=p_c,MR=r_of,PcOvPe=p_c/p_e)
        t_c = rcea.get_Temperatures(Pc=p_c, MR=r_of,eps=eps)[0]
        print(f'Chamber Temp {t_c} K')
        Cp = rcea.get_Chamber_Cp(Pc=p_c, MR=r_of,eps=eps)
        gamma = rcea.get_Chamber_MolWt_gamma(Pc=p_c, MR=r_of,eps=eps)[1]
        gamma2 = rcea.get_Throat_MolWt_gamma(Pc=p_c, MR=r_of,eps=eps)[1]
        MW, gamma3 = rcea.get_exit_MolWt_gamma(Pc=p_c, MR=r_of,eps=eps)
        print(f"gamma {gamma}")
        ISP = rcea.get_Isp(Pc=p_c, MR=r_of,eps=eps)
        M_e = rcea.get_MachNumber(Pc=p_c,MR=r_of,eps=eps)

        Cp = Cp*1000 #kJ/kg-K to J/kg-K
        ISP = ISP*9.81
        Cv = Cp/gamma
        R = (Cp-Cv)  #Specific gas constant
        R_maybe = 8314.46261815324/MW
        mdot = Thrust/ISP

        #Throat
        digits = self.digits
        #pressure throat
        p_t = p_c*(1+ (gamma-1)/2 )**(-gamma/(gamma-1))
        #temperature at throat
        t_t = t_c/(1+ (gamma-1)/2)
        #density at throat
        rho_t = p_t/(R*t_t)
        #velocity at throat
        velo_t = sqrt(gamma*R*t_t)
        #Area of throat equation (continuity equation)
        A_t =mdot/(rho_t*velo_t)
        A_t = round(A_t,digits)
        #Radius of throat
        r_t = sqrt(A_t/pi)
        r_t = round(r_t,digits)
        #Diameter of throat
        D_t = r_t*2

        chamberdia = self.chamberdia
        Contraction_angle = self.Contraction_angle

        L = self.L
        L_f = self.L_f

        #Chamber sizing
        r_c = chamberdia/2
        #chamber volume
        V_c = L*A_t
        #chamber length
        L_c = V_c/(pi*(r_c**2))
        L_c = round(L_c,digits)
        #converging section of chamber length
        L_n = (r_c-r_t)/atan(Contraction_angle)
        L_n = round(L_n,digits)




        #Exit section of nozzle
        #Area of exit
        # https://www.grc.nasa.gov/www/k-12/airplane/rktthsum.html
        A_e = A_t* ( ((gamma+1)/2)**( -(gamma+1)/(2*(gamma-1)) ) ) * ( (1 + ((gamma-1)/2)*M_e**2 )** ( (gamma+1)/(2*(gamma-1)) ) )/M_e

        #expansion area ratio
        eps_e = A_e/A_t
        #Radius of exit
        r_e = sqrt(A_e/pi)
        r_e = round(r_e,digits)


        #nozzle length
        f1 = ( (sqrt(eps_e) - 1) * r_t )/ tan(np.deg2rad(15) )

        def interpolate(L_f):
            # wall-angle empirical data
            epsratio = [ 4,    5,    10,   20,   30,   40,   50,   100]
            theta_n_60 	= [26.5, 28.0, 32.0, 35.0, 36.2, 37.1, 35.0, 40.0]
            theta_n_70 	= [23.5, 25.0, 28.0, 31.0, 32.5, 31.0, 34.0, 36.5]
            theta_n_80 	= [21.5, 23.0, 26.3, 28.8, 30.0, 31.0, 31.5, 33.5]
            theta_n_90 	= [20.0, 21.0, 24.0, 27.0, 28.5, 29.5, 30.2, 32.0]
            theta_n_100 	= [19.0, 20.0, 22.5, 25.0, 27.0, 28.0, 29.0, 31.5]
            theta_e_60 	= [20.5, 20.5, 16.0, 14.5, 14.0, 13.5, 13.0, 11.2]
            theta_e_70 	= [17.5, 16.0, 13.5,  12.0,  11.5,  11.0,  10.0,  10.0]
            theta_e_80 	= [14.0, 13.0, 11.0,  9.0,  8.5,  8.0,  7.5,  7.0]
            theta_e_90 	= [11.5, 10.5,  8.0,  7.0,  6.5,  6.0,  6.0,  6.0]
            theta_e_100 	= [9, 7.5,  6.0,  5.0,  5.0,  5.0,  4.5,  4.5]

            if .6<=L_f<=.7:
                theta_n6 = np.interp(eps_e, epsratio, theta_n_60)
                theta_n7 = np.interp(eps_e, epsratio, theta_n_70)
                theta_n = theta_n6 + (L_f-.6)*(theta_n7-theta_n6)/(.7-.6)
                theta_e6 = np.interp(eps_e, epsratio, theta_e_60)
                theta_e7 = np.interp(eps_e, epsratio, theta_e_70)
                theta_e = theta_e6 + (L_f-.6)*(theta_e7-theta_e6)/(.7-.6)
            elif .7<L_f<=.8:
                theta_n7 = np.interp(eps_e, epsratio, theta_n_70)
                theta_n8 = np.interp(eps_e, epsratio, theta_n_80)
                theta_n = theta_n7 + (L_f-.7)*(theta_n8-theta_n7)/(.8-.7)
                theta_e7 = np.interp(eps_e, epsratio, theta_e_70)
                theta_e8 = np.interp(eps_e, epsratio, theta_e_80)
                theta_e = theta_e7 + (L_f-.7)*(theta_e8-theta_e7)/(.8-.7)
            elif .8<L_f<=.9:
                theta_n8 = np.interp(eps_e, epsratio, theta_n_80)
                theta_n9 = np.interp(eps_e, epsratio, theta_n_90)
                theta_n = theta_n8 + (L_f-.8)*(theta_n9-theta_n8)/(.9-.8)
                theta_e8 = np.interp(eps_e, epsratio, theta_e_80)
                theta_e9 = np.interp(eps_e, epsratio, theta_e_90)
                theta_e = theta_e8 + (L_f-.8)*(theta_e9-theta_e8)/(.9-.8)
            elif .9<L_f<=1:
                theta_n9 = np.interp(eps_e, epsratio, theta_n_90)
                theta_n10 = np.interp(eps_e, epsratio, theta_n_100)
                theta_n = theta_n9 + (L_f-.9)*(theta_n10-theta_n9)/(1-.9)
                theta_e9 = np.interp(eps_e, epsratio, theta_e_90)
                theta_e10 = np.interp(eps_e, epsratio, theta_e_100)
                theta_e = theta_e9 + (L_f-.9)*(theta_e10-theta_e9)/(1-.9)
            else:
                raise Exception(f'L_f must be between .6 and 1. L_f = {L_f}')
            return np.deg2rad(theta_n),np.deg2rad(theta_e)
        theta_n,theta_e = interpolate(L_f)
        L_d = L_f * f1
        L_d = round(L_d,digits)


        # more stuff

        # Straight part of chamber generation
        contour = [[0,0]]
        contour.append([0,r_c])
        contour.append([L_c-r_t,r_c])
        r1 = 1.73921*r_t
        #curve down in chamber
        for i in range(101):
            i = i*(r1*sin(Contraction_angle))/100
            if i < r1*sin(Contraction_angle):
                contour.append([L_c-r_t +i,sqrt(r1**2 - i**2)-r1+r_c])


        r2 = 1.5*r_t
        #curve up in chamber
        chord = 2*r2*sin(Contraction_angle/2)
        cy = r_t+chord*sin(Contraction_angle/2)
        contour.append([contour[-1][0]+((contour[-1][1]-cy)/tan(Contraction_angle)),cy])
        #1.5 Rt circle
        lastx,lasty = contour[-1]

        for i in range(101):
            i = i*r2*sin(Contraction_angle)/100
            contour.append([lastx+i,lasty+sqrt(r2**2 - (0-r2*sin(Contraction_angle))**2)-sqrt(r2**2 - (i-r2*sin(Contraction_angle))**2)])


        #0.382 Rt circle
        r3 = 0.382*r_t
        x_t = contour[-1][0]

        for i in range(101):
            i = i*r3*sin(theta_n)/100
            contour.append([x_t+i,r_t-sqrt(r3**2 - (i)**2)+sqrt(r3**2)])

        #Parobala

        #point Q

        def line_intersection(line1, line2):
            """
            Finds the intersection point of two lines.

            Args:
                line1 (tuple): A tuple of two points representing the first line ((x1, y1), (x2, y2))
                line2 (tuple): A tuple of two points representing the second line ((x3, y3), (x4, y4))

            Returns:
                tuple: The intersection point (x, y) or None if the lines are parallel
            """

            x1, y1 = line1[0]
            x2, y2 = line1[1]
            x3, y3 = line2[0]
            x4, y4 = line2[1]

            # Calculate the determinant
            det = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)

            if det == 0:
                # Lines are parallel
                return None

            # Calculate the intersection point
            x = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / det
            y = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / det

            return x, y


        # Using line_intersection to find point Q
        Nx,Ny = contour[-1]
        line1 = ((Nx, Ny), (Nx+cos(theta_n), Nx+sin(theta_n)))
        line2 = ((x_t+L_d, r_e), (x_t+L_d+cos(theta_e), r_e+sin(theta_e)))
        Qx,Qy = line_intersection(line1, line2)

        Ex = x_t+L_d

        for i in range(401):
            i=i/400
            contour.append([(1-i)**2 *Nx + 2*(1-i)*i*Qx + i**2 *Ex,(1-i)**2 *Ny + 2*(1-i)*i*Qy + i**2 *r_e])

        contour = np.array(contour)
        contour= contour*39.3701

        #main return
        self.contour_array = contour
        self.chamber_len = L_c
        self.thoat_radius = r_t

        print(f"Length of Chamber {39.3700787 * L_c} in")
        print(f"Radius of the Throat {39.3700787 * r_t} in")
        print(f"Radius of the Exit {39.3700787 * r_e} in")
        print(f"Length of Graphite Nozzle {(contour[-1] - (39.3700787 * L_c))[0]} in")
        print(f"Mass Flow {mdot} kg/s")
        print(f'Expansion Ratio {eps}')
        print(f'Thrust {Thrust} N')
        print(f' Radius chamber {r_c} m, Radius throat {r_t} m, Radius exit {r_e} m')
        print(f'gamma {gamma} , {gamma2} , {gamma3}')
        print(f'Mach at exit {M_e}')
        print(f'Gas Constant R {R}')
        print(f'Chamber Temp {t_c} K')
        print(f'mdot {mdot} kg/s')
        print(f'ISP {ISP}')
        print(R)
        print(R_maybe)

    def plot_contour(self):
        contour = self.contour_array

        """Plots a given set of (x, y) points and its mirror across the X-axis using matplotlib."""
        fig, ax = plt.subplots()

        # Extract x and y coordinates
        x, y = zip(*contour)

        # Mirror across the X-axis (negate y-values)
        y_mirrored = [-val for val in y]

        # Plot original contour
        ax.plot(x, y, linestyle='-', color='b', linewidth=3)

        # Plot mirrored contour
        ax.plot(x, y_mirrored, linestyle='-', color='b', linewidth=3)

        # Labels and settings
        ax.set_xlabel("X (in)")
        ax.set_ylabel("Y (in)")
        ax.set_title("Engine Contour Plot")
        ax.set_aspect('equal')  # Ensuring equal axis scales
        ax.grid('True')
        #ax.axhline(0, color='black', linewidth=1)  # X-axis reference line
        ax.set_ylim(bottom=min(min(y), min(y_mirrored)) * 1.1)  # Adjust y-axis limits

        # Save the plot (dpi=300 ensures high resolution)
        fig.savefig("engine_contour.png", dpi=300, bbox_inches='tight')
        
        # Display the plot in a window
        plt.show()
        
        return fig, ax

    def save_csv(self, filename="contour_half.csv"):
        # Extract x and y coordinates from the contour array
        x, y = zip(*self.contour_array)

        # Open the file and save just the X and Y (one half)
        with open(filename, mode='w', newline='') as file:
            writer = csv.writer(file)
            
            # Write the header
            writer.writerow(["X", "Y"])
            
            # Write the data rows
            for row in zip(x, y):
                writer.writerow(row)


card = """
        fuel C3H8O-2propanol C 3 H 8 O 1  wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)

Encore = EngineContour(5000,1.2,450,1,0.9,4,np.deg2rad(45),1,6,"LOX",'IPA70')
Encore.size_engine()
Encore.plot_contour()
Encore.save_csv()