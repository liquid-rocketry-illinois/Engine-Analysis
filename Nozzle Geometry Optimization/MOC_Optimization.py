import numpy as np
import time as time
import matplotlib.pyplot as plt
from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj

class MOC_Optimization:
    def __init__(self, p_c = 350, p_a = 100000, r_of = 1.36, Thrust = 4500.0, mdot = 2.0, oxidizerName = "LOX", Thrust_tol = 0.001,
                N_theta = 50):
        
        #Input Variables------------------------------------------------------------------------------------------------------
        self.p_c = p_c * 6895                                                       #[Pa]
        self.p_a = p_a                                                              #[Pa]
        self.r_of = r_of                                                            #[-]
        self.Thrust = Thrust                                                        #[N]
        self.mdot = 0                                                               #[kg/s]
        self.oxidizerName = oxidizerName                                            #[-]
        self.Thrust_tol = Thrust_tol                                                #[N]
        #Optimization Variables-----------------------------------------------------------------------------------------------
        self.p_e = 0                                                                #[Pa]
        self.v_e = 0                                                                #[m/s]
        self.A_e = 0                                                                #[m^2]
        self.eps = 1                                                                #[-]
        self.T_e = 0                                                                #[K]
        self.ISP = 0                                                                #[s]
        self.Astar = 0                                                              #[m^2]
        self.rstar = 0                                                              #[m]
        #MOC Variables--------------------------------------------------------------------------------------------------------
        self.N_theta = N_theta                                                      #[-]
        #Error Modes----------------------------------------------------------------------------------------------------------
        self.ISP_Error = False                                                      #[-]
        #---------------------------------------------------------------------------------------------------------------------

        #CEA Initialization
        #Create new fuel IPA70 at room temp------------------------------------------
        card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
        add_new_fuel('IPA70', card) 
        #define the CEA object-------------------------------------------------------
        C = CEA_Obj(oxName = self.oxidizerName, 
                    fuelName = 'IPA70', 
                    cstar_units='m/s', 
                    pressure_units='Pa', 
                    temperature_units='K', 
                    sonic_velocity_units='m/s', 
                    specific_heat_units='J/kg-K'
                    )
        #Retrieve Specific Heat Ratio------------------------------------------------
        MW, self.gamma = C.get_exit_MolWt_gamma(Pc=self.p_c, MR=self.r_of)          #[g/mol,-]
        self.gamma_chamb = C.get_Chamber_MolWt_gamma(Pc=self.p_c, MR=self.r_of)[1]  #[-]
        self.gamma_throat = C.get_Throat_MolWt_gamma(Pc=self.p_c, MR=self.r_of)[1]  #[-]
        self.gamma_avg = (self.gamma + self.gamma_chamb + self.gamma_throat)/3      #[-]
        #retrieve Chamber Temperature------------------------------------------------
        self.T_c = C.get_Tcomb(self.p_c, self.r_of) + 273.15                        #[K]
        self.Tstar = C.get_Temperatures(self.p_c, self.r_of)[1]                     #[K]
        #----------------------------------------------------------------------------

        #Derived Constants
        self.R = 8314.46261815324/MW                                                #[J/kmol-K]

    def DisplayVar(self):
        print("------------------------")
        print("Initial Conditions")
        print("------------------------")
        print(f"Astar = {self.Astar:.3f} m^2")
        print(f"rstar = {self.rstar:.3f} m^2")
        print(f"R = {self.R:.3f}")
        print(f"Exit gamma = {self.gamma:.3f}")
        print(f"Chamber gamma = {self.gamma_chamb:.3f}")
        print(f"Throat gamma = {self.gamma_throat:.3f}")
        print(f"Average gamma = {self.gamma_avg:.3f}")
        print(f"T_c = {self.T_c:.3f} K")
        print(f"Tstar = {self.Tstar:.3f} K")
        print("------------------------")

    def getV(self, M):
        #Define constants
        gamma_e = self.gamma
        gamma_av = self.gamma_avg
        T_c = self.T_c
        R = self.R
        
        #Find Exit Mach
        ratio = (1 + ((gamma_av-1)/2)*(M**2))**-1
        T_e = ratio * T_c
        self.T_e = T_e
        #print(f"temp ratio = {ratio}")
        return M * np.sqrt(gamma_e * R * T_e)

    def getPressure(self, M):
        p_c = self.p_c
        gamma = self.gamma_avg

        g1 = (gamma - 1)
        g2 = (0.5*g1*(M**2)) + 1
        exp = -gamma/g1

        return p_c * (g2**exp)

    def getAstar(self):
        t1 = self.p_c/np.sqrt(self.T_c)
        t2 = np.sqrt(self.gamma_throat/self.R)
        t3 = (self.gamma_throat + 1)/2
        e1 = -(self.gamma_throat + 1)/(2*(self.gamma_throat - 1))
        term = t1*t2*(t3**e1)                                            
        self.Astar = self.mdot / term                                          
        self.rstar = np.sqrt(self.Astar/np.pi)

    def getEps(self, M):
        #Define constants
        gamma = self.gamma_avg
        Astar = self.Astar
        
        #Solve for eps
        g1 = gamma + 1
        g2 = gamma - 1
        exp1 = -g1/(2*g2)
        exp2 = g1/(2*g2)
        
        eps = ((g1/2)**exp1) * ((1 + ((g2/2)*(M**2)))**exp2) * (1/M)
        A_e = eps * Astar

        return (eps, A_e)

    def getISP(self, mdot):
        self.ISP = self.Thrust/(mdot*9.81)

    def Update(self, M):
        self.M_e = M
        self.v_e = self.getV(M)
        self.p_e = self.getPressure(M)
        self.eps, self.A_e = self.getEps(M)

    def getThrust(self):
        return self.mdot*self.v_e + (self.p_e - self.p_a)*self.A_e

    def PrandtlMeyer(self, M):
        gamma = self.gamma_throat

        g1 = gamma + 1
        g2 = gamma - 1
        m1 = (M**2) - 1

        v = np.sqrt(g1/g2) * np.arctan(np.sqrt((g2/g1)*m1)) - np.arctan(np.sqrt(m1))
        return v

    def CheckConvergence(self, array, n, tol):
        try:
            tail = np.array(array[-n:])
            mean = np.mean(tail)
        
            return np.max(np.abs(tail-mean)) < tol
        
        except IndexError:
            return False

    def epsOptimization(self, radius = 5, steps = 10, Debug = False):
        #Initialize objects
        self.getAstar()
        self.v_e = self.Thrust/self.mdot
        self.M_e = 2.0
        self.p_e = self.getPressure(self.M_e)
        self.eps, self.A_e = self.getEps(self.M_e)

        #Define variables
        Thrust = self.Thrust
        tolerance = self.Thrust_tol

        #Initialize Error value
        currentThrust = self.getThrust()
        err = abs(Thrust - currentThrust)
        center = self.M_e
        iteration = 0
        startTime = time.time()
        
        #Create log for determining divergence
        Thrust_log = []
        converged = False

        #print("Initialized!")

        #Optimization loop
        while abs(err) > tolerance:
            iteration += 1
            
            #Status report for Debug mode
            if Debug == True:
                print("------------------------")
                print(f"Iteration #{iteration}")
                print(f"Current v_e: {self.v_e:.5f} m/s")
                print(f"Current Mach: {self.M_e:.5f}")
                print(f"Current eps: {self.eps:.5f}")
                print(f"A_e = {self.A_e:.3f} m^2")
                print(f"Thrust = {currentThrust:.5f} N")
                print(f"ISP = {self.ISP:.5f} s")
                print(f"Error Value: {err:.5f}")
                print(f"Radius = {radius:.5f}")

            #Reset test array
            test_vals = np.linspace(center-radius, center+radius, steps)      #Test Range  
            test_Err_Abs = []                                                 #Abs val of Errors

            for val in test_vals:
                val = max(1.01, val)
                self.Update(val)
                err_abs = abs(Thrust - self.getThrust())
                test_Err_Abs.append(err_abs)

            err = min(test_Err_Abs)
            min_index = test_Err_Abs.index(err)
            min_val = test_vals[min_index]

            #Status Update
            currentThrust = self.getThrust()
            Thrust_log.append(currentThrust)
            self.getISP(self.mdot)

            if iteration > 1000:
                converged = self.CheckConvergence(Thrust_log, 1000, 0.001)

            #Check convergence
            if converged == True:
                if Debug == True:
                    print("Cannot achieve target thrust with current input!")
                    print(f"Maximum Thrust: {currentThrust} N")

                self.eps = 0
                self.ISP = 0
                break
            
            #Mode 1
            elif min_index == steps:
                self.Update(min_val)
                center += 2*radius
                if Debug == True:
                    print("1")

            #Mode 2
            elif min_index == 0:
                self.Update(min_val)
                center -= 2*radius
                if Debug == True:
                    print("2")
            
            #Mode 3
            else:   #Else, update v_e, M_e, p_e, eps, A_e, center and refine range
                self.Update(min_val)
                center = self.M_e
                radius = radius/steps
                if Debug == True:
                    print("3")
        
        totalElapsed = time.time() - startTime
        
        r_e = np.sqrt(self.A_e/np.pi)
        eps_r = r_e/self.rstar
        
        #Status report for Debug mode
        if Debug == True:
            print("------------------------")
            print("Optimization Complete!")
            print(f"Total Iterations : {iteration}")
            print(f"v_e = {self.v_e:.3f} m/s")
            print(f"M_e = {self.M_e:.3f}")
            print(f"p_e = {self.p_e:.3f} Pa")
            print(f"T_e = {self.T_e:.3f} K")
            print(f"A_e = {self.A_e:.3f} m^2")
            print(f"eps = {self.eps:.3f}")
            print(f"eps_r = {eps_r:.3f}")
            print(f"Thrust = {self.getThrust():.3f} N")
            print(f"Total Elapsed Time: {totalElapsed:.3f}s")
            print("------------------------")

    def ISPoptimization(self, radius = 0.4, steps = 100, eps_max = 5,  mdot_max = 2.0, mdot_min = 1.6, DebugState = False):
        #Initialize objects

        ISP_log = []
        mdot_log = []
        self.ISP_Error = False
        self.mdot = (mdot_max + mdot_min)/2

        iteration = 0
        diff = 1

        start_time = time.time()

        while diff > 0.001:
            iteration += 1

            ISP_vals = []
            mdot_vals = []
            eps_vals = []
            eps_vals_rej = []

            mdot_test_vals = np.linspace(self.mdot - radius, self.mdot + radius, steps)

            #Iterate over radius in mdot test values
            for mdot_val in mdot_test_vals:
                mdot_val = max(mdot_min, mdot_val)
                mdot_val = min(mdot_max, mdot_val)
                self.mdot = mdot_val
                self.getISP(mdot_val)
                self.epsOptimization(Debug = DebugState)

                if self.eps > eps_max or self.eps < 1:
                    eps_vals_rej.append(self.eps)
                    continue
                else:
                    ISP_vals.append(float(self.ISP))
                    mdot_vals.append(mdot_val)
                    eps_vals.append(self.eps)

            #Find max ISP value
            try:
                max_ISP = max(ISP_vals)
                ISP_log.append(max_ISP)
            except ValueError:
                if iteration == 1 and all(x == 0 for x in eps_vals_rej):
                    print("------------------------")
                    print("Target Thrust Cannot be Achieved with Currnet mdot Limits!")
                    print("Increase maximum mdot or Decrease Target Thrust")
                    print("------------------------")

                    self.ISP_Error = True
                    break
                else:
                    print("------------------------")
                    print("Target Thrust Cannot be Achieved with Current eps Limits!")
                    print("------------------------")
                    
                    self.ISP_Error = True
                    break
            
            max_index = ISP_vals.index(max_ISP)
            max_mdot = mdot_vals[max_index]
            mdot_log.append(max_mdot)
            
            self.mdot = max_mdot
            self.getISP(self.mdot)
            radius = radius/10
            self.epsOptimization()
            elapsed_time = time.time() - start_time

            #Status report
            print("------------------------")
            print(f"Iteration # {iteration}")
            print(f"ISP = {self.ISP:.3f} s")
            print(f"eps = {self.eps:.4f}")
            print(f"mdot = {self.mdot:.4f} kg/s")
            print(f"Elapsed Time = {elapsed_time:.3f} s")

            #Compare to previous maximum
            if iteration > 1:
                try:
                    diff = abs(ISP_log[-2] - ISP_log[-1])
                except IndexError:
                    print("INDEX ERROR!")
                    break
        
        total_time = time.time() - start_time

        if self.ISP_Error == False:
            print("------------------------")
            print("COMPUTATION COMPLETE!")
            print("------------------------")
            print("------------------------")
            print(f"Iterations: {iteration}")
            print(f"ISP: {self.ISP:.3f} s")
            print(f"eps = {self.eps:.3f}")
            print(f"mdot = {self.mdot:.5f} kg/s")
            print(f"Thrust = {self.Thrust:.3f} N")
            print(f"M_e = {self.M_e:.3f}")
            print(f"rstar = {self.rstar}")
            print(f"Astar = {self.Astar}")
            print(f"Ae = {self.A_e}")
            print(f"Exit P = {self.p_e} Pa")
            print(ISP_log)
            print(f"Total Elapsed Time = {total_time:.3f} s")
            print("------------------------")
            print("------------------------")
    
    def MOCplot(self):
        if self.ISP_Error == True:
            print("MOC Skipped due to error in previous step")
            return
        
        theta_w = float(0.5 * self.PrandtlMeyer(float(self.M_e)))
        K_ = 2 * theta_w
        n = 0
        
        rstar = self.rstar
        N_theta = self.N_theta

        #Initialize Array
        points = np.zeros((N_theta+1, 3))
        theta = np.linspace(0, theta_w, N_theta)
        points[0][1] = rstar
        points[0][2] = theta_w

        for theta_i in theta:
            #Describe parameters for charactersic line from reflected point of corner
            K = 2 * theta_i
            m_char = float(np.tan((np.pi/2) - theta_i))

            #Describe parameters for line extending from previous point
            x_0 = points[n][0]
            y_0 = points[n][1]
            theta_char = float(0.5*(K + K_))
            theta_avg = 0.5*(points[n][2] + theta_char)
            m_prev = float(np.tan(theta_avg))

            #Solve for intersection
            A = np.array([[m_prev, -1],[m_char, -1]])
            b = np.array([[(m_prev*x_0) - y_0], [-rstar]])
            sol = np.linalg.solve(A,b)

            #Store results in array
            points[n+1][0] = sol[0]
            points[n+1][1] = sol[1]
            points[n+1][2] = theta_char
            
            #Increment n
            #print(f"Point {n+1}/{N_theta}: Success")
            print(A, b, sol)
            n+=1
        
        x = points[:, 0]
        y = points[:, 1]

        print(points)
        print(theta_w)

        plt.plot(x, y)
        plt.show()