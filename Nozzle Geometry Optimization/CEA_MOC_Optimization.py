import numpy as np
import time as time
import matplotlib.pyplot as plt
from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj
from scipy.optimize import newton

class CEA_MOC_Optimization:
    def __init__(self, p_c = 350, p_a = 101325, r_of = 1.36, targetThrust = 4500.0, mdot = 2.0, oxidizerName = "LOX", Thrust_tol = 0.001, N_theta = 4):

        #Input Variables------------------------------------------------------------------------------------------------------
        self.p_c = p_c * 6895                                                                                           #[Pa]
        self.p_a = p_a                                                                                                  #[Pa]
        self.r_of = r_of                                                                                                #[-]
        self.targetThrust = targetThrust                                                                                #[N]
        self.mdot = 0                                                                                                   #[kg/s]
        self.oxidizerName = oxidizerName                                                                                #[-]
        self.Thrust_tol = Thrust_tol                                                                                    #[N]
        #Optimization Variables-----------------------------------------------------------------------------------------------
        self.p_e = 0                                                                                                    #[Pa]
        self.v_e = 0                                                                                                    #[m/s]
        self.A_e = 0                                                                                                    #[m^2]
        self.eps = 1                                                                                                    #[-]
        self.T_e = 0                                                                                                    #[K]
        self.ISP = 0                                                                                                    #[s]
        self.Astar = 0                                                                                                  #[m^2]
        self.rstar = 0                                                                                                  #[m]
        #MOC Variables--------------------------------------------------------------------------------------------------------
        self.N_theta = N_theta                                                                                          #[-]
        #Error Modes----------------------------------------------------------------------------------------------------------
        self.ISP_Error = False                                                                                          #[-]
        #---------------------------------------------------------------------------------------------------------------------

    def inputVar(self):
        print("------------------------")
        print("INPUT VARIABLES")
        print("------------------------")
        print(f"Target Thrust: {self.targetThrust} N")
        print(f"Chamber Pressure : {self.p_c} Pa / {self.p_c/6895} PSI")
        print(f"O/F Ratio: {self.r_of}")
        print("------------------------")

#Functions for Eps Optimization
    def getAstar(self, p_c, T_c, gamma, R, mdot):
        t1 = p_c/np.sqrt(T_c)
        t2 = np.sqrt(gamma/R)
        t3 = (gamma + 1)/2
        e1 = -(gamma + 1)/(2*(gamma - 1))
        term = t1*t2*(t3**e1)                                            
        Astar = mdot / term                                          
        rstar = np.sqrt(Astar/np.pi)

        return Astar, rstar

    def getMdot(self, thrust, v_e, A_e, p_e, p_a):
        return (thrust - A_e*(p_e - p_a))/v_e
    
    def getThrust(self, mdot, v_e, A_e, p_e, p_a):
        return mdot*v_e + A_e*(p_e - p_a)

    def getISP(self, v_e):
        return v_e/9.81

    def getXc(self, Astar, L_c, r, unit = 'm'):

        if unit == 'in':
            r = 0.0254 * r

        Vc = Astar * L_c
        CA = np.pi*(r**2)
        Xc = Vc/CA

        if unit == 'in':
            Xc = Xc * 39.37

        return Xc

    def CheckConvergence(self, array, n, tol):
        try:
            tail = np.array(array[-n:])
            mean = np.mean(tail)

            print(np.max(np.abs(tail-mean)))

            return np.max(np.abs(tail-mean)) < tol
        
        except IndexError:
            return False
    
#Functions for MOC
    def getNu(self, M, gamma):
        g1 = gamma + 1
        g2 = gamma - 1
        m1 = (M**2) - 1

        v = np.sqrt(g1/g2) * np.arctan(np.sqrt((g2/g1)*m1)) - np.arctan(np.sqrt(m1))
        return v
    
    def getMu(self, nu_target, gamma):
        """Finds Mach number for a target Prandtl-Meyer value using Newton-Raphson."""
        if nu_target <= 0: 
            return 1.0
        
        # Objective function: nu(M) - nu_target = 0
        func = lambda M: self.getNu(M, gamma) - nu_target
        
        # Start the guess slightly above Mach 1
        M = newton(func, x0=2.0)
        return np.arcsin(1/M)
 
    def getNewThetaNu(self, K_pos, K_neg):
        #return (theta, nu)
        return 0.5*(K_pos + K_neg).item(), 0.5*(K_neg - K_pos).item()

    def getnewK(self, nu, theta):
        K_neg = theta + nu
        K_pos = theta - nu
        return K_neg, K_pos

    def getxy(self, data, origin_pos, origin_neg):
        #Find coordinates of origin nodes
        xpos, ypos, mupos, thetapos = data[origin_pos, 1], data[origin_pos, 2], data[origin_pos, 5], data[origin_pos, 3]
        xneg, yneg, muneg, thetaneg = data[origin_neg, 1], data[origin_neg, 2], data[origin_neg, 5], data[origin_neg, 3]

        #Find characteristic lines
        mpos = np.tan(thetapos + mupos)
        mneg = np.tan(thetaneg - muneg)

        eqn = np.array([[mpos, -1],[mneg, -1]])
        sol = np.array([[mpos*xpos - ypos],[mneg*xneg - yneg]])

        xy = np.linalg.solve(eqn, sol)
        x, y = xy[0], xy[1]

        return x, y


    def updateData(self, node, x, y, theta, nu, mu, K_pos, K_neg, data):
        data[node,1] = np.float64(x)
        data[node,2] = np.float64(y)
        data[node,3] = np.float64(theta)
        data[node,4] = np.float64(nu)
        data[node,5] = np.float64(mu)
        data[node,6] = np.float64(K_pos)
        data[node,7] = np.float64(K_neg)

        return data

#Optimization Loops
    def OptimizeMdot(self, steps = 1000, eps = 1.0, v_e = 0.0, mdot_max = 2, mdot_min = 1, p_e = 1e6, Debug = False):
        #CEA Initialization-----------------------------------------------------------
        #Create new fuel IPA70 at room temp
        card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
        add_new_fuel('IPA70', card) 
        #define the CEA object
        C = CEA_Obj(oxName = self.oxidizerName, 
                    fuelName = 'IPA70', 
                    cstar_units='m/s', 
                    pressure_units='Pa', 
                    temperature_units='K', 
                    sonic_velocity_units='m/s', 
                    specific_heat_units='J/kg-K'
                    )

        MW, gamma_throat = C.get_Throat_MolWt_gamma(Pc = self.p_c, MR = self.r_of, eps = eps, frozen = 1)
        R = 8314.46/MW
        T_c = C.get_Temperatures(Pc = self.p_c, MR = self.r_of, eps = eps)[0] + 273.15
        #----------------------------------------------------------------------------
        currentMdot = (mdot_max + mdot_min)/2
        iteration = 0
        err = 100
        converged = False
        optimized_Thrust_log = []
        radius = (mdot_max - mdot_min)/2

        #print("Initialized!")

        while err > self.Thrust_tol:
            #Initialize Optimization objects
            test_vals = np.linspace(currentMdot - radius, currentMdot + radius, steps)
            err_log = []
            Astar_log = []
            Ae_log = []
            Thrust_log = []
            iteration += 1

            #Sweep mdot values
            for m in test_vals:
                m = min(m, mdot_max)
                m = max(m, mdot_min)

                Astar = self.getAstar(p_c = self.p_c, T_c = T_c, gamma = gamma_throat, R = R, mdot = m)[0]
                A_e = Astar * eps
                Thrust = self.getThrust(mdot = m, v_e = v_e, A_e = A_e, p_e = p_e, p_a = self.p_a)
                err_log.append(abs(Thrust - self.targetThrust))
                Astar_log.append(Astar)
                Ae_log.append(A_e)
                Thrust_log.append(Thrust)
            
            #Find mdot with minimum error
            err = min(err_log)
            min_index = err_log.index(err)
            currentMdot = test_vals[min_index]
            currentAstar = Astar_log[min_index]
            currentAe = Ae_log[min_index]
            currentThrust = Thrust_log[min_index]
            optimized_Thrust_log.append(currentThrust)

            if Debug:
                print("------------------------")
                print(f"Exit P: {p_e} Pa")
                print(f"eps: {eps}")
                print(f"Iteration: {iteration}")
                print(f"Current Thrust: {currentThrust:.3f} N")
                print(f"Current mdot: {currentMdot:.3f} kg/s")
                print(f"Current Exit velo: {v_e} m/s")
                print(f"Current Astar: {currentAstar:.3f} m^2")
                print(f"Current Ae: {currentAe:.3f} m^2")
                print(f"Error: {err} N")
            
            if iteration > 100:
                converged = self.CheckConvergence(optimized_Thrust_log, 100, 0.001)
                print(converged)

            if converged:
                print("CANNOT ATTAIN TARGET THRUST WITH CURRENT MDOT RANGE!")
                return 1, 0
            
            radius = radius/10
        
        if Debug:
            print("------------------------")
            print("------------------------")
            print("OPTIMIZATION COMPLETE!")
            print("------------------------")
            print(f"Iterations: {iteration}")
            print(f"Eps: {eps:.3f}")
            print(f"mdot: {currentMdot:.3f} kg/s")
            print(f"Thrust: {currentThrust:.3f} N")
            print(f"Astar: {currentAstar:.3f} m^2")
            print(f"Ae: {currentAe:.3f} m^2")
            print("------------------------")
        
        return currentMdot, currentAstar, currentAe, T_c

    def ISPOptimization(self, radius = 10000, steps = 1000):
        #Initialize Optimization objects----------------------------------------------
        ISP_log = []
        diff = 1
        iteration = 0
        #----------------------------------------------------------------------------

        #CEA Initialization-----------------------------------------------------------
        #Create new fuel IPA70 at room temp
        card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
        add_new_fuel('IPA70', card) 
        #define the CEA object
        C = CEA_Obj(oxName = self.oxidizerName, 
                    fuelName = 'IPA70', 
                    cstar_units='m/s', 
                    pressure_units='Pa', 
                    temperature_units='K', 
                    sonic_velocity_units='m/s', 
                    specific_heat_units='J/kg-K'
                    )
        #----------------------------------------------------------------------------

        #Start w/ perfect expansion--------------------------------------------------
        max_p = self.p_a
        p_ratio = self.p_c/max_p

        while diff > 0.001:
            #Initialize Arrays for sweeping------------------------------------------
            test_vals = np.linspace(max_p - radius, max_p + radius, steps)
            ISP_vals = []
            Eps_vals = []
            mdot_vals = []
            Astar_vals = []
            Ae_vals = []
            M_e_vals = []
            v_e_vals = []
            T_c_vals = []
            iteration += 1
            #------------------------------------------------------------------------

            for p in test_vals:
                p_ratio = self.p_c/p
                
                currentEps = C.get_eps_at_PcOvPe(Pc = self.p_c, 
                                                 MR = self.r_of, 
                                                 PcOvPe = p_ratio, 
                                                 frozen = 1, 
                                                 frozenAtThroat = 1)
                currentSonic = C.get_SonicVelocities(Pc = self.p_c, 
                                                     MR = self.r_of, 
                                                     eps = currentEps, 
                                                     frozen = 1, 
                                                     frozenAtThroat = 1)[2]
                currentMach = C.get_MachNumber(Pc = self.p_c, 
                                               MR = self.r_of, 
                                               eps = currentEps, 
                                               frozen = 1, 
                                               frozenAtThroat = 1)
                currentVe = currentSonic * currentMach
                currentMdot, currentAstar, currentAe, T_c = self.OptimizeMdot(eps = currentEps,     
                                                                              v_e = currentVe, 
                                                                              p_e = p, 
                                                                              Debug = False)
                currentISP = self.getISP(v_e = currentVe)
                
                #Store values in arrays
                ISP_vals.append(currentISP)                         #[s]
                Eps_vals.append(currentEps)                         #[-]
                mdot_vals.append(currentMdot)                       #[kg/s]
                Astar_vals.append(currentAstar)                     #[m^2]
                Ae_vals.append(currentAe)                           #[m^2]
                M_e_vals.append(currentMach)                        #[-]
                v_e_vals.append(currentVe)                          #[m/s]
                T_c_vals.append(T_c)
            
            #Find max index and its corresponding values
            max_ISP = max(ISP_vals)
            max_index = ISP_vals.index(max_ISP)
            max_p = test_vals[max_index]
            max_mdot = mdot_vals[max_index]
            max_Eps = Eps_vals[max_index]
            max_Astar = Astar_vals[max_index]
            max_Ae = Ae_vals[max_index]
            max_M_e = M_e_vals[max_index]
            max_v_e = v_e_vals[max_index]
            max_T_c = T_c_vals[max_index]

            print("------------------------")
            print(f"Iteration: {iteration}")
            print(f"Exit Pressure: {max_p:.3f} Pa")
            print(f"Eps: {max_Eps:.3f}")
            print(f"Mdot: {max_mdot:.3f} kg/s")
            print(f"ISP: {max_ISP:.3f} s")

            ISP_log.append(max_ISP)

            if iteration > 1:
                diff = abs(ISP_log[-1] - ISP_log[-2])
            
            radius = radius/1000
            
        max_Rstar = np.sqrt(max_Astar/np.pi)
        max_Re = np.sqrt(max_Ae/np.pi)

        print("------------------------")
        print("------------------------")
        print("OPTIMIZATION COMPLETE!")
        print("------------------------")
        print(f"Iterations: {iteration}")
        print(f"Exit Pressure: {max_p:.4f} Pa")
        print(f"Exit Mach: {max_M_e:.4f}")
        print(f"Exit Velocity: {max_v_e:.4f} m/s")
        print(f"Chamber Temperatiure: {max_T_c:.3f} K")
        print(f"Eps: {max_Eps:.4f}")
        print(f"Mdot: {max_mdot:.4f} kg/s")
        print(f"ISP: {max_ISP:.4f} s")
        print(f"Astar: {max_Astar:.7f} m^2")
        print(f"Rstar: {max_Rstar:.4f} m")
        print(f"Ae: {max_Ae:.4f} m^2")
        print(f"Re: {max_Re:.4f} m")
        print("------------------------")

        return max_M_e, max_Eps, max_Rstar, max_Re, max_Astar

    def MOCplot(self, M_e = 1.0, eps = 1.0, rstar = 0.0, re = 0.0):
        #Error Card------------------------------------------------------------------
        if self.ISP_Error == True:
            print("MOC Skipped due to error in previous step")
            return
        #----------------------------------------------------------------------------
        
        #CEA Initialization----------------------------------------------------------
        card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
        add_new_fuel('IPA70', card) 
        #Define the CEA object
        C = CEA_Obj(oxName = self.oxidizerName, 
                    fuelName = 'IPA70', 
                    cstar_units='m/s', 
                    pressure_units='Pa', 
                    temperature_units='K', 
                    sonic_velocity_units='m/s', 
                    specific_heat_units='J/kg-K'
                    )
        #----------------------------------------------------------------------------
        gamma_throat = C.get_Throat_MolWt_gamma(Pc = self.p_c, MR = self.r_of, eps = eps, frozen = 1)[1]    #gamma at throat
        gamma_exit = C.get_exit_MolWt_gamma(Pc = self.p_c, MR = self.r_of, eps = eps, frozen = 1)[1]        #gamma at exit
        #----------------------------------------------------------------------------

        #MOC Initialization----------------------------------------------------------
        w_max = float(0.5*self.getNu(M_e, gamma_throat))                                            #Max wall angle
        print(w_max)#Debug

        points = np.array([[0.0, rstar, w_max]])                                                    #[x, y, theta]
        print(points)#Debug
        alpha_vals = np.linspace(0, w_max, self.N_theta)[1:]                                        #Discretized turn angles to eval
        n = 1                                                                                       #Index variable
        mu_log = []#Debug
        
        print("Initialized!")
        #----------------------------------------------------------------------------

        #Euler Loop------------------------------------------------------------------
        for alpha in alpha_vals:
            print(alpha)#Debug

            mu_c = self.getMu(nu_target = alpha, gamma = gamma_throat)                              #Find Mach angle for rotating flow
            print(np.rad2deg(mu_c))#Debug
            mu_log.append(float(np.rad2deg(mu_c)))#Debug
            m_c = np.tan(mu_c - alpha)                                                              #Find slope for characteristic line

            theta_new = w_max - alpha                                                               #Theta value for current alpha
            m_new = np.tan(0.5*(theta_new + points[n-1][2]))                                        #Slope for wall segment, avg prev theta and new theta
            
            #Liniar System Setup/Solve
            eqs = np.array([[-m_c,1], [-m_new,1]])
            s = np.array([[-rstar],[points[n-1][1] - m_new*points[n-1][0]]])
            sol = np.linalg.solve(eqs, s)
            print(sol)#Debug

            #Adding points to array
            points = np.append(points, np.array([[sol[0][0], sol[1][0], theta_new]]), axis = 0)
            #print(points)

            #if sol[1] > re:
                #break

            n += 1
        
        #Plotting points------------------------------------------------------------
        plt.plot(points[:,0], points[:,1])
        plt.axis('equal')
        plt.axhline(y=re, color='r', linestyle='--')
        plt.show()
        #----------------------------------------------------------------------------

        print(f'max wall angle = {np.rad2deg(w_max)} deg')#Debug
        print(f'total number of points = {len(points)}')#Debug
        print(f'gamma at throat = {gamma_throat}')#Debug
        print(f'gamma at exit = {gamma_exit}')#Debug
        print(mu_log[0])#Debug
        print(points)#Debug

    def MOCplotNew(self, M_e = 1.0, eps = 1.0, rstar = 0.0, re = 0.0):
        #Error Card------------------------------------------------------------------
        if self.ISP_Error == True:
            print("MOC Skipped due to error in previous step")
            return
        #----------------------------------------------------------------------------
        
        #CEA Initialization----------------------------------------------------------
        card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=30.0
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
        add_new_fuel('IPA70', card) 
        #Define the CEA object
        C = CEA_Obj(oxName = self.oxidizerName, 
                    fuelName = 'IPA70', 
                    cstar_units='m/s', 
                    pressure_units='Pa', 
                    temperature_units='K', 
                    sonic_velocity_units='m/s', 
                    specific_heat_units='J/kg-K'
                    )
        #----------------------------------------------------------------------------
        gamma = C.get_Throat_MolWt_gamma(Pc = self.p_c, MR = self.r_of, eps = eps, frozen = 1)[1]    #gamma at throat
        #----------------------------------------------------------------------------
        
        #MOC Initialization----------------------------------------------------------
        w_max = float(0.5*self.getNu(M_e, gamma))                   #Max wall angle
        alpha_vals = np.linspace(0, w_max, self.N_theta+1)[1:]        #Array of turning vals
        #K- = alpha at throat
        #----------------------------------------------------------------------------

        #Initialize Matrices---------------------------------------------------------
        n = self.N_theta                                                                                    #Number of Rays
        N = int(n*(n+1)/2) + 1                                                                              #Number of Nodes
        #Center index matrix
        index = 1
        centerindex = [1]

        for i in range(n-1):
            diff = n-i
            index = index + diff
            centerindex.append(index)

        #Top Edge index matrix
        topedge = []

        for c in centerindex:
            if c == 0:
                continue
            
            topedge.append(c-1)
        topedge.append(centerindex[-1])
        topedge = np.array(topedge)

        #Data matrix
        #array([[Node#, x, y, theta, nu, mu, K+, K-, Ray#],...])
        Data = np.zeros((N,9)).astype(float)
        ray = n
        count = 0

        for node in range(N):
            Data[node, 0] = node
            if node == 0:
                continue

            Data[node, -1] = ray
            #When count is same as ray, decrease ray by one and reset count to get correct ray allocation
            count += 1
            if count == ray:
                ray -= 1
                count = 0
        Data[0] = np.array([0,0,rstar,0,0,0,0,0,0])

        #Initialize Adjecent Matrix
        #1 = positive characteristic from the node
        #-1 = Negative characteristic from the node
        #2 = Center, use both characteristic from the node
        Adj = np.zeros((N,N)).astype(int)

        for node in range(N):
            ray = Data[node, 8]
            #Skip first node (Top Corner)
            if node == 0:
                continue
            #Make adjecent node = 2 for center node
            if node in centerindex:
                if node - ray < 0:
                    Adj[node,0] = 2
                    continue
                Adj[node,node - int(ray)] = 2
                continue
            #Positive Characteristic originates from node index - 1
            Adj[node,node - 1] = 1
            Adj[node, -1] = 0
            #Negative Characteristic originates from node - ray
            if node - ray < 0:
                Adj[node,0] = -1
                continue
            Adj[node,node - int(ray)] = -1
        #----------------------------------------------------------------------------

        #Main Loop-------------------------------------------------------------------
        for node in range(N):
            print(node)
            print(Data)
            #Edge Case: Node 0
            if node == 0:
                continue    #Skip node 0 (Throat)
            
            #Edge Case: Row n
            elif Data[node, 8] == n:
                #Edge Case: Node 1
                if node == 1:
                    alpha = alpha_vals[0]
                    theta_new, nu_new = 0, 2*alpha                                              #theta, nu
                    mu_origin, mu_new = self.getMu(alpha, gamma), self.getMu(nu_new, gamma)     #mu
                    K_neg_new, K_pos_new = self.getnewK(nu_new, theta_new)                      #K-, K-
                    
                    m_neg = np.tan(alpha - mu_origin)
                    x_new, y_new = -(rstar/m_neg), 0
                    print(x_new, y_new)
                    Data = self.updateData(node, x_new, y_new, theta_new, nu_new, mu_new, K_pos_new, K_neg_new, Data)
                    continue
                
                alpha = alpha_vals[node - 1]
                origin_pos = np.where(Adj[node] == 1)

                K_pos, K_neg = Data[origin_pos, 6], alpha

                theta_new, nu_new = self.getNewThetaNu(K_pos, K_neg)        #theta, nu
                mu_new = self.getMu(nu_new, gamma)
                K_neg_new, K_pos_new = self.getnewK(nu_new, theta_new)      #K-, K+

                theta_pos, mu_pos = Data[origin_pos, 3].item(), Data[origin_pos, 5].item()
                x_pos, y_pos = Data[origin_pos, 1].item(), Data[origin_pos, 2].item()
                mu_neg = self.getMu(alpha, gamma)
                m_pos, m_neg = np.tan(mu_pos + theta_pos).item(), np.tan(mu_neg - alpha).item()
                print(m_pos, m_neg, x_pos, y_pos)                           #Debug
                eqn = np.array([[-m_pos, 1],[-m_neg, 1]])
                sol = np.array([y_pos - m_pos*x_pos, rstar])
                xy = np.linalg.solve(eqn, sol)
                x_new, y_new = xy[0], xy[1]                                 #x, y
                print(x_new, y_new)
                self.updateData(node, x_new, y_new, theta_new, nu_new, mu_new, K_pos_new, K_neg_new, Data)
                continue
            
            #Edge Case: center nodes
            elif node in centerindex:
                #Find node where characteristic line originates
                origin = np.where(Adj[node] == 2)[0][0]
                theta_origin, nu_origin = Data[origin, 6], Data[origin, 7]
                mu_origin = self.getMu(nu_origin, gamma)
                #Find theta, nu, mu, K+, K-
                theta_new, nu_new = 0, nu_origin - theta_origin             #theta, nu
                mu_new = self.getMu(nu_new, gamma)                          #mu
                K_neg_new, K_pos_new = self.getnewK(theta_new, mu_new)      #K-, K+

                x_origin, y_origin = Data[origin, 1], Data[origin, 2]
                m_neg = np.tan(theta_origin - mu_origin)
                x_new, y_new = x_origin - (y_origin/m_neg), 0               #x,y
                print(x_new, y_new)
                self.updateData(node, x_new, y_new, theta_new, nu_new, mu_new, K_pos_new, K_neg_new, Data)
                continue
            
            origin_pos = np.where(Adj[node] == 1)[0][0]
            origin_neg = np.where(Adj[node] == -1)[0][0]
            
            x_new, y_new = self.getxy(Data, origin_pos, origin_neg)     #x,y

            K_pos, K_neg = Data[origin_pos, 6], Data[origin_pos, 7]

            theta_new, nu_new = self.getNewThetaNu(K_pos, K_neg)        #theta, nu
            mu_new = self.getMu(nu_new, gamma)                          #mu
            K_neg_new, K_pos_new = self.getnewK(nu_new, theta_new)      #K-, K+
            print(x_new, y_new)
            self.updateData(node, x_new.item(), y_new.item(), theta_new, nu_new, mu_new, K_pos_new, K_neg_new, Data)

        x_plot = Data[:,1]
        y_plot = Data[:,2]

        plt.scatter(x_plot, y_plot)
        plt.show()
