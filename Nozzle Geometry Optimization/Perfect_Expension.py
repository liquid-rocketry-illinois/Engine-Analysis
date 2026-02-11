import numpy as np
import sympy as sp
import time as time
import matplotlib.pyplot as plt
from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj

class PE:
    def __init__(self, p_c = 350, p_a = 101325, r_of = 1.36, Thrust = 4500.0, mdot = 2.0, oxidizerName = "LOX", Thrust_tol = 0.001,
                N_theta = 50):
        
        #Input Variables------------------------------------------------------------------------------------------------------
        self.p_c = p_c * 6895                                                   #[Pa]
        self.p_a = p_a                                                          #[Pa]
        self.r_of = r_of                                                        #[-]
        self.Thrust = Thrust                                                    #[N]
        self.mdot = 0                                                           #[kg/s]
        self.oxidizerName = oxidizerName                                        #[-]
        self.Thrust_tol = Thrust_tol                                            #[N]
        #Optimization Variables-----------------------------------------------------------------------------------------------
        self.p_e = 0                                                            #[Pa]
        self.v_e = 0                                                            #[m/s]
        self.A_e = 0                                                            #[m^2]
        self.eps = 1                                                            #[-]
        self.T_e = 0                                                            #[K]
        self.ISP = 0                                                            #[s]
        self.Astar = 0                                                          #[m^2]
        self.rstar = 0                                                          #[m]
        self.p_ratio = p_a/p_c                                                  #[-]
        #MOC Variables--------------------------------------------------------------------------------------------------------
        self.N_theta = N_theta                                                  #[-]
        #Error Modes----------------------------------------------------------------------------------------------------------
        self.ISP_Error = False                                                  #[-]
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
        MW, self.gamma = C.get_exit_MolWt_gamma(Pc=self.p_c, MR=self.r_of)   #[-]   
        #retrieve Chamber Temperature------------------------------------------------
        self.T_c = C.get_Tcomb(self.p_c, self.r_of) + 273.15                    #[K]
        self.Tstar = C.get_Temperatures(self.p_c, self.r_of)[1]                 #[K]
        #----------------------------------------------------------------------------

        #Derived Constants
        self.R = 8314.46261815324/MW                                            #[J/kmol-K]

    def DisplayVar(self):
        print(f"Astar = {self.Astar}")
        print(f"rstar = {self.rstar}")
        print(f"R = {self.R}")
        print(f"gamma = {self.gamma}")
        print(f"T_c = {self.T_c}")
        print(f"Tstar = {self.Tstar}")

    def getV(self, M):
        #Define constants
        gamma = self.gamma
        T_c = self.T_c
        R = self.R
        
        #Find Exit Mach
        ratio = (1 + ((gamma-1)/2)*(M**2))**-1
        T_e = ratio * T_c
        self.T_e = T_e
        #print(f"temp ratio = {ratio}")
        return M * np.sqrt(gamma * R * T_e)

    def getPressure(self, M):
        p_c = self.p_c
        gamma = self.gamma

        g1 = (gamma - 1)
        g2 = (0.5*g1*(M**2)) + 1
        exp = -gamma/g1

        return p_c * (g2**exp)

    def getAstar(self):
        t1 = self.p_c/np.sqrt(self.T_c)
        t2 = np.sqrt(self.gamma/self.R)
        t3 = (self.gamma + 1)/2
        e1 = -(self.gamma + 1)/(2*(self.gamma - 1))
        term = t1*t2*(t3**e1)                                            
        self.Astar = self.mdot / term                                          
        self.rstar = np.sqrt(self.Astar/np.pi)

    def getEps(self, M):
        #Define constants
        gamma = self.gamma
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
        gamma = self.gamma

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

    def getMach(self):
        M = sp.symbols('M')
        Eqn = sp.Eq(self.p_ratio, (1 + ((self.gamma-1)/2) * (M**2))**(-self.gamma/(self.gamma-1)))

        sol = sp.solve((M), (Eqn))
        print(sol)
        return