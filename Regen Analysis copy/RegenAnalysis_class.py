import numpy as np
from rocketcea.cea_obj_w_units import CEA_Obj
import sympy as sp
import matplotlib.pyplot as plt

class RegenAnalysis:

    def __init__(self, x0=0, x1=0.852, x2=1.663, x3=3.5,
                 p_c=300, p_e = 0.9, r_of=1.3, Dstar=1.446, rc=1,
                 cpc=3000, cpp = 2604.4, tw = 500, prandtl=0.867, omega=0.6,
                 Thrust=2500, oxidizerName="LOX", fuelName="Isopropanol"
                 ):
        self.x0           = x0                  #[m]
        self.x1           = x1 * 0.0254         #[m]
        self.x2           = x2 * 0.0254         #[m]
        self.x3           = x3 * 0.0254         #[m]
        self.xt           = 1.426*0.0254        #[m]
        self.p_c          = p_c * 6894.76       #[Pa]
        self.p_e          = p_e * 100000        #[Pa]
        self.r_of         = r_of                #ToDo: Check wih FIS/Engine
        self.Dstar        = Dstar * 0.0254      #[m]
        self.rc           = rc * 0.0254         #[m]
        self.Astar        = np.pi*(self.Dstar/2)**2  #[m^2]
        self.cpc          = cpc                 #[J/kg-K]
        self.cpp          = cpp                 #[J/kg-K]
        self.tw           = tw                  #[K]
        self.prandtl      = prandtl             #[]
        self.omega        = omega               #Approx, use 0.6
        self.mdot         = 2.6/2.3
        self.Thrust       = Thrust              #[N]
        self.oxidizerName = oxidizerName        #LOX
        self.fuelName     = fuelName            #IPA

        #define the CEA object
        C = CEA_Obj(oxName = self.oxidizerName, fuelName = self.fuelName, cstar_units='m/s', pressure_units='Pa', temperature_units='K', sonic_velocity_units='m/s', specific_heat_units='J/kg-K')
        #retrieve eps
        self.eps = C.get_eps_at_PcOvPe(p_c, r_of, PcOvPe = p_c/p_e)
        #retrieve gamma
        self.gamma = C.get_Chamber_MolWt_gamma(p_c, r_of, self.eps)[1]
        #retrieve cstar
        self.cstar = C.get_Cstar(p_c, r_of)
        #retrieve T0
        self.T0 = C.get_Tcomb(p_c, r_of)

    def DisplayParameters(self):
        print("-INPUT PARAMETERS-----------------")
        print(f"x0 = {self.x0} [m]")
        print(f"x1 = {self.x1} [m]")
        print(f"x2 = {self.x2} [m]")
        print(f"x3 = {self.x3} [m]")
        print(f"Chamber Pressure = {self.p_c} [Pa]")
        print(f"O/F Ratio = {self.r_of}")
        print(f"Throat Diameter = {self.Dstar} [m]")
        print(f"Throat Area = {self.Astar} [m^2]")
        print(f"Throat Contour Radius = {self.rc} [m]")
        print(f"Mdot = {self.mdot:.4f} [kg/s]")
        print(f"Thrust = {self.Thrust} [N]")
        print(f"Oxidizer = {self.oxidizerName}")
        print(f"Fuel = {self.fuelName}")
        print(f"Specific Heat of Exhaust Gas = {self.cpc} [kJ/kg-K]")
        print("-From RocketCEA:------------------")
        print(f"Expansion Ratio = {self.eps}")
        print(f"Gamma = {self.gamma}")
        print(f"C* = {self.cstar} [m/s]")
        print(f"Chamber Temperature = {self.T0} [K]")
        print("-END------------------------------")
        print("")

    def NozzleRadius(self, x):
        #define contour angles
        alpha = np.radians(35)
        beta = np.radians(13.719)
        #convert to gradient
        ma = np.tan(alpha)
        mb = np.tan(beta)
        
        x0 = self.x0
        x1 = self.x1
        x2 = self.x2
        x3 = self.x3
        rc = self.rc

        #define the symbols
        #xn = sp.symbols('x_n')

        #define the nozzle contour
        #r = sp.Piecewise((1.501 - ma*xn, (xn>=x0) & (xn<=x1)), 
                 #(1.723 - sp.sqrt(rc-((xn-1.426)**2)), (xn>x1) & (xn<=x2)), 
                 #(1.2 + mb*(xn-3.5), (xn>x2) & (xn<=x3)))
        
        if x>=x0 and x<=x1:
            return float((1.501*0.0254) - ma*x)
        elif x>x1 and x<=x2:
            return float((1.723*0.0254) - np.sqrt(rc**2-((x-(1.426*0.0254))**2)))
        elif x>x2 and x<=x3:
            return float((1.2*0.0254) + mb*(x-(3.5*0.0254)))

        #evaluate the nozzle radius at the given x
        #return r.evalf(subs={xn: x})

    def NozzleCrossArea(self, x):
        r = self.NozzleRadius(x)
        A = np.pi * (r**2)

        return A

    def NozzleSurfaceArea(self):
        #xn = sp.symbols('x_n')
        #define the nozzle radius
        #r = self.NozzleRadius(xn)
        x0 = self.x0
        x3 = self.x3

        #evaluate the nozzle area
        #A = 2*np.pi * sp.integrate(r, (xn, x0, x3))
       
        #evaluate the nozzle area contacting exhaust gas
        #return A

        x = np.linspace(x0, x3, 10000)
        y = []

        for i in x:
            y.append(self.NozzleRadius(i))

        y = np.array(y)

        A = 2*np.pi*np.trapz(y, x)
        return A

    def Mach(self, x):
        #define constants
        A = self.NozzleCrossArea(x)
        Astar = self.Astar
        g = self.gamma
        xt = self.xt
        
        # Check for invalid area ratio
        area_ratio = A/Astar
        if area_ratio < 1.0:
            raise ValueError(f"Area ratio A/A* = {area_ratio:.4f} < 1.0 is physically impossible")
        
        M = sp.Symbol('M', positive=True)
        eq = sp.Eq(area_ratio, (1/M)*((2/(g+1)*(1+(g-1)*M**2/2))**((g+1)/(2*(g-1)))))

        # Improved initial guess strategy
        if x < xt:
            # Subsonic region - Mach should be < 1
            guesses = [0.1, 0.3, 0.5, 0.7, 0.9]
        else:
            # Supersonic region - Mach should be > 1
            # Estimate based on area ratio using approximate relationship
            if area_ratio < 2:
                guesses = [1.1, 1.3, 1.5]
            elif area_ratio < 5:
                guesses = [1.5, 2.0, 2.5, 3.0]
            else:
                guesses = [2.5, 3.5, 4.5, 6.0]
        
        # Try each guess with error handling
        last_error = None
        for guess in guesses:
            try:
                result = sp.nsolve(eq, M, guess, verify=False, maxsteps=100)
                mval = float(result)
                
                # Verify the solution is reasonable
                if mval > 0 and mval < 10:  # Reasonable Mach number range
                    # Verify it's in the correct regime (subsonic vs supersonic)
                    if (x < xt and mval < 1.1) or (x >= xt and mval > 0.9):
                        return mval
                    elif x >= xt and mval < 1.1:
                        # Wrong regime, try higher guesses
                        continue
                        
            except Exception as e:
                last_error = e
                continue
        
        # If all guesses failed, try a more robust approach
        try:
            # Use a wider search range with finer steps
            if x < xt:
                test_machs = np.linspace(0.01, 0.99, 50)
            else:
                test_machs = np.linspace(1.01, 8.0, 100)
            
            # Find the Mach number that minimizes the residual
            min_residual = float('inf')
            best_mach = None
            
            for test_m in test_machs:
                try:
                    residual = abs(float(eq.subs(M, test_m).lhs - eq.subs(M, test_m).rhs))
                    if residual < min_residual:
                        min_residual = residual
                        best_mach = test_m
                except (ValueError, TypeError, AttributeError):
                    continue
            
            if best_mach is not None and min_residual < 0.01:  # Tolerance for convergence
                return best_mach
                
        except Exception as e:
            last_error = e
        
        # Final fallback - raise informative error
        error_msg = f"Failed to converge for x={x:.6f}, A/A*={area_ratio:.4f}"
        if last_error:
            error_msg += f". Last error: {last_error}"
        raise ValueError(error_msg)

    def mew(self, x):
        mew0 = 0.000056 #[Pa·s] - Dynamic viscosity at reference temperature
        T_0 = 3522.84 #[K] - Reference temperature
        T = self.GasTemp(x)
        S = 800 #[K] Estimate of Sutherland's Constant

        m = mew0 * ((T / T_0)**(3/2)) * ((T_0 + S) / (T + S))
        return m

    def GasTemp(self, x):
        #define constants
        T0 = self.T0
        M = self.Mach(x)
        gamma = self.gamma

        #define equation
        Tg = T0/(1+(((gamma-1)/2)*(M**2)))
        return Tg

    def BartzHeatCoefficient(self, x):
        #define constants
        A = self.NozzleCrossArea(x)
        M = self.Mach(x)
        Tw = self.tw
        Tg = self.GasTemp(x)
        omega = self.omega
        mew = self.mew(x)
        Dstar = self.Dstar
        Astar = self.Astar
        cpc = self.cpc
        prandtl = self.prandtl
        p_c = self.p_c
        rc = self.rc
        gamma = self.gamma
        cstar = self.cstar
        
        #define sigma
        sigma = ( 
        ((0.5 * (Tw/Tg) * (1+((gamma-1)/2)*(M**2)) + 0.5)**0.68-(omega*0.2) *
        (1+(gamma/2)*(M**2))**(omega*0.2))**-1
        )
        
        #define h
        h = ( 
        (0.026/(Dstar)**0.2) * 
        ((mew**0.2)*cpc)/(prandtl**0.6) *
        ((p_c/cstar)**0.8) *
        ((Dstar/rc)**0.1) * 
        ((Astar/A)**0.9) * 
        sigma
        )

        return h

    def HeatTransfer(self):
        """Calculate total heat transfer rate in W"""
        Tw = self.tw
        x0 = self.x0
        x3 = self.x3

        steps = 1000
        x = np.linspace(x0, x3, steps)
        dx = x[1] - x[0]

        Q_total = 0.0
        for xi in x:
            q = self.BartzHeatCoefficient(xi) * (self.GasTemp(xi) - Tw)  # W/m^2                                     # m^2
            dA = 2*np.pi*self.NozzleRadius(xi)*dx
            Q_total += q*dA                                              # W

        return Q_total

    def DeltaT(self):
        #define constants
        Qdot = self.HeatTransfer()
        mdot = self.mdot
        cpc = self.cpc

        dT = Qdot/(mdot * cpc)
        
        # Debug output
        print(f"Delta T = {dT} [K]")
        return 

    def DebugAtOne(self, x = 1.426*0.0254):
        print("-EVALUATION AT x = 0.01[m]-----------")
        print(f"Nozzle r = {self.NozzleRadius(x)}")
        print(f"Nozzle A = {self.NozzleCrossArea(x)}")
        print(f"Nozzle SA = {self.NozzleSurfaceArea()}")
        try:
            mach_val = self.Mach(x)
            print(f"Mach = {mach_val}")
            print(f"P = {self.Pressure(x)}")
            print(f"Mu = {self.mew(x)}")
            print(f"Nozzle GasT = {self.GasTemp(x)}")
            print(f"hg = {self.BartzHeatCoefficient(x)}")
            print(f"Nozzle Heat Transfer = {self.HeatTransfer()}")
            self.DeltaT()
        except Exception as e:
            print(f"ERROR: {e}")
        print("-END-----------------------------------")
    
    def DiagnoseMachConvergence(self, x_start=None, x_end=None, n_points=20):
        """Diagnose Mach number convergence issues across a range of x values"""
        if x_start is None:
            x_start = self.x0
        if x_end is None:
            x_end = self.x3
            
        x_values = np.linspace(x_start, x_end, n_points)
        problematic_points = []
        
        print("=== MACH CONVERGENCE DIAGNOSIS ===")
        print(f"Testing {n_points} points from x={x_start:.6f} to x={x_end:.6f}")
        print("-" * 50)
        
        for i, x in enumerate(x_values):
            try:
                A = self.NozzleCrossArea(x)
                area_ratio = A/self.Astar
                mach = self.Mach(x)
                regime = "Subsonic" if x < self.xt else "Supersonic"
                print(f"Point {i+1:2d}: x={x:.6f}, A/A*={area_ratio:.4f}, M={mach:.4f} ({regime})")
            except Exception as e:
                A = self.NozzleCrossArea(x)
                area_ratio = A/self.Astar
                regime = "Subsonic" if x < self.xt else "Supersonic"
                print(f"Point {i+1:2d}: x={x:.6f}, A/A*={area_ratio:.4f}, FAILED - {e}")
                problematic_points.append((x, area_ratio, str(e)))
        
        print("-" * 50)
        if problematic_points:
            print(f"Found {len(problematic_points)} problematic points:")
            for x, area_ratio, error in problematic_points:
                print(f"  x={x:.6f}, A/A*={area_ratio:.4f}: {error}")
        else:
            print("All points converged successfully!")
        print("=" * 50)
        
        return problematic_points

    def Compute(self):
        Q = self.HeatTransfer()
        md = self.mdot
        cp = self.cpp
        A = self.NozzleSurfaceArea()
        print(f"Qdot={Q:.3e} W")
        print(f"Het FLux={Q/A:.3e} W/m^2")
        print(f"mdot={md:.3e} kg/s")
        print(f"cp={cp:.1f} J/kg-K")
        print(f"mdot*cp={md*cp:.3e}")
        print(f"ΔT={Q/(md*cp):.2f} K")

    def MachPlot(self):
        x = np.linspace(self.x0, self.x3, 1000)
        y = []

        for i in x:
            y.append(self.Mach(i))
        
        plt.plot(x,y)
        plt.grid()
        plt.xlim(0,self.x3)
        plt.xlabel("x [m]")
        plt.ylabel("Mach Number")
        plt.title("Mach Number vs. x")
        plt.legend()
        plt.show()