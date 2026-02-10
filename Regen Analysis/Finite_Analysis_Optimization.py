import numpy as np
import sympy as sp
import time as time
import matplotlib.pyplot as plt
from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj

class FiniteAnalysis:
    def __init__(self, 
                 x_0=0, x_1=0.852, x_2=1.663, x_t=1.426, L_n=3.5, L_w=0.25, L_c=0.25, Dstar=1.446, rc=1, #[in]
                 cp_c=2604.4, cp_g=3000, cp_w = 2604.4, rho_c = 858, rho_w = 8960, k_w = 401, prandtl_g=0.867, omega=0.6,
                 r_of=1.3, p_c=300, p_e = 101325, mdot_total = 2, Thrust=2500, oxidizerName="LOX",
                 T0 = 298.15, Nx = 1000, Ntheta = 1000, t_total = 5,
                 h_c = 1.5e4,
                 get_image = 0.1,
                 Tc_want = True, Tw_want = True, Twh_want = True, Twc_want = True,
                 Tc_crit = 360, Tw_crit = 475, isp_target = 1.1
                 ):
        
        #See spreadsheet "List of Input Parameters" for detailed Description
        #Geometric parameters-------------------------------------------------------
        self.x_0 = x_0*0.0254                                       #[m]      
        self.x_1 = x_1*0.0254                                       #[m]          
        self.x_2 = x_2*0.0254                                       #[m]              
        self.x_t = x_t*0.0254                                       #[m]
        self.L_n = L_n*0.0254                                       #[m]
        self.L_w = L_w*0.0254                                       #[m]
        self.L_c = L_c*0.0254                                       #[m]        
        self.Dstar = Dstar*0.0254                                   #[m]        
        self.Astar = np.pi*(self.Dstar/2)**2                        #[m^2]
        self.rc = rc*0.0254                                         #[m]
        #Thermal Parameters----------------------------------------------------------
        self.r_of = r_of                                            #[-]
        self.cp_c = cp_c                                            #[J/kg-K]
        self.cp_g = cp_g                                            #[J/kg-K]
        self.cp_w = cp_w                                            #[J/kg-K]        
        self.rho_c = rho_c                                          #[kg/m^3]
        self.rho_w = rho_w                                          #[kg/m^3]
        self.k_w = k_w                                              #[W/m-K]
        self.h_c = h_c                                              #[W/m^2-K]
        self.prandtl_g = prandtl_g                                  #[-]
        self.omega = omega                                          #Approx, use 0.6
        #CEA Parameters--------------------------------------------------------------
        self.mdot_total = mdot_total                                #[kg/s]
        self.mdot_c = (self.r_of/(self.r_of+1))*self.mdot_total     #[kg/s]
        self.Thrust = Thrust                                        #[N]
        self.p_c = p_c*6894.76                                      #[Pa]
        self.p_e = p_e                                              #[Pa]
        self.oxidizerName = oxidizerName                            #str
        #FEA Parameters--------------------------------------------------------------
        self.T0 = T0                                                #[K]
        self.Nx = Nx                                                #[-]
        self.Ntheta = Ntheta                                        #[-]
        self.t_total = t_total                                      #[s]
        self.get_image = get_image                                  #[s]
        self.Tw_want = Tw_want                                      #bool
        self.Tc_want = Tc_want                                      #bool
        self.Twh_want = Twh_want                                    #bool
        self.Twc_want = Twc_want                                    #bool
        self.Tc_crit = Tc_crit                                      #[K]
        self.Tw_crit = Tw_crit                                      #[K]
        self.isp_target = isp_target                                #[-]
        #Derived parameters----------------------------------------------------------
        self.dx = self.L_n / self.Nx                                #[m]
        self.dtheta = np.pi / self.Ntheta                           #[rad]
        self.x = np.linspace(0, self.L_n, self.Nx)                  #[m]
        self.theta = np.linspace(0, np.pi, self.Ntheta)             #[rad]
        self.t = np.linspace(0, self.t_total, self.Nx)              #[s]
        #----------------------------------------------------------------------------

        #CEA Initialization
        #Create new fuel IPA70-------------------------------------------------------
        card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
        h,cal=-65133.     t(k)=298.15   rho=0.786
        oxid water H 2.0 O 1.0  wt%=30.0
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
        #retrieve eps----------------------------------------------------------------
        self.eps = C.get_eps_at_PcOvPe(self.p_c, r_of, PcOvPe = self.p_c/self.p_e)
        #retrieve gamma--------------------------------------------------------------
        self.gamma = C.get_Chamber_MolWt_gamma(self.p_c, self.r_of, self.eps)[1]
        #retrieve cstar--------------------------------------------------------------
        self.cstar = C.get_Cstar(self.p_c, self.r_of)
        #retrieve T0-----------------------------------------------------------------
        self.T0_comb = C.get_Tcomb(self.p_c, self.r_of)
        #retrieve nominal Isp--------------------------------------------------------
        self.isp_nominal = C.get_Isp(self.p_c, self.r_of, self.eps)
        #----------------------------------------------------------------------------
        
    def DisplayParameters(self):
        print("INPUT PARAMETERS")
        print("-Geometric Parameters-------------")
        print(f"x_0 = {self.x_0} [m]")
        print(f"x_1 = {self.x_1} [m]")
        print(f"x_2 = {self.x_2} [m]")
        print(f"x_t = {self.x_t} [m]")
        print(f"L_n = {self.L_n} [m]")
        print(f"L_w = {self.L_w} [m]")
        print(f"L_c = {self.L_c} [m]")
        print(f"Dstar = {self.Dstar} [m]")
        print(f"Radius of curvature = {self.rc} [m]")
        print("-Thermal Parameters-------------")
        print(f"Specific heat of coolant = {self.cp_c} [J/kg-K]")
        print(f"Specific heat of combustion gas = {self.cp_g} [J/kg-K]")
        print(f"Specific heat of wall = {self.cp_w} [J/kg-K]")
        print(f"Density of coolant = {self.rho_c} [kg/m^3]")
        print(f"Density of wall = {self.rho_w} [kg/m^3]")
        print(f"Conductivity of wall = {self.k_w} [W/m-K]")
        print(f"Coeffecient of heat transfer of coolant = {self.h_c} [W/m^2-K]")
        print(f"Prandtl number of combustion gas = {self.prandtl_g} [-]")
        print(f"Density heat of coolant = {self.rho_c} [kg/m^3]")
        print(f"Omega = {self.omega} [-]")
        print("-CEA Parameters-------------")
        print(f"O/F Ratio = {self.r_of}")
        print(f"Chamber Pressure = {self.p_c} [Pa]")
        print(f"Exit pressure = {self.p_e} [Pa]")
        print(f"Total Mdot = {self.mdot_total} [kg/s]")
        print(f"Coolant Mdot = {self.mdot_c} [kg/s]")
        print(f"Thrust = {self.Thrust} [N]")
        print(f"Oxidizer = {self.oxidizerName}")
        print("-FEA Parameters-------------")
        print(f"Initial temperature = {self.T0} [K]")
        print(f"# of discretized elements in x-direction = {self.Nx} [-]")
        print(f"# of discretized elements in tehta-direction = {self.Ntheta} [-]")
        print(f"Total burn time = {self.t_total} [s]")
        print(f"Interval of image output = {self.get_image} [s]")
        print("-From RocketCEA:------------------")
        print(f"Expansion Ratio = {self.eps}")
        print(f"Gamma = {self.gamma}")
        print(f"C* = {self.cstar} [m/s]")
        print(f"Chamber Temperature = {self.T0_comb} [K]")
        print("-END------------------------------")
        print("")

    def NozzleRadius(self, x):
        #define contour angles
        alpha = np.radians(35)
        beta = np.radians(13.719)
        
        #convert to gradient
        ma = np.tan(alpha)
        mb = np.tan(beta)
        
        #Define geometric constraints
        x_0 = self.x_0
        x_1 = self.x_1
        x_2 = self.x_2
        x_3 = self.L_n
        rc = self.rc
        
        #Define nozzle geometry
        if x>=x_0 and x<=x_1:
            return float((1.501*0.0254) - ma*x)
        elif x>x_1 and x<=x_2:
            return float((1.723*0.0254) - np.sqrt(rc**2-((x-(1.426*0.0254))**2)))
        elif x>x_2 and x<=x_3:
            return float((1.2*0.0254) + mb*(x-(3.5*0.0254)))

        #evaluate the nozzle radius at the given x
        #return r.evalf(subs={xn: x})

    def NozzleCrossArea(self, x):
        r = self.NozzleRadius(x)
        A = np.pi * (r**2)

        return A

    def Mach(self, x):
        #Define constants
        A = self.NozzleCrossArea(x)
        Astar = self.Astar
        g = self.gamma
        xt = self.x_t
        
        #Check for invalid area ratio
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
        #Define constants
        T0 = self.T0_comb
        M = self.Mach(x)
        gamma = self.gamma

        #Define equation
        Tg = T0/(1+(((gamma-1)/2)*(M**2)))
        return Tg

    def BartzHeatCoefficient(self, Tg, Tw_h, mew, Mach, crossA):
        #Define constants
        A = crossA
        M = Mach
        omega = self.omega
        Dstar = self.Dstar
        Astar = self.Astar
        cpc = self.cp_g
        prandtl = self.prandtl_g
        p_c = self.p_c
        rc = self.rc
        gamma = self.gamma
        cstar = self.cstar
        
        #Define sigma
        sigma = ( 
        ((0.5 * (Tw_h/Tg) * (1+((gamma-1)/2)*(M**2)) + 0.5)**0.68-(omega*0.2) *
        (1+(gamma/2)*(M**2))**(omega*0.2))**-1
        )
        
        #Define h
        h = ( 
        (0.026/(Dstar)**0.2) * 
        ((mew**0.2)*cpc)/(prandtl**0.6) *
        ((p_c/cstar)**0.8) *
        ((Dstar/rc)**0.1) * 
        ((Astar/A)**0.9) * 
        sigma
        )

        return h

    def save_temp_plot(self, t: float, array, title: str, param: str, fn: str, folder: str):
        #Define constraints------------------------------------------------------------------------------------------------
        Tc_crit = self.Tc_crit
        Tw_crit = self.Tw_crit
        dtheta = self.dtheta
        dx = self.dx

        #Evaluate max values and coordinates-------------------------------------------------------------------------------
        max_val = np.max(array)
        max_idx = np.unravel_index(np.argmax(array), array.shape)
        theta_idx, x_idx = max_idx
        theta_coord = theta_idx*dtheta
        x_coord = x_idx*dx

        #Plot heatmap------------------------------------------------------------------------------------------------------
        plt.figure(figsize = (5,4))
        extent = [0, self.L_n, np.pi, 0]
        if (title == 'Average Coolant Temperature'):
            plt.imshow(array, cmap = 'plasma', vmin = 298, vmax = 370, extent = extent, origin = 'upper', aspect = 'auto')
            plt.contour(array, levels = [Tc_crit], colors = 'white', linewidths = 1, extent = extent) 
        else:
            plt.imshow(array, cmap = 'plasma', vmin = 298, vmax = 650, extent = extent, origin = 'upper', aspect = 'auto')
            plt.contour(array, levels = [Tw_crit], colors = 'white', linewidths = 1, extent = extent)  
            
        plt.scatter(x_coord, theta_coord, color = "white", s = 20, edgecolors = 'black', zorder = 3)
        plt.text(0.007, 0, f'{max_val:.1f} K', color = 'white', fontsize = 8, weight = 'bold', zorder = 4)
        
        plt.axvline(self.x_t, color = 'black', linestyle = '--', linewidth = 1.5, label = 'Throat')
        plt.colorbar(label = param)
        plt.title(f'{title} at t={t:.3f} s')
        plt.xlabel('Axial Position (m)')
        plt.ylabel('Theta (rad)')
        plt.legend(loc = 'upper right')
        plt.savefig(f'{folder}/{fn}_frame_t_{t:.3f}.png')
        plt.close()

    def initialize_arr(self):
        #Define constraints
        Nx = self.Nx
        Ntheta = self.Ntheta
        T0 = self.T0
        dx = self.dx
        dtheta = self.dtheta
        L_c = self.L_c
        L_w = self.L_w
        rho_c = self.rho_c
        rho_w = self.rho_w
        
        #Initialize matrices----------------------------------------------------------------
        self.Tw_init = np.full((Ntheta, Nx), T0)          #Average wall temp [K]
        self.Twc_init = np.full((Ntheta, Nx), T0)         #Cold wall temp [K]
        self.Twh_init = np.full((Ntheta, Nx), T0)         #Hot wall temp [K]
        self.Tc_init = np.full((Ntheta, Nx), T0)          #Average coolant temp [K]
        #new_c = np.full(Nx, T0)                 #Coolant temp at inlet [K]
        self.Tg = np.zeros((Ntheta, Nx))             #Combustion gas temp [K]
        self.crossA = np.zeros((Ntheta, Nx))         #Cross area of nozzle [m^2]
        self.mew = np.zeros((Ntheta, Nx))            #Dynamic viscosity of combustion gas [Pa-s]
        self.Mach = np.zeros((Ntheta, Nx))           #Mach of combustion gas [Ma]
        self.hg_init = np.zeros((Ntheta, Nx))             #Heat transfer coefficient at hot wall [W/m^2-K]
        self.r = np.zeros((Ntheta, Nx))              #Nozzle radius [m]
        self.dA_wc = np.zeros((Ntheta, Nx))          #Discretized surface area of cold wall [m^2]
        self.dA_wh = np.zeros((Ntheta, Nx))          #Discretized surface area of hot wall [m^2]
        self.dm_c = np.zeros((Ntheta, Nx))           #Discretized mass of coolant [kg]
        
        #Fill empty arrays with Constants---------------------------------------------------
        for x in range(0,Nx):
            self.Tg[:,x] = self.GasTemp(x*dx)    
            self.crossA[:,x] = self.NozzleCrossArea(x*dx)
            self.mew[:,x] = self.mew(x*dx)
            self.Mach[:,x] = self.Mach(x*dx)
            self.r[:,x] = self.NozzleRadius(x*dx)
            self.dm_c[:,x] = L_c*rho_c*dx*(self.NozzleRadius(x*dx)+L_w)*dtheta
            self.dA_wc[:,x] = dx*(self.NozzleRadius(x*dx)+L_w)*dtheta
            self.dA_wh[:,x] = dx*self.NozzleRadius(x*dx)*dtheta

        for i in range(Ntheta):
            for j in range(Nx):
                self.hg_init[i,j] = self.BartzHeatCoefficient(self.Tg[i,j], self.Twc[i,j], self.mew[i,j], self.Mach[i,j], self.crossA[i,j])
        self.dm_w = ((self.dA_wc+self.dA_wh)/2)*L_w*rho_w 
        print("Arrays Initialized!")
    
    def reset_arr(self, Tw, Tc, Twh, Twc, hg):
        Tw = self.Tw_init
        Tc = self.Tc_init
        Twh = self.Twh_init
        Twc = self.Twc_init
        hg = self.hg_init
        print("Arrays Reset")
        return Tw, Tc, Twh, Twc, hg

    def Compute_Transient(self):
        print("OPTIMIZATION STUDY STARTED")
        self.DisplayParameters()
        #Define known constraints-----------------------------------------------------------
        L_w = self.L_w
        L_c = self.L_c
        cp_w = self.cp_w
        cp_c = self.cp_c
        kw = self.k_w        
        Nx = self.Nx 
        Ntheta = self.Ntheta
        t_total = self.t_total
        hc = self.h_c
        mdot_c = self.mdot_c
        T0 = self.T0
        get_image = self.get_image
        isp_target = self.isp_target
        isp_nominal = self.isp_nominal
        Tw_crit = self.Tw_crit
        Tw_want = self.Tw_want
        Tc_want = self.Tc_want
        Twh_want = self.Twh_want
        Twc_want = self.Twc_want
        
        #Initialize increment parameters----------------------------------------------------
        t = 0
        step = 0
        iteration = 0
        outlet_temp = []
        isp_iter = []
        isp_increase = 1
        Tw_max = 1000
        
        #Initialize arrays------------------------------------------------------------------
        self.initialize_arr()
        #Variable arrays
        Tw = self.Tw_init
        Tc = self.Tc_init
        Twh = self.Twh_init
        Twc = self.Twc_init
        hg = self.hg_init
        #Constant arrays
        Tg = self.Tg
        dm_c = self.dm_c
        dm_w = self.dm_w
        dA_wh = self.dA_wh
        dA_wc = self.dA_wc
        Mach = self.Mach
        mew = self.mew
        crossA = self.crossA

        #Define dt and step number to output image------------------------------------------
        dt = (dm_c[Ntheta-1,:].sum())/(0.5*mdot_c)
        print(f"Descritized time = {dt} s")
        image_step = int(get_image/dt)
        n_steps = t_total // dt
        step_time = time.time()
        start_time = time.time()
        step_time_list = []
        
        #Optimization Loop---------------------------------------------------
        while isp_increase < isp_target and Tw_max > Tw_crit:
            #Open .csv file to record results---------------------------------------------------
            with open('Data.csv', 'w') as f:
                f.write("Time (s),Outlet Temperature (K),Isp (m/s)\n")
                
                #Transient analysis loop--------------------------------------------------------
                while t <= t_total:
                    #Save heatmap of average wall temperature at desired step-------------------
                    if step % image_step == 0:
                        if Tw_want:
                            self.save_temp_plot(t, Tw, 'Average Wall Temperature', 'Temperature (K)', 'Tw', 'Tw')
                        if Tc_want:
                            self.save_temp_plot(t, Tc, 'Average Coolant Temperature', 'Temperature (K)', 'Tc', 'Tc')
                        if Twh_want:
                            self.save_temp_plot(t, Twh, 'Hot Wall Temperature', 'Temperature (K)', 'Twh', 'Twh')
                        if Twc_want:
                            self.save_temp_plot(t, Twc, 'Cold Wall Temperature', 'Temperature (K)', 'Twc', 'Twc')

                    #Record outlet coolant bulk temp, Isp and time------------------------------
                    outlet_temp = (Tc[Ntheta-1, :]*dm_c[Ntheta-1,:]).sum()/dm_c[Ntheta-1,:].sum()
                    card = f"""
                    fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
                    h,cal=-65133.     t(k)={outlet_temp}   rho=0.786
                    oxid water H 2.0 O 1.0  wt%=30.0
                    h,cal=-68308.  t(k)={outlet_temp} rho,g/cc = 0.9998
                    """
                    add_new_fuel('IPA70_t', card) 
                    Isp_analysis = CEA_Obj(oxName = self.oxidizerName, 
                        fuelName = 'IPA70_t', 
                        cstar_units='m/s', 
                        pressure_units='Pa', 
                        temperature_units='K', 
                        sonic_velocity_units='m/s', 
                        specific_heat_units='J/kg-K'
                        )
                    Isp_t = Isp_analysis.get_Isp(Pc = self.p_c, MR = self.r_of, eps = self.eps)
                    f.write(f"{t:.3f},{outlet_temp:.3f},{Isp_t:.3f}\n")
                    isp_iter.append(Isp_t)

                    #Compute heat fluxes--------------------------------------------------------
                    qwh = hg * (Tg - Twh)
                    qwc = hc * (Twc - Tc)
                    qw_mid = (qwh + qwc) / 2
                    
                    #Compute qdot---------------------------------------------------------------
                    qdot_wh = qwh * dA_wh
                    qdot_wc = qwc * dA_wc
                    qdot_w = qdot_wh - qdot_wc
                    
                    #Compute Temp Changes-------------------------------------------------------
                    #Update ave wall temp
                    dT_w = (qdot_w*dt)/(cp_w*dm_w)
                    Tw = Tw + dT_w
                    #Update coolant Temp
                    dT_c = (qdot_wc*dt)/(cp_c*dm_c)
                    Tc = Tc + dT_c
                    #Update hot wall/cold wall temps
                    s_half = -qw_mid/kw
                    diff = (s_half*L_w)/2
                    Twh = Tw - diff
                    Twc = Tw + diff

                    #Update heat transfer coeffecient for new temps-----------------------------
                    for i in range(Ntheta):
                        for j in range(Nx):
                            hg[i,j] = self.BartzHeatCoefficient(Tg[i,j], Twh[i,j], mew[i,j], Mach[i,j], crossA[i,j])

                    #Delete bottom row and add coolant with T0 at top---------------------------
                    new_c = np.full(Nx, T0)
                    Tc[1:,:] = Tc[:-1,:]
                    Tc[0,:] = new_c

                    #Print status---------------------------------------------------------------
                    t_elapsed = time.time() - start_time
                    step_elapsed = time.time() - step_time
                    step_time_list.append(step_elapsed)
                    total_estimate = np.mean(step_time_list) * (n_steps-step)
                    step_time = time.time()

                    print("---------------------------------")
                    print(f"Transient Time: {t:.2f} s / {t_total} s")
                    print(f"Step # {step} / {n_steps}")
                    print(f"Elapsed Time: {t_elapsed:.2f}")
                    print(f"Estiamted Time Remaining: {total_estimate:.2f} s")

                    #Increment variables--------------------------------------------------------
                    t += dt
                    step += 1
            
            #Evaluate performance variables after each iteration--------------------------------
            isp_increase = np.mean(isp_iter)/isp_nominal
            Tw_max = Tw.max()
            iteration += 1
            print(f"Iteration:{iteration}")
            print(f"Current Isp increase: {isp_increase:.3f}")
            print(f"Current max wall temperature: {Tw_max} [K]")

            #Some sort of two variable optimization algorithm

            #Status update
            t_elapsed = time.time() - start_time
            print(f"Total time elapsed: {t_elapsed}")
            #Reset variable arrays------------------------
            self.reset_arr(Tw, Tc, Twh, Twc, hg)
    
        print("---------------------------------")
        print("Optimization Complete!")
        print(f"Optimized wall thickness: {L_w} [m]")
        print(f"Optimized coolant void thickness: {L_c} [m]")
        print(f"Resultant Isp Increase: {isp_increase}")
        print(f"Resultant max wall temperature: {Tw_max} [K]")