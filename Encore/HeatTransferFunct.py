import numpy as np

def RthFin(h,kf,L,finw,dx):

    #Assuming fin with insulated tip 

    #h = heat transfer coeff from DB
    #kf = thermal conductivity of fluid
    #L = height of fin
    #finw = width of fin
    #dx = depth of channel into page
    #P = perimeter of fin

    #NOTE: P used to be 2*(finw+dx). However, in the actual derivation for the thermal resistance of a fin, P originates in the convection term to split up the surface area exposed to convection into P along the length of the fin L. Since our fin is only exposed to the fluid on the dx side, this is a more correct definition of "perimeter"

    A = finw*dx
    P = 2*(dx)
    m = np.sqrt((h*P/(kf * A)))

    return( 1/(np.tanh(m*L) * (h*P*kf*A)**0.5) )

def RthBW(kc,d,a,tBW,dx,n_channels, fin_width):

    #Thermal resistance of a cylinder - cond 

    #kc = thermal conductivity of chamber
    #d = chamber diameter
    #tBW = thickness of boundary wall
    """
    r1 = d/2
    r2 = r1+tBW
    num = np.log(r2/r1)
    denom = 2*np.pi*dx*kc

    return(num*n_channels/(denom))
    """    
    RthBW = tBW/(kc * (a + fin_width) * dx)
    return RthBW

def RthConv(h,wc,dx):

    #h = heat transfer coeff
    #wc = width of channel
    #dx = depth of channel into page

    A = wc*dx
    return(1/(h*A))

def calculate_kc(T_ref1, T_ref2):
    #write a function to calculate thermal conductivity of inconel 718 at avg of T2, T3
    # https://iopscience.iop.org/article/10.1088/1742-6596/1382/1/012175/pdf

    T = (T_ref1+T_ref2)/2

    Tlis = [298, 400, 500, 600, 700, 800, 1100, 1200, 1300, 1400]
    klis = [9.94, 11.59, 13.24, 14.91, 16.61, 18.34, 22.72, 23.61, 24.47, 25.32]

    TK_table = [[Tlis[i], klis[i]] for i in range(len(klis))]

    # Below range
    if T <= Tlis[0]:
        #print("Temp below k val range!")
        return klis[0]

    # Above range
    if T >= Tlis[-1]:
        #print("Temp above k val range!")
        return klis[-1]

    # Linear interpolation
    for i in range(len(TK_table) - 1):
        T1, k1 = TK_table[i]
        T2, k2 = TK_table[i + 1]

        if T1 <= T <= T2:
            return k1 + (k2 - k1) * (T - T1) / (T2 - T1)



def pran(cp, mu, k): 
    """
    cp = specific heat 
    mu = dynamic viscosity 
    k = thermal conductivity 

    returns Prandtl Num
    """

    Pr = (cp * mu) / k
        
    return Pr


def Re(rho, v, L, mu):
    """
    rho = denisty 
    v = velocity 
    L = characterisitc length 
    mu = dynamic viscosity 

    returns Re
    """

    Re = (rho * v * L) / mu
    
    return Re 


def h_bartz(T_hw, T_s, gamma, M, D_star, mu, cp, Pr, P_c, c_star, rad, A_star, A):
    """
    T_hw, temp of hot wall 
    T_s, stag temp
    gamma, ratio of sh
    M, Mach num
    D_star, diameter at throat 
    mu, viscosity of gas 
    cp, specific heat of gas
    Pr, prandtl num of gas
    P_c, chamber pressure 
    c_star, characterisitc vel
    rad, radius of curv at throat
    A_star, throat area 
    A, current areaa
    """

    sigma = 1 / ((0.5 * (T_hw/T_s) *(1 + ((gamma-1)/2)*M**2) + 0.5)**0.68 * (1+((gamma-1)/2)*M**2)**0.12)
    h_bartz = ((0.026 / D_star**0.2) * ((mu**0.2 * cp)/ Pr**0.6) * (P_c / c_star)**0.8 * (D_star / rad)**0.1) * (A_star / A)**0.9 * sigma

    return h_bartz

def calc_velocity(mdot, rho, a, b):
    """
    mdot = mass flow rate 
    a = width of channel 
    b = height of channel 

    returns velocity of fluid in channel
    """

    #print(f"mdot: {mdot}")

    A = a*b

    v = mdot/(rho*A)

    return v

def update_temp(T_i, q, mdot, cp):
    """
    Uses q = mcdT to get the next fluid temp T_inf(i+1)
    
    P_i = temp of current cell 
    q = heat transfer rate 
    mdot = mass flow rate in chan 
    cp = specific heat (isobaric)

    returns T_o -> outlet temp that sets the fluid temp of the next cell 
    """
    
    T_o = T_i + (q / (mdot * cp))
    
    return T_o

def update_press(P_i, f, rho, v, L, Dh):
    """
    NOTE: Only calcs major losses from Darcy - Wbach

    P_i = pressure in curr cell 
    f  = friction factor
    rho = density 
    v = velocity
    L = lenght of cell in axial dir
    Dh = hydraulic diameter 

    returns P_0 Pressure out and into next cell 
    """

    dp1 = (f * rho * v**2 * L)/(2*Dh)

    P_o = P_i - dp1

    return P_o

def hCoolant(mu, kf, cp, rho, v, a, b, L):
    #Variable correlation based on Reynolds and Prandtl numbers

    #mu = dynamic viscosity of fluid
    #kf = thermal conductivity of fluid
    #cp = specific heat const pressure of fluid
    #rho = fluid density
    #v = fluid velocity
    #a,b = width and height of channel

    Pr = cp * mu/kf
    A = a*b  #cross sectional area
    P = 2*(a+b)
    Dh = 4 * A/P
    Re = rho * v * Dh / mu

    if Re < 2300:
        #Hausen correlation for laminar flow
        Nu = 3.66 + (0.0668 * Re * Pr *(Dh/L))/(1 + 0.04 * (Re * Pr *(Dh/L))**(2/3))

    elif Re > 10000:
        #Dittus-Boelter correlation for turbulent flow
        if 0.6 <= Pr <= 160:
            Nu = 0.023* Re**0.8 * Pr**0.4
        else:
            raise ValueError(f"Pr number of {Pr} is out of range, use different correlation")

    elif Re > 3000:
        #Gnielinski's simplified correlations
        if 0.6 <= Pr <= 1.5:
            Nu = 0.0214*(Re**0.8-100)*Pr**0.4
        if 1.5 <= Pr <= 500:
            Nu = 0.012*(Re**0.87-280)*Pr**0.4
        else:
            raise ValueError(f"Pr number of {Pr} is out of range, use different correlation")


    h = Nu * kf/Dh

    return(h)