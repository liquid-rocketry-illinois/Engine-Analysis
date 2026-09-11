import numpy as np

def hCoolantDB(mu,k,cp,rho,v,a,b):

    #Assuming 0.6 < Pr < 160   ()
    #Re Dh > 10000  (Turbulent)
    # L/D >10  (pipe is long and out of turbulent startup)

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
    Re = rho * v * Dh/mu

    if 0.6 > Pr > 160:
        raise ValueError("Prandtl number out of range, use different correlation")
    if  Re < 10000:
        raise ValueError("Reynolds number out of range, use different correlation")
    
    Nu = 0.023* Re**0.8 * Pr**0.4

    h = Nu * kf/Dh

    return(h)

def RthFin(h,kf,L,finw,dx):

    #Assuming fin with insulated tip

    #h = heat transfer coeff from DB
    #kf = thermal conductivity of fluid
    #L = height of channel
    #finw = width of fin
    #dx = depth of channel into page

    A = finw*dx
    P = 2*(finw+dx)
    m = (h*P/(kf*A))**0.5
    return( 1/(np.tanh(m*L) * (h*P*kf*A)**0.5) )

def RthBW(kc,d,tBW,dx): # FIX ME 

    #Thermal resistance of a cylinder - cond 

    #kc = thermal conductivity of chamber
    #d = chamber diameter
    #tBW = thickness of boundary wall

    
    r1 = d/2
    r2 = r1+tBW
    num = np.abs(np.log(r2/r1))
    denom = 2*np.pi*dx*kc

    return(num/denom)

def RthConv(h,wc,dx):

    #h = heat transfer coeff from DB
    #wc = width of channel
    #dx = depth of channel into page

    A = wc*dx
    return(1/(h*A))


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




