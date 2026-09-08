import numpy as np

def hCoolantDB(mu,kf,cp,rho,v,a,b):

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

def RthBW(kc,d,tBW,dx):

    #Thermal resistance of a cylinder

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