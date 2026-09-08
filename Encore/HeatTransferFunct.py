def hCoolantDB(mu,k,cp,rho,v,a,b):

    #Assuming 0.6 < Pr < 160   ()
    #Re Dh > 10000  (Turbulent)
    # L/D >10  (pipe is long and out of turbulent startup)

    #mu = dynamic viscosity of fluid
    #k = thermal conductivity of fluid
    #cp = specific heat const pressure of fluid
    #rho = fluid density
    #v = fluid velocity
    #a,b = width and height of channel

    Pr = cp * mu/k
    A = a*b  #cross sectional area
    P = 2*(a+b)
    Dh = 4 * A/P
    Re = rho * v * Dh/mu

    if 0.6 > Pr > 160:
        raise ValueError("Prandtl number out of range, use different correlation")
    if  Re < 10000:
        raise ValueError("Reynolds number out of range, use different correlation")
    
    Nu = 0.023* Re**0.8 * Pr**0.4

    h = Nu * k/Dh

    return(h)

