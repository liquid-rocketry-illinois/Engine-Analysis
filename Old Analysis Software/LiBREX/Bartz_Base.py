import math
#TODO:
#Except C_p, C_v and G other values are not correct

C_p = 6131.5 #specific heat at constant pressure
C_v = 5723.35 #specific heat at constant volume
R_2 = 4 #upper radius of throat curve
R_3 = 5 #lower radius of throat curve
D_t = 1 #diameter of throat
mu = 4 #viscosity of gases
p_c = 2 #chamber pressure, N/m^2
C_star = 2 #characteristic velocity, m/s
G = 9.81 #gravity, m/s^2
GAMMA = C_p/C_v #ratio of specific heats
r_c = (R_2+R_3)/2 #average radius throat curve
Pr = 4*GAMMA/(9*GAMMA-5) #replacement prandtl num calculation
    
h_g_constantpart = (0.026/D_t**0.2)*(mu**0.2*C_p/Pr**0.6)*((p_c*G/C_star)**0.8)*((D_t/r_c)**0.1)