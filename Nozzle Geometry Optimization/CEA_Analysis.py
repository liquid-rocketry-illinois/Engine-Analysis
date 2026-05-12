from CEA_MOC_Optimization import CEA_MOC_Optimization
from CEA_MOC_Optimization_Air import CEA_MOC_Optimization_Air
import numpy as np

test = CEA_MOC_Optimization(targetThrust = 4500, p_c = 350, N_theta = 4)
air = CEA_MOC_Optimization_Air(targetThrust = 30, p_c = 50, N_theta = 1000)

test.inputVar()
#M_e, Eps, Rstar, Re, Astar = test.ISPOptimization()

'''Mu = test.getMu(nu_target = 0.51, gamma = 1.2)
print(Mu)
ma = 1/np.sin(Mu)
print(ma)'''

#print(M_e, Eps, Rstar, Re, Astar)
test.MOCplotNew(M_e=2.6364437261648335, eps=4.7628955147984975, rstar=0.02055899571815952, re=0.044868073564896256)

'''print(f"1,{test.getXc(Astar = Astar, L_c = 1.3, r = 1, unit = 'in')}")
d_vals = np.linspace(8,12,33,True)
for d in d_vals:
    r_c = (d/2) - 1
    print(f"{d},{r_c},{test.getXc(Astar = Astar, L_c = 1.3, r = r_c, unit = 'in')}")'''
#print(test.getXc(Astar = Astar, L_c = 1.3, r = 1.25, unit = 'in'))
