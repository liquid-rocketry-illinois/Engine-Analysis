from re import M
from CEA_MOC_Optimization import CEA_MOC_Optimization
import numpy as np

test = CEA_MOC_Optimization(targetThrust = 4500, p_c = 350, N_theta = 1000)

test.inputVar()
M_e, Eps, Rstar, Re, Astar = test.ISPOptimization()

'''Mu = test.getMu(nu_target = 0.51, gamma = 1.2)
print(Mu)
ma = 1/np.sin(Mu)
print(ma)'''

test.MOCplot(M_e=M_e, eps=Eps, rstar=Rstar, re=Re)

'''print(f"1,{test.getXc(Astar = Astar, L_c = 1.3, r = 1, unit = 'in')}")
d_vals = np.linspace(8,12,33,True)
for d in d_vals:
    r_c = (d/2) - 1
    print(f"{d},{r_c},{test.getXc(Astar = Astar, L_c = 1.3, r = r_c, unit = 'in')}")'''
#print(test.getXc(Astar = Astar, L_c = 1.3, r = 1.25, unit = 'in'))
