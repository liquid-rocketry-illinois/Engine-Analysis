from CEA_MOC_Optimization_Air import CEA_MOC_Optimization_Air

air = CEA_MOC_Optimization_Air(p_c = 50, targetThrust = 10)
M_e, Eps, Rstar, Re, Astar = air.ISPOptimization()

print(M_e, Eps, Rstar, Re, Astar)
