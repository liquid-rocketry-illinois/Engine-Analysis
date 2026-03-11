from MOC_Optimization import MOC_Optimization

test = MOC_Optimization(Thrust = 4500.0, p_c = 350)
test.DisplayVar()
#test.epsOptimization(Debug = True)
test.ISPoptimization(radius = 0.2, steps = 1000)
#test.MOCplot()