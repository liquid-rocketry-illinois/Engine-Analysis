#from RegenAnalysis_class import RegenAnalysis
from Finite_Analysis import FiniteAnalysis

#Mk1 = RegenAnalysis()
#Mk1.DisplayParameters()
#Mk1.Compute()
#Mk1.MachPlot()

Mk2 = FiniteAnalysis(Twh_want=False, Twc_want=True, Nx = 100, Ntheta = 100, L_c = 0.6, L_w = 0.25)
Mk2.Compute_Transient()
