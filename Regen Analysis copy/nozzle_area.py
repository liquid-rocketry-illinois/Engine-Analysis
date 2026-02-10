import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

x = sp.symbols('x')

#define contour angles
alpha = np.radians(35)
beta = np.radians(13.719)
#convert to gradient
ma = np.tan(alpha)
mb = np.tan(beta)

x0 = 0
x1 = 0.852
x2 = 1.663
x3 = 3.5

#Sympy piecewise function for integration
r = sp.Piecewise((1.501 - ma*x, (x>=x0) & (x<=x1)), 
                 (1.723 - sp.sqrt(1-((x-1.426)**2)), (x>x1) & (x<=x2)), 
                 (1.2 + mb*(x-3.5), (x>x2) & (x<=x3)))

area = 2*np.pi * sp.integrate(r, (x, x0, x3))
print(area)