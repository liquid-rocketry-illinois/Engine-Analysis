import numpy as np
import matplotlib.pyplot as plt

#define contour angles
alpha = np.radians(35)
beta = np.radians(13.719)
#convert to gradient
ma = np.tan(alpha)
mb = np.tan(beta)

#list of x,y coords for pyplot
x = []
y = []

x0 = 0
x1 = 0.852*0.0254
x2 = 1.663*0.0254
x3 = 3.5*0.0254

#nozzle raidus function
def r(x):   
    if x>=x0 and x<=x1:
        return float((1.501*0.0254) - ma*x)
    elif x>x1 and x<=x2:
        return float((1.723*0.0254) - np.sqrt((0.0254)**2-((x-(1.426*0.0254))**2)))
    elif x>x2 and x<=x3:
        return float((1.2*0.0254) + mb*(x-(3.5*0.0254)))

#create list of plot points  
x = np.linspace(0, 3.5*0.0254, 1000)
for i in x:
    y.append(r(i))

#Line
plt.figure(figsize = (3.5,1.9))
#x,y
plt.plot(x,y)
plt.xlim(0,3.5*0.0254)
plt.ylim(0,1.9*0.0254)
plt.show()