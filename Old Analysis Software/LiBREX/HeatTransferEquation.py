# Any variable ending in F has its own formula, may change with conditions
import math

# Input time, depth
depth = 0.001397 #m
time = 10 #s

# gas-side heat coefficient equation factors (imperial)
ThroatDiameter = 2.42 #in
GasViscF = 3.0704 * 10 ** -6 #lb/in/s
GasHeatCP = .573 #BTU/lb/R
GasPrF = 0.828556144
Pchamber = 400 #lb/in^2
g = 32.17 #ft/s
CharV = 5862.861 #ft/s
ThroatRadCurve = 0.5 #in
ThroatArea = 4.5996 #in^2
ChamberArea = 33.1831 #in^2
RatioHeat = 1.198373
BartzCf = 1/(((0.5*1/1*(1+(RatioHeat-1)/2*0)+.5)**0.68)*(1+(RatioHeat-1)/2*0)**0.12)
HeatG = 0.026/(ThroatDiameter**0.2)*((GasViscF**0.2)*GasHeatCP/(GasPrF**0.6))*((Pchamber*g/CharV)**0.8)*((ThroatDiameter/ThroatRadCurve)**0.1)*((ThroatArea/ChamberArea)**0.9) *BartzCf #BTU/s/in^2/R
Rd = 2000
HeatGC = 1/(1/HeatG + Rd) #BTU/s/in^2/R

# coolant-side heat coefficient equation factors (imperial)
CoolHeatCP = .533
CoolVisc = .00157
CoolPr = 1.33
Pregen = 500
FlowRateF = 0.882589
HDiameter = 4*0.25*0.3739/1.1941
CoolBulkTemp = 306
WallCoolTemp = 306
HeatC = 0.029*CoolHeatCP*(CoolVisc**0.2)/(CoolPr**(2/3))*(FlowRateF**0.8)/(HDiameter**0.2)*(CoolBulkTemp/WallCoolTemp)**0.55 #BTU/s/in^2/R

# overall heat coefficient factors (imperial)
t = 0.055
WallK = 186.7/12/3600 #BTU/s/in/R

# overall heat coefficient (convert to metric)
Heat = 1/(1/HeatGC+t/WallK+1/HeatC)*2941642.3832 #W/m^2/K

# heat transfer factors
WallThD = 0.00008
CombTemp = 2260
InitTemp = 298.15
B = Heat*((WallThD*time)**0.5)/323.647
C = depth/((WallThD*time)**0.5)

# heat transfer
Temp = CombTemp + (InitTemp-CombTemp)*(math.erf(C/2)+math.exp(B*C+B*B)*math.erfc(C/2+B))
print(Temp)