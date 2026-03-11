from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj

card = """
fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
h,cal=-65133.     t(k)=298.15   rho=0.786
fuel water H 2.0 O 1.0  wt%=30.0
h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
"""
add_new_fuel('IPA70', card) 
#define the CEA object
C = CEA_Obj(oxName = "LOX", 
            fuelName = 'IPA70', 
            cstar_units='m/s', 
            pressure_units='Pa', 
            temperature_units='K', 
            sonic_velocity_units='m/s', 
            specific_heat_units='J/kg-K'
            )

temp = C.get_Temperatures(Pc = 350 , MR = 1.36, eps = 4.7628955147984975)
print(C.get_Tcomb(Pc = 350, MR = 1.36))
print(temp[0] + 273.15, temp[1] + 273.15, temp[2] + 273.15)