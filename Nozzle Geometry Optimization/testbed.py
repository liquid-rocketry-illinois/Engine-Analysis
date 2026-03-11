from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj

#Create new fuel IPA70 at room temp------------------------------------------
card = """fuel C3H8O-2propanol C 3 H 8 O 1    wt%=70.0
           h,cal=-65133.     t(k)=298.15   rho=0.786
           oxid water H 2.0 O 1.0  wt%=30.0
           h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
           """
add_new_fuel('IPA70', card) 
#define the CEA object-------------------------------------------------------
C = CEA_Obj(oxName = "LOX", 
                    fuelName = 'IPA70', 
                    cstar_units='m/s', 
                    pressure_units='Pa', 
                    temperature_units='K', 
                    sonic_velocity_units='m/s', 
                    specific_heat_units='J/kg-K'
                    )
#Retrieve gamma--------------------------------------------------------------
gamma = C.get_Chamber_MolWt_gamma(Pc=300, MR=1.3)[1]
#retrieve T0-----------------------------------------------------------------
T_c = C.get_Tcomb(300, 1.3)

a = C.get_full_cea_output(Pc = 350, MR = 1.36, eps = 5)

print(a)