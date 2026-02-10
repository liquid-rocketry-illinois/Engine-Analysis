# -*- coding: utf-8 -*-
"""
Created on Tue Nov  1 20:41:34 2022

@author: lenovo
"""

import numpy as np
#BOLT CHOICE 1/4-28''
#------------------------------------------------------------------------------
MEOP = 2068427.18795 * 1.5  #pascal
Di = 0.15            #meter    #casing inner diameter in meters
#------------------------------------------------------------------------------
# YOU COULD PLUG IN NUMBERS HERE          ||||
#------------------------------------------------------------------------------
Dbmi_inch = 0.211          #inch
Dbma_inch = 1/4           #inch
Tpsi = 120000               #bolt tensile strength in psi
N = 12                   #number of bolts

bolt_length_inch = 1/4
#------------------------------------------------------------------------------
SHEAR_s_chamber_psi = 30000 #Shear Strength of Chamber in psi
YTS_psi = 40000             #Yield Tensile Strength of the casing material in psi
BYS_psi = 56000             #Bearing Yield Strength in psi
#------------------------------------------------------------------------------
#YOU COULD CHANGE THE SAFETY FACTOR HERE
FS_general = 2
#------------------------------------------------------------------------------
#input thickness 
#input distance to the Edge
t_input = 2/7 #inch
Emin_input = 1.5
#==============================================================================
#Closure stuff
SHEAR_s_Closure_psi = 73200 * 0.6
YTS_Closure_psi = 31200
BYS_Closure_psi = 29000
#------------------------------------------------------------------------------
#input depth into the ring
Depth_Ring_input = 2/7
Closure_Ring_Emin_input = 1.5

SHEAR_s_Closure_psi = 73200 * 0.6
YTS_Closure_psi = 31200
BYS_Closure_psi = 29000
#------------------------------------------------------------------------------
#Dome and headplate connection.








# actual calculation stuff down there
#//////////////////////////////////////////////////////////////////////////////
Dbmi = Dbmi_inch * 0.0254 #meter
Dbma = Dbma_inch * 0.0254 #meter
SHEAR_s_chamber = SHEAR_s_chamber_psi* 6894.76

#==============================================================================
#--------Bolt shear calculator--------
#Di --- casing inside diameter
#Dbmi --- minor diameter of the bolt (for now it is major diameter)

σ_BS = (np.pi/4)* (Di**2)*MEOP / (N * (np.pi /4) * (Dbmi**2))
#print("------Bolt Shear (with major diameter, so sad)------")
#print(σ_BS)
#------------------------------------------------------------------------------
#--------bolt tensile strength converter--------

#  MTs --- Min.Tensile Strength --- https://www.mcmaster.com/screws/rounded-head-screws/hex-drive-rounded-head-screws/18-8-stainless-steel-button-head-hex-drive-screws-9/
#  SHEAR_s ---- Shear Strength
MTs = Tpsi * 6894.76
SHEAR_s_bolts = MTs * 0.75
#print("------Bolt Shear Strength------")
#print(SHEAR_s_bolts)
#------------------------------------------------------------------------------
#-------Safty factor calculator--------

# FSbs --- saftety factor 
FSbs = SHEAR_s_bolts / σ_BS
print("------##Bolt Shear Safty Factor##------")
print(FSbs)
if FSbs < FS_general:
    print("This is not safe")
else :
    print("SAFE BOLTS")
#==============================================================================


#==============================================================================
#input thickness 
#input distance to the Edge
print("======================================================================")

if FSbs >= FS_general:
    print("------SAFETY FACTOR CHECK (input casing thickness and Emin)------")
    YTS = YTS_psi *	6894.76 # pascal
    BYS = BYS_psi * 6894.76 # pascal
    Emin = Emin_input * Dbma
    t_input_meter = t_input * 0.0254
    F_bolt = (np.pi/4)*(Di**2)*MEOP/N
    #------------------------------------------------------------------------------
    
    print("------t_input_meter is {} (in inch)------".format(t_input))
    print("-------------------------")
    
    #Bearing Stress Failure
    FS_bearing = BYS * Dbma * t_input_meter / F_bolt
    print("FS_bearing == {}".format(FS_bearing))
    
    #Casing tensile stress failure
    FS_tensile_yield = YTS* t_input_meter *(Di*np.pi- N * Dbma) / ((np.pi)/4*(Di**2)*MEOP)
    print("FS_tensile_yield == {}".format(FS_tensile_yield))
    
    #Bolt tearout failure
    FS_tearout = 2*t_input_meter*SHEAR_s_chamber*Emin/F_bolt
    print("FS_tearout == {}".format(FS_tearout))
    
    print("======================================================================")
    
    
    
    
    #==============================================================================
    #Failure mode for Closure
    print("------SAFETY FACTOR CHECK (same thing but for closure)------")
    print("------Depth_Ring_input is {} (in inch)------".format(Depth_Ring_input))
    SHEAR_s_Closure = SHEAR_s_Closure_psi* 6894.76
    #Depth_input_Closure = bolt_length_inch - t_input
    Depth_input_Ring_meter = Depth_Ring_input * 0.0254
    
    YTS_Closure = YTS_Closure_psi * 6894.76
    BYS_Closure = BYS_Closure_psi * 6894.76
    Closure_Ring_Emin = Closure_Ring_Emin_input * Dbma
    print("------Closure_Ring_Emin is {} (in inch)------".format(Closure_Ring_Emin))
    print("-------------------------")
#------------------------------------------------------------------------------
    
    CLOSURE_FS_bearing = BYS_Closure * Dbma * Depth_input_Ring_meter / F_bolt
    print("FS_bearing_Closure == {}".format(CLOSURE_FS_bearing))
    
    CLOSURE_FS_tensile_yield = YTS_Closure * Depth_input_Ring_meter *(Di*np.pi- N * Dbma) / ((np.pi)/4*(Di**2)*MEOP)
    print("FS_tensile_yield_Closure == {}".format(CLOSURE_FS_tensile_yield))
    
    CLOSURE_FS_tearout = 2* Depth_input_Ring_meter *SHEAR_s_Closure*Closure_Ring_Emin/F_bolt
    print("FS_tearout_Closure == {}".format(CLOSURE_FS_tearout))
    #==============================================================================
     
    #So d = depth and h = CLosure_ring_Emin
        
#--------------------------------------------------------------------------    
else :
    print("check the bolts first")