#!/usr/bin/env python
# coding: utf-8

# In[1]:


#import numpy as np
#import matplotlib.pyplot as plt
#import sympy as sym

#------------------------------------------------CALCULATE DESIRED LMR---------------------------------------------#
#alpha = 0.7
#beta = 2.0

#theta = 50*(np.pi/180)
#LMR_des = (1/beta)*np.tan((theta - 20*(np.pi/180)) / alpha)



#print('LMR needed for spray angle of 50 degrees is {}'.format(round(LMR_des, 3)))
#print()


#---------------------------------------'a' FOR DESIRED SPRAY ANGLE-----------------------------------------#


# In[1]:


import numpy as np
import matplotlib.pyplot as plt

#-------------------------------------------Data-------------------------------------------------#

F = 11000 #thrust (N)
mdot_t = 1.6 #total mass flow rate (kg/s)
v_e = F/mdot_t #exhaust velocity (m/s)
P_c = 400*6894.76 #chamber pressure (Pa)

OF = 3 #Oxidizer to fuel ratio by mass
d_c = .1651 #Chamber diameter (m) 
rho_r = 1141 #LOx density (kg/m^3)
rho_z = 439.6 #Fuel density (kg/m^3)
d1 = 1.1 #orifice 1 diameter (mm)
d2 = 1.1 #orifice 2 diameter (mm)
C_d = 0.9 #unitless, determined from experience for a sharp edged orifices. Discharge Coefficient
delta_P = .15*P_c #Pressure drop across orifice (Pa) 


mdot_r = mdot_t/(1+OF)*OF #mass flow LOx (kg/s)
mdot_z = mdot_t/(1+OF) #mass flow Fuel (kg/s)

d_p = d_c/4 #diameter pintle (m) Don't know why this value was chosen. 
r_p = d_p/2 #radius pintle (m)

fc_mp = .1 #film cooling mass percent
#fc_n = [10,15,20,25,30,35,40,45,50,55,60] #number of film cooling holes
fc_d = d1
gap_tolerance = 0.05/1000

alpha = 0.7 #used for spray angle. dont know where it came from
beta = 2.0 #same as ^^^

#---------------------------------------ORIFICE SIZING-------------------------------------------#

A_r_m = mdot_r / (C_d*np.sqrt(2*rho_r*delta_P)) #Total LOx discharge area to reach mass flow (m^2) isn't this supposed to have g in it??
A_r_mm = A_r_m*1000000 #convert to mm^2

a1 = np.pi*((d1*0.5)**2) #area of orifice 1 (mm^2)
a2 = np.pi*((d2*0.5)**2) #area of orifice 2 (mm^2)

orifice_pairs = a1 + a2 #area of a single pair of orifices (mm^2)

n_orifice_pairs = round(A_r_mm / orifice_pairs) #~number of pairs to get correct discharge area

percent_error = 100*(n_orifice_pairs - (A_r_mm / orifice_pairs)) / (A_r_mm / orifice_pairs)

BF = (n_orifice_pairs*(d1 + d2)) / (2*np.pi*((d_p*1000)*0.5)) #not sure what this ratio represents (mm/mm) denominator is pintle circumference

#-------------------------------------ANNULAR GAP and FILM COOLING SIZING-----------------------------------------#

A_z_m = mdot_z / (C_d*np.sqrt(2*rho_z*delta_P)) #Total fuel discharge area to reach mass flow (m^2) 
A_z_mm = A_z_m*1000000 #convert to mm^2

A_z_ag = (1-fc_mp)*A_z_mm #annular gap area
A_z_fc = fc_mp*A_z_mm #film cooling holes total area

#fc_d = []
#for i in fc_n:   #diameter of film cooling hole for each input number of holes
    #d = 2*np.sqrt((A_z_fc/i)/np.pi)
    #fc_d.append(d)
fc_n = round(A_z_fc/(np.pi*(fc_d/2)**2)) #number of film cooling holes for input diameter

gap = np.sqrt((A_z_mm/np.pi) + ((r_p*1000)**2)) - (r_p*1000) #difference between annular radius and pintle radius (mm)
gap_low = gap - (gap_tolerance*1000)
gap_high = gap + (gap_tolerance*1000)

#---------------------------------------CALCULATE LMR AND THETA---------------------------------------#

A_lr_c = np.pi*((d1/2000)**2) #area of orifice 1 (m^2)
A_lz_c = (gap/1000)*(d1/1000) #Some area for fuel but idk what it represents (m^2)

U_r_c = mdot_r / (rho_r*A_r_m) #velocity LOx at exit of pintle (m/s)
U_z_c = mdot_z / (rho_z*A_z_m) #velocity fuel at annular gap exit (m/s)

LMR_c = (rho_r*(U_r_c**2)*A_lr_c) / (rho_z*(U_z_c**2)*A_lz_c)#Liquid Mixing Ratio we think (N/N) 
theta_c = alpha*np.arctan(beta*LMR_c)*(180/np.pi) + 20 #Spray angle (degrees) no idea where this formula is from

#-------------------------------------------SETTING UP PLOTS-------------------------------------------------#

a = np.linspace(0.05/1000, 0.8/1000, 100000)

A_lr = np.pi*((d1/2/1000)**2)
A_lz = (gap/1000)*(d1/1000)
U_r = mdot_r / (rho_r*A_r_m)
U_z = mdot_z / (rho_z*np.pi*((r_p + a)**2 - (r_p)**2))

LMR = (rho_r*(U_r**2)*A_lr) / (rho_z*(U_z**2)*A_lz)
theta = (alpha*np.arctan(beta*LMR)*(180/np.pi)) + 20

fig, axs = plt.subplots(2, 1, figsize=(12,12))
fig.suptitle('LMR and Theta vs annular gap')

axs[0].plot(a, LMR)
axs[1].plot(a, theta)

axs[0].set_xlabel('annular gap size')
axs[0].set_ylabel('LMR')
axs[1].set_xlabel('annular gap size')
axs[1].set_ylabel('spray angle')
axs[0].locator_params(axis="x", nbins=15)
axs[0].locator_params(axis="y", nbins=15)
axs[1].locator_params(axis="x", nbins=15)
axs[1].locator_params(axis="y", nbins=20)
axs[0].set_xlim(a[0])
axs[1].set_xlim(a[0])
axs[0].set_ylim(0)
axs[1].set_ylim(0)

#--------------------------------LMR AND THETA TOLERANCED VALES---------------------------------------#

LMR_low = np.interp(((gap/1000) - gap_tolerance), a, LMR)
LMR_high = np.interp(((gap/1000) + gap_tolerance), a, LMR)

theta_low = alpha*np.arctan(beta*LMR_low)*(180/np.pi) + 20
theta_high = alpha*np.arctan(beta*LMR_high)*(180/np.pi) + 20

axs[0].vlines(x = gap/1000, label = 'With gap determined by DA eqn', linewidth = 1, linestyle = 'dashed', color = 'red', ymin = 0, ymax = LMR_c)
axs[0].vlines(x = (gap/1000) - gap_tolerance, linewidth = 1,linestyle = 'dashed', color = 'red', ymin = 0, ymax = LMR_low)
axs[0].vlines(x = (gap/1000) + gap_tolerance, linewidth = 1,linestyle = 'dashed', color = 'red', ymin = 0, ymax = LMR_high)

axs[1].vlines(x = gap/1000, label = 'With gap determined by DA eqn', linewidth = 1,linestyle = 'dashed', color = 'red', ymin = 0, ymax = theta_c)
axs[1].vlines(x = (gap/1000) - gap_tolerance, linewidth = 1,linestyle = 'dashed', color = 'red', ymin = 0, ymax = theta_low)
axs[1].vlines(x = (gap/1000) + gap_tolerance, linewidth = 1,linestyle = 'dashed', color = 'red', ymin = 0, ymax = theta_high)

axs[0].hlines(y = LMR_low, xmin = 0, xmax = (gap/1000) - gap_tolerance, linewidth = 1,linestyle = 'dashed', color = 'red')
axs[0].hlines(y = LMR_high, xmin = 0, xmax = (gap/1000) + gap_tolerance,linewidth = 1,linestyle = 'dashed', color = 'red')
axs[1].hlines(y = theta_low, xmin = 0, xmax = (gap/1000) - gap_tolerance,linewidth = 1,linestyle = 'dashed', color = 'red')
axs[1].hlines(y = theta_high, xmin = 0, xmax = (gap/1000) + gap_tolerance,linewidth = 1,linestyle = 'dashed', color = 'red')
axs[0].hlines(y = LMR_c, xmin = 0, xmax = (gap/1000),linewidth = 1,linestyle = 'dashed', color = 'red')
axs[1].hlines(y = theta_c, xmin = 0, xmax = (gap/1000),linewidth = 1,linestyle = 'dashed', color = 'red')

#----------------------------WHAT WE WANT-----------------------------#

gap_opt = np.interp(64, theta, a)
gap_opt_low = gap_opt - gap_tolerance
gap_opt_high = gap_opt + gap_tolerance

LMR_opt = np.interp(gap_opt, a, LMR)
LMR_opt_low = np.interp(gap_opt_low, a, LMR)
LMR_opt_high = np.interp(gap_opt_high, a, LMR)

theta_opt = np.interp(gap_opt, a, theta)
theta_opt_low = np.interp(gap_opt_low, a, theta)
theta_opt_high = np.interp(gap_opt_high, a, theta)

axs[0].vlines(x = gap_opt, linewidth = 1, linestyle = 'dashed', color = 'green', ymin = 0, ymax = LMR_opt)
axs[0].vlines(x = gap_opt_low, linewidth = 1,linestyle = 'dashed', color = 'green', ymin = 0, ymax = LMR_opt_low)
axs[0].vlines(x = gap_opt_high, linewidth = 1,linestyle = 'dashed', color = 'green', ymin = 0, ymax = LMR_opt_high)
axs[0].hlines(y = LMR_opt, label = 'With gap adjusted for desired spray angle',xmin = 0, xmax = gap_opt, linewidth = 1,linestyle = 'dashed', color = 'green')
axs[0].hlines(y = LMR_opt_low, xmin = 0, xmax = gap_opt_low, linewidth = 1,linestyle = 'dashed', color = 'green')
axs[0].hlines(y = LMR_opt_high, xmin = 0, xmax = gap_opt_high, linewidth = 1,linestyle = 'dashed', color = 'green')

axs[1].vlines(x = gap_opt, linewidth = 1, linestyle = 'dashed', color = 'green', ymin = 0, ymax = theta_opt)
axs[1].vlines(x = gap_opt_low, linewidth = 1,linestyle = 'dashed', color = 'green', ymin = 0, ymax = theta_opt_low)
axs[1].vlines(x = gap_opt_high, linewidth = 1,linestyle = 'dashed', color = 'green', ymin = 0, ymax = theta_opt_high)
axs[1].hlines(y = theta_opt, label = 'With gap adjusted for desired spray angle', xmin = 0, xmax = gap_opt, linewidth = 1,linestyle = 'dashed', color = 'green')
axs[1].hlines(y = theta_opt_low, xmin = 0, xmax = gap_opt_low, linewidth = 1,linestyle = 'dashed', color = 'green')
axs[1].hlines(y = theta_opt_high, xmin = 0, xmax = gap_opt_high, linewidth = 1,linestyle = 'dashed', color = 'green')

axs[0].legend(loc = 'lower right')
axs[1].legend(loc = 'lower right')

plt.show()

#------------------------------------------OUTPUTS------------------------------------------------#

print('Radial discharge area = {} mm^2'.format(round(A_r_mm, 2)))
print('Axial discharge area = {} mm^2'.format(round(A_z_mm, 2)))
print('Number of orifice pairs = {}'.format(n_orifice_pairs))
print('Orifice area percent error = {}%'.format(round(percent_error, 2)))
print('BF = {}'.format(round(BF, 2)))
print('------------------------------------------')
print('USING THE DISCHARGE AREA EQUATION:')
print('Gap size = {}mm < {}mm < {}mm'.format(round(gap_low, 3), round(gap, 3), round(gap_high, 3)))
print('LMR = {} < {} < {}'.format(round(LMR_low, 3), round(LMR_c, 3), round(LMR_high, 3)))
print('Spray Angle = {}deg < {}deg < {}deg'.format(round(theta_low, 2), round(theta_c, 2), round(theta_high, 2)))
print('------------------------------------------')
print('FOR CHOICE OF SPRAY ANGLE')
print('Gap size = {}mm < {}mm <{}mm'.format(round(gap_opt_low*1000, 3), round(gap_opt*1000, 3), round(gap_opt_high*1000, 3)))
print('LMR = {} < {} < {}'.format(round(LMR_opt_low, 3), round(LMR_opt, 3), round(LMR_opt_high, 3)))
print('Spray Angle = {}deg < {}deg < {}deg'.format(round(theta_opt_low, 2), round(theta_opt, 2), round(theta_opt_high, 2)))


# In[ ]:


mdot_t


# ### Delta P

# In[ ]:


#n_o = np.array([46, 22, 24, 26, 28, 30, 32, 38, 42])
#r_o_mm = np.array([0.75, 1.9, 1.75, 1.6, 1.5, 1.4, 1.3, 1.1, 1])
#r_o_m = r_o_mm/1000
#gap_m = np.array([0.1459, 0.4479, 0.4026, 0.3724, 0.3422, 0.3271, 0.2969, 0.2667, 0.2361])/1000


#A_radial = n_o*np.pi*(r_o_m**2)
#A_axial = np.pi*((r_p + gap_m)**2 - r_p**2)

#radial_pressures = (1/(2*rho_r))*((mdot_r/(A_radial*C_d)))**2
#axial_pressures = (1/(2*rho_z))*((mdot_z/(A_axial*C_d)))**2


# ## Using TMR

# In[ ]:


TMR = (mdot_r*U_r) / (mdot_z*U_z) #Thermal Margin Ratio
theta_TMR = (180/np.pi)*(TMR**0.5)

fig, axs = plt.subplots(2, 1, figsize=(12,12))
fig.suptitle('TMR and Theta vs annular gap')

axs[0].plot(a, TMR)
axs[1].plot(a, theta_TMR)

#------------------------------------------------------------------------------------

gap_opt_TMR = np.interp(60, theta_TMR, a)
TMR_low = np.interp(((gap_opt_TMR/1000) - gap_tolerance), a, TMR)
TMR_high = np.interp(((gap_opt_TMR/1000) + gap_tolerance), a, TMR)
theta_opt_TMR = np.interp(gap_opt_TMR, a, theta_TMR)
theta_low_TMR = (180/np.pi)*(TMR_low**0.5)
theta_high_TMR = (180/np.pi)*(TMR_high**0.5)

print('Spray Angle = {}deg < {}deg < {}deg'.format(round(theta_low_TMR, 2), round(theta_opt_TMR, 2), round(theta_high_TMR, 2)))


# In[ ]:


C_dnew = 0.75
gap_opt = 0.198/1000
A_opt = np.pi*((r_p + gap_opt)**2 - r_p**2)
((1/(2*rho_z))*(mdot_z/(C_dnew*A_opt))**2)/(6894.76)


# In[ ]:


mdot_z


# In[ ]:




