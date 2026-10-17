import numpy as np 
from HeatTransferFunct import rho_ipa70, mu_ipa70, calc_velocity, channel_pressure_drop
from scipy.optimize import root
from main import ofratio, m_dot, chamber_pressure, inj_stiffness, eta_c_star, exit_pressure
from rocketcea.cea_obj_w_units import CEA_Obj
from contour_parser import parse_contour
import os
import matplotlib.pyplot as plt
from engine_setup import build_setup
import main

# File where functions used in run_box.py are stored 

Cd = 0.7

# create functions to find the necessary tank press at nominal conditions. 

def calc_nom_f_tp(Pc_des, md_des, setup):

    #here md_des is NOT the total mass flow but the design mass flow of fuel 

    dp1 = get_dp_inj_f(md_des) # inj dp
    dp2 = get_dp_feed_f(md_des) #feed line dp
    dp3 = get_dp_chans(md_des, setup) # chan dp

    nom_press = (dp1+dp2+dp3) + Pc_des

    return nom_press

def calc_nom_ox_tp(Pc_des, md_des):

    dp1 = get_dp_inj_ox(md_des) #inj dp
    dp2 = get_dp_feed_ox(md_des) #feedline dp

    nom_press = (dp1+dp2) + Pc_des

    return nom_press

# set up 3 equations for mdot -------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------

def calc_pc1(mdf, mdo, cstar, At):

    pc1 = ((mdo+mdf)*cstar) / At

    return pc1 

def calc_pc2(Ptf, dp_chan, dp_feed, dp_inj): # input fuel line dps

    pc2 = Ptf - (dp_chan + dp_feed + dp_inj)

    return pc2

def calc_pc3(Pto, dp_feed, dp_inj): # input ox line dps

    pc3 = Pto - (dp_feed + dp_inj)

    return pc3

def calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff):
    """
    design mdot
    design injector cd
    density of fuel or ox
    design chamber pressure 
    injector stiffness 

    area of injector at these parameters 
    """
    Ainj = (md_nom) / (Cd*(2*rho*(stiff*Pc_design))**0.5)

    return Ainj*Cd

def get_dp_feed_ox(md): # jsut a guess for now 

    # define these inside the function only [SI]
    rho = 1140
    A = 2.81 / 10000
    Dh = 2.81 / 10000
    f = 0.023 # FIX ME !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
    L = 0.5 # meter 

    dp = (md / (rho*A))**2 * (f) * ((rho*L) / (2*Dh))

    return dp

def get_dp_feed_f(md): # jsut a guess for now 

    # define these inside the function only [SI]
        rho = 786
        A = 2.81 / 10000
        Dh = 2.81 / 10000
        f = 0.023 # FIX ME
        L = 1 # meter 
    
        dp = (md / (rho*A))**2 * (f) * ((rho*L) / (2*Dh))
    
        return dp


def get_dp_inj_f(md):

    rho = 785
    md_nom = m_dot  / (1 + ofratio)
    Pc_design = chamber_pressure
    stiff = inj_stiffness

    CdA = calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff)

    dp = (1/(2*rho)) * (md / CdA)**2

    return dp

def get_dp_inj_ox(md):

    rho = 1140
    md_nom = ofratio * m_dot / (1 + ofratio)
    Pc_design = chamber_pressure
    stiff = inj_stiffness

    CdA = calc_CdAinj(md_nom, Cd, rho, Pc_design, stiff)

    dp = (1/(2*rho)) * (md / CdA)**2

    return dp

def calc_cstar(Pc, mdf, mdo):

    rcea = CEA_Obj(oxName = 'LOX',fuelName = 'IPA70',cstar_units='m/s',pressure_units='Pa',temperature_units='K',sonic_velocity_units='m/s',specific_heat_units='kJ/kg-K')

    cstar = rcea.get_Cstar(Pc, (mdo/mdf))
    c_star_adjusted = eta_c_star * cstar

    return c_star_adjusted


def calc_thrust(p_c, r_of, mdot):

    '''
    p_c -> pressure of chamber 
    r_fo -> OF ratio that the enine is running at 
    mdot that the engine runs at
    '''

    rcea = CEA_Obj(oxName = 'LOX',fuelName = 'IPA70',cstar_units='m/s',pressure_units='Pa',temperature_units='K',sonic_velocity_units='m/s',specific_heat_units='kJ/kg-K')
    eps = rcea.get_eps_at_PcOvPe(Pc=p_c,MR=r_of,PcOvPe=p_c/exit_pressure)
    #t_c = rcea.get_Temperatures(Pc=p_c, MR=r_of,eps=eps)[0] # keep this it will be used 
    #print(f'Chamber Temp {t_c} K')
    ISP = rcea.get_Isp(Pc=p_c, MR=r_of,eps=eps)
    ISPU = ISP*9.81
    Thrust = ISPU*mdot

    return Thrust 

#------------------------------------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------

# Claude dp in channels --------------------------------------------------------------------------------------------------

def _single_flow(mdot_total, setup, T_inf):
    """Cumulative drop [Pa] at every station for ONE total mass flow."""
    N = setup.N
    mdot_chan = mdot_total / setup.n_channels
    dp_cum = np.zeros(N)
    for idx in range(N - 1, 0, -1):
        rho = rho_ipa70(T_inf[idx])
        mu = mu_ipa70(T_inf[idx])
        u = calc_velocity(mdot_chan, rho, setup.a[idx], setup.h_c[idx])
        dp = channel_pressure_drop(rho, u, mu, setup.a[idx], setup.h_c[idx], setup.dx)
        dp_cum[idx - 1] = dp_cum[idx] + dp
    return dp_cum
 

def get_dp_chans(mdot_total, setup, T_inf=None, return_profile=False): # input total fuel mdot
    """Frictional pressure drop across the regen channels [Pa] at the given coolant mass flow."""
    N = setup.N
    if T_inf is None:
        T_inf = setup.T_inf_0
    T_inf = np.broadcast_to(np.asarray(T_inf, float), (N,))
 
    mdot_arr = np.asarray(mdot_total, float)
    if np.any(mdot_arr <= 0):
        raise ValueError("mdot_total must be positive")
 
    if mdot_arr.ndim == 0:
        profile = _single_flow(float(mdot_arr), setup, T_inf)
        dp = float(profile[0])
    else:
        profile = np.array([_single_flow(float(m), setup, T_inf) for m in mdot_arr])
        dp = profile[:, 0]
 
    return (dp, profile) if return_profile else dp

#------------------------------------------------------------------------------------------------------------------------------------------------------
#------------------------------------------------------------------------------------------------------------------------------------------------------



#------------------------------------------------------------------------------------------------------------------------------------------------------

