# Stress calcs for engine 

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import PchipInterpolator

#for now, define all the functions up here 

# Getting yield stren for inco 718 - https://www.hightempmetals.com/techdata/hitempInconel718data.php

_t = np.array([93, 204, 316, 427, 538, 649, 760]) + 273.0
_y = np.array([1172, 1124, 1096, 1076, 1096, 1027, 778]) * 1e6
_interp1 = PchipInterpolator(_t, _y, extrapolate=False) # THe data is not great (looks a tad wonky) but hopefully will work 

def get_inco_yield(T):
    if T > (1260 + 273):
        raise ValueError("Chamber is Melting :(")
    # Hold constant below the first point; ramp down to ~0 at the melt limit above the last
    if T <= _t[0]:
        return _y[0]
    if T >= _t[-1]:
        return float(np.interp(T, [_t[-1], 1533], [_y[-1], 1e6]))
    return float(_interp1(T))

# (temp in C, Young's modulus in GPa) from the table (MPa x 10^3 = GPa)
_E_TABLE = np.array([[21,  208], [93,  205], [204, 202],[316, 194],[427, 186],[538, 179],[649, 172],[760, 162],[871, 127],[954,  78],
], dtype=float)

_T_K1 = _E_TABLE[:, 0] + 273.15      # K
_E_PA = _E_TABLE[:, 1] * 1e9        # Pa

_T_MELT = 1260 + 273                # K, same limit as the yield function
_E_AT_MELT = 1e9                    # Pa, placeholder floor at the melt limit (no data)

_interp2 = PchipInterpolator(_T_K1, _E_PA, extrapolate=False)

def get_inco_modulus(T):
    """
    T : temperature (Kelvin)

    returns Young's modulus of Inconel in Pa
    """
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")

    # Below the first data point: hold constant
    if T <= _T_K[0]:
        return float(_E_PA[0])

    # Above the last data point: linear ramp down to a small floor at melt
    if T >= _T_K[-1]:
        return float(np.interp(T, [_T_K1[-1], _T_MELT], [_E_PA[-1], _E_AT_MELT]))

    return float(_interp2(T))

import numpy as np
from scipy.interpolate import PchipInterpolator

# (temp in C, mean CTE in 1e-6 / degC), referenced to 25 C
_CTE_TABLE = np.array([
    [93,  12.8],
    [204, 13.5],
    [316, 13.9],
    [427, 14.2],
    [538, 14.4],
    [649, 15.1],
    [760, 16.0],
], dtype=float)

_T_K = _CTE_TABLE[:, 0] + 273.15      # K
_CTE = _CTE_TABLE[:, 1] * 1e-6        # 1/K (a 1 K change equals a 1 C change)

_T_MELT = 1260 + 273                  # K, same limit as the other functions

_interp3 = PchipInterpolator(_T_K, _CTE, extrapolate=False)

def get_inco_cte(T):
    """
    T : temperature (Kelvin)

    returns mean coefficient of thermal expansion of Inconel in 1/K,
    averaged from 25 C (298.15 K) up to T
    """
    if T > _T_MELT:
        raise ValueError("Chamber is Melting :(")

    # Below the first data point: hold constant
    if T <= _T_K[0]:
        return float(_CTE[0])

    # Above the last data point: hold constant (no data to justify a trend)
    if T >= _T_K[-1]:
        return float(_CTE[-1])

    return float(_interp3(T))

def calc_bending_stress(t_BW, w_chan, dp): # FIX ME AND ADD MOD WEIGHTED YIELD 
    """
    IMPORTANT: this used a simply supported case to caculate max stress
    THis is not really valid but it is conservative. The max stresss location is at the center of the channel here, 
    """ 

    stress = (3/4) * (dp * w_chan**2) / (t_BW**2)

    return stress

def calc_bending_stress_sharp(t_BW, w_chan, dp, thw, tcw, num_cells=20): 
    """
    IMPORTANT: this used a simply supported case to caculate max stress
    THis is not really valid but it is conservative. The max stresss location is at the center of the channel here, 
    """ 

    E_ref = get_inco_modulus(thw) # can be anything as long as you are consistent 

    dy = t_BW / num_cells # height of each cell 

    areai = w_chan * dy # area of each cell -> same for all cells 

    #initialize 
    y_curr = dy/2 # set y at center of cell 
    #First calcualte the new mod weighted centroid 
    y_star_num = 0
    A_star = 0
    for i in range(num_cells):

        # linear function of temp in inner wall 
        T_local = ((tcw - thw)/t_BW) * y_curr + t_BW

        E_local = get_inco_modulus(T_local)

        E_ratio = E_local / E_ref

        y_star_num += (E_ratio * y_curr * areai)
        A_star += (E_ratio * areai)

        y_curr += dy

    y_star = y_star_num / A_star # modulus weighted centroid / neutral axis 

    # Now find the new mod weighted Inertia 

    Esum = 0
    Asum = 0 # the sum that is multiplied by the areai term 
    y_curr = dy/2 # set y at center of cell 
    for i in range(num_cells):

        # linear function of temp in inner wall 
        T_local = ((tcw - thw)/t_BW) * y_curr + t_BW
        
        E_local = get_inco_modulus(T_local)
        
        E_ratio = E_local / E_ref

        Esum += E_ratio
        y_diff = (y_star - y_curr)
        Asum += (E_ratio * y_diff**2)

    Idenom = (((t_BW**3)/12)*Esum) + ((areai)*Asum)

    sigma_max = ((dp * w_chan**2 * t_BW)/16) / Idenom

    return sigma_max


def calc_thermal_stress_inco(T): # CHAT NOT SURE ABOUT THIS ONE
    """
    Assume that the whole inner liner is the same temp and perfectly constrained 
    sigma_theta theta is -E alpha dT (negative bc compressive)
    """

    alpha = get_inco_cte(T)
    E = get_inco_modulus(T)

    hoop = -E*alpha*(T-300) # assuming T ambient is 300 k

    return hoop 


def calc_axial_stress(P_chammber, A_cross, r_inner, t_BW, h_fin, w_fin, n_chans, t_closure): 
    """
    A_cross is the cross sectional area of the inner area with hot gas in it
    """

    A_inner = np.pi*((r_inner + t_BW)**2 - (r_inner)**2)
    A_fins = (h_fin * w_fin) * (n_chans)
    rc_inner = r_inner + h_fin + t_BW
    A_closure = np.pi*((rc_inner + t_closure)**2 - (rc_inner)**2)

    Atot = A_inner + A_fins + A_closure 

    stress = (P_chammber * A_cross) / (Atot)

    return stress

def calc_combined_stress(s_bend, s_therm, s_axial, hw=True):

    """
    hw=True means this is the stress for the hot wall
    NOTE: if hw=False a difference yeild and params need to be used bc diff temp
    """

    if hw:
        sig1 = s_bend + s_therm # here the therm term is already negative and the bend term is pos
    else:
        sig1 = -s_bend + s_therm # here both terms are negative 
        
    sig2 = s_axial

    stress = (0.5*((sig1 - sig2)**2+(sig2)**2+(sig1)**2))**0.5 # vM stress in 2d

    return stress

# funcs for plotting data value as f of temp

def plot_yield_curve718():

    Tlis = np.linspace(300, 1260+270, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_yield(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 Yield Strength vs Temperature")
    plt.ylabel("Yeild Strength in Pa")
    plt.xlabel("Temperature in Kelvin")
    plt.show()

def plot_modulus_curve718():

    Tlis = np.linspace(300, 1260+270, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_modulus(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 Modulus vs Temperature")
    plt.ylabel("Modulus in Pa")
    plt.xlabel("Temperature in Kelvin")
    plt.show()


def plot_cte_curve718():

    Tlis = np.linspace(300, 1260+270, 20)

    ylis = []
    for T in Tlis:
        ylis.append(get_inco_cte(T))

    plt.plot(Tlis, ylis)
    plt.title("Inconel 718 CTE vs Temperature")
    plt.ylabel("CTE")
    plt.xlabel("Temperature in Kelvin")
    plt.show()

# plotting functions for other mat props 


# also look at channel fin buckling. However, I think chan doghouse is most likey failure point - verify this tho !!

#plot_yield_curve718() #- they all look good







