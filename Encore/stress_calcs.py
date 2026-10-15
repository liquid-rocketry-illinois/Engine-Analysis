# Stress calcs for engine 

import numpy as np

def get_inco_yield(T):
    """
    T : temp (Kelvin)

    returns yeild strenght of 
    """

    if T > (1260+273):
        raise ValueError("Chamber is Melting :(")
        # return 0.001 # really samall number to make it very visible 

    sigma_y = [[93, 1172], [204, 1124], [316, 1096], [427, 1076], [538, 1096], [649, 1027], [760, 778]] # in C and Mpa -> convert 

    tlis = []
    ylis = []

    # unit conversion 
    for i in range(len(sigma_y)):
        tlis.append(sigma_y[i][0] + 273)
        ylis.append(sigma_y[i][1] * 1000000)

    # Fit a polynomial of degree 2 to the sigma_y vs. temp data
    coeffs = np.polyfit(tlis, ylis, deg=2)

    return np.polyval(coeffs, T)

def calc_bending_stress(t_BW, w_chan, dp):
    """
    IMPORTANT: this used a simply supported case to caculate max stress
    THis is not really valid but it is conservative. The max stresss location is at the center of the channel here, 
    """
    stress = (3/4) * (dp * w_chan**2) / (t_BW**2)

    return stress

def calc_thermal_stress():

    return 0

def calc_hoop_stress():

    return 0

def calc_axial_stress(): 

    return 0

def calc_combined_stress():

    return 0


# also look at channel fin buckling. However, I think chan doghouse is most likey failure point - verify this tho !!
