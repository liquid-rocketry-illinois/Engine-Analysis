"""
Combustion side: LOX / IPA70 performance from CEA, and the chamber gas transport properties.

CEA (rocketcea)
    cea_object()          a CEA_Obj for LOX / IPA70 in SI units (the IPA70 fuel card is registered here)
    CEA_numbers(...)      expansion ratio, chamber T, cp, gammas, Isp, exit Mach, thrust, c*, MW,
                          chamber mass fractions
    c_star_func(...)      ideal c* from gamma, R and T

GAS TRANSPORT PROPERTIES (Cantera, GRI-Mech 3.0)
    calculate_mu_gas, calculate_k_gas, calculate_cp_gas
    The mixture is given as mass fractions M, either a dict {species: Y} (what CEA_numbers returns)
    or a list in the order CO, CO2, H2O, O, OH, O2. Species the mechanism does not have are dropped,
    ones not given are zero, and Cantera renormalizes. One Solution object is created at import and
    only its state is updated on each call (re-parsing the mechanism every call would be slow).
"""

import numpy as np
import cantera as ct
from rocketcea.cea_obj import add_new_fuel
from rocketcea.cea_obj_w_units import CEA_Obj

# =====================================================================================================
# CEA
# =====================================================================================================
# 70 / 30 IPA / water BY VOLUME = 64.7 / 35.3 by mass (coolant_props.IPA_MASS_FRACTION).
# Heats of formation are the LIQUID values at 298.15 K (NIST WebBook): IPA -318.1 kJ/mol = -76030 cal/mol,
# water -285.83 kJ/mol = -68315 cal/mol (the old card used the IPA vapor value, -65133).
_IPA70_CARD = """
    fuel C3H8O-2propanol C 3 H 8 O 1    wt%=64.7
    h,cal=-76030.     t(k)=298.15   rho=0.786
    fuel water H 2.0 O 1.0  wt%=35.3
    h,cal=-68315.  t(k)=298.15 rho,g/cc = 0.9998
    """
add_new_fuel('IPA70', _IPA70_CARD)


def cea_object():
    """CEA_Obj for LOX / IPA70 with every unit in SI (Pa, K, m/s, kJ/kg-K)."""
    return CEA_Obj(oxName='LOX', fuelName='IPA70', cstar_units='m/s', pressure_units='Pa',
                   temperature_units='K', sonic_velocity_units='m/s', specific_heat_units='kJ/kg-K')


def c_star_func(gamma, R_spec, Temp_chamber):
    """Ideal characteristic velocity [m/s]."""
    return np.sqrt(gamma*R_spec*Temp_chamber) / (gamma * np.sqrt((2 / (gamma + 1))**((gamma + 1) / (gamma - 1))))


def CEA_numbers(p_c, r_of, p_e, mdot, quiet=False):
    """
    CEA at chamber pressure p_c [Pa], mixture ratio r_of, exit pressure p_e [Pa], total flow mdot [kg/s].

    Returns [eps, T_chamber, cp_chamber (kJ/kg-K), gamma_chamber, gamma_throat, gamma_exit,
             Isp*9.81, Isp, exit Mach, thrust, c*, MW_chamber, chamber mass fractions (dict)]
    """
    rcea = cea_object()
    eps = rcea.get_eps_at_PcOvPe(Pc=p_c,MR=r_of,PcOvPe=p_c/p_e)
    print(f'Expansion Ratio {eps}')
    t_c = rcea.get_Temperatures(Pc=p_c, MR=r_of,eps=eps)[0]
    print(f'Chamber Temp {t_c} K')
    Cp = rcea.get_Chamber_Cp(Pc=p_c, MR=r_of,eps=eps)
    print(f'Specific Heat Chamber {Cp}')
    gamma = rcea.get_Chamber_MolWt_gamma(Pc=p_c, MR=r_of,eps=eps)[1]
    gamma2 = rcea.get_Throat_MolWt_gamma(Pc=p_c, MR=r_of,eps=eps)[1]
    MW, gamma3 = rcea.get_exit_MolWt_gamma(Pc=p_c, MR=r_of,eps=eps)
    print(f"gamma throat {gamma2}")
    ISP = rcea.get_Isp(Pc=p_c, MR=r_of,eps=eps)
    print(f'ISP normalized {ISP}')
    ISPU = ISP*9.81
    print(f'ISP unnormalized {ISPU}')
    M_e = rcea.get_MachNumber(Pc=p_c,MR=r_of,eps=eps)
    print(f'Exit Mach {M_e}')
    Thrust = ISPU*mdot
    print(f'Thrust {Thrust} N')
    cstar = rcea.get_Cstar(p_c, r_of)
    print(f'Cstar {cstar}')
    MW_chamber = rcea.get_Chamber_MolWt_gamma(Pc=p_c, MR=r_of, eps=eps)[0]
    print(f'MW Chamber {MW_chamber} lbm/lbmole')
    # Chamber gas composition (equilibrium, mass fractions) for the gas transport properties.
    # CEA lists each species as [injector, chamber, throat, exit]; take chamber. Strip CEA's '*'.
    _, mass_fracs = rcea.get_SpeciesMassFractions(Pc=p_c, MR=r_of, eps=eps, frozen=0, min_fraction=5e-5)
    Y_chamber = {sp.strip('*'): float(v[1]) for sp, v in mass_fracs.items()}
    print(f'Chamber mass fractions {Y_chamber}')

    return([eps,t_c,Cp,gamma,gamma2,gamma3,ISPU,ISP,M_e,Thrust,cstar,MW_chamber,Y_chamber])


# =====================================================================================================
# Gas transport properties (Cantera)
# =====================================================================================================
_SPECIES_ORDER = ["CO", "CO2", "H2O", "O", "OH", "O2"]
_gas = ct.Solution("gri30.yaml")
_SPECIES_SET = set(_gas.species_names)


def _set_state(M, T, P):
    """Push (mass fractions, temperature, pressure) into the shared Solution."""
    if isinstance(M, dict):
        y = {sp: Y for sp, Y in M.items() if sp in _SPECIES_SET}
    else:
        y = dict(zip(_SPECIES_ORDER, M))
    _gas.TPY = T, P, y


def calculate_mu_gas(M, T, P=3.1e6):
    """Dynamic viscosity of the gas mixture [Pa-s], mixture-averaged, at mass fractions M, T [K], P [Pa].
    Viscosity and conductivity are only weakly pressure dependent here, so one representative P is fine."""
    _set_state(M, T, P)
    return _gas.viscosity


def calculate_k_gas(M, T, P=3.1e6):
    """Thermal conductivity of the gas mixture [W/m-K], mixture-averaged."""
    _set_state(M, T, P)
    return _gas.thermal_conductivity


def calculate_cp_gas(M, T, P=3.1e6):
    """Mass-specific heat at constant pressure of the gas mixture [J/kg-K]."""
    _set_state(M, T, P)
    return _gas.cp_mass
