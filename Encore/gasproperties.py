import cantera as ct
 
"""
Real combustion-gas transport properties via Cantera, replacing the
calculate_mu_gas / calculate_k_gas stubs (and the hardcoded cp_gas) in
EncoreHeatTransfer.py. Cantera ships prebuilt wheels for macOS (Intel and
Apple Silicon) on PyPI -- `pip install cantera` -- so there is no Fortran
compiler step like RocketCEA needs.
 
Uses the standard GRI-Mech 3.0 mechanism (gri30.yaml), which ships with
Cantera and includes every species in your M array: CO, CO2, H2O, O, OH, O2.
GRI-Mech carries transport data (viscosity, thermal conductivity) for all of
its species, so mixture-averaged transport properties come straight out of
Cantera's built-in models -- nothing extra to fit or supply yourself.
 
M is expected in the same order used throughout EncoreHeatTransfer.py:
    M = [Y_CO, Y_CO2, Y_H2O, Y_O, Y_OH, Y_O2]   (mass fractions)
 
A single Solution object is created once at import time and reused -- only
its thermodynamic state (T, P, Y) is updated on each call, which is cheap.
Re-parsing the mechanism file on every call (once per station, per Newton
iteration) would be needlessly slow.
"""
 
_SPECIES_ORDER = ["CO", "CO2", "H2O", "O", "OH", "O2"]
_gas = ct.Solution("gri30.yaml")
_SPECIES_SET = set(_gas.species_names)
 
 
def _set_state(M, T, P):
    """Push (mass fractions, temperature, pressure) into the shared Solution.
    Any mechanism species not in M (e.g. fuel/N2 left unburned, or minor
    radicals your upstream combustion model doesn't track) implicitly get
    zero mass fraction. Cantera renormalizes Y to sum to 1 automatically,
    so this is fine as long as M itself is reasonably close to a real
    combustion product mixture (dominant species included).
    """
    if isinstance(M, dict):
        y = {sp: Y for sp, Y in M.items() if sp in _SPECIES_SET}
    else:
        y = dict(zip(_SPECIES_ORDER, M))
    _gas.TPY = T, P, y
 
 
def calculate_mu_gas(M, T, P=3.1e6):
    """
    Dynamic viscosity of the combustion gas mixture [Pa*s], mixture-averaged,
    at the given mass fractions M and static temperature T [K].
 
    P : local static pressure [Pa]. Viscosity and thermal conductivity are
        only weakly pressure-dependent for a gas at these conditions, so a
        single representative value (e.g. chamber pressure) is fine if you
        don't have the local static pressure on hand at the call site; pass
        the real local value if you do (e.g. from hot_gas_temp.py's `pi`).
    """
    _set_state(M, T, P)
    return _gas.viscosity  # Pa*s
 
 
def calculate_k_gas(M, T, P=3.1e6):
    """Thermal conductivity of the combustion gas mixture [W/m-K], mixture-averaged."""
    _set_state(M, T, P)
    return _gas.thermal_conductivity  # W/m-K
 
 
def calculate_cp_gas(M, T, P=3.1e6):
    """
    Mass-specific heat at constant pressure [J/kg-K] of the combustion gas
    mixture, at the given mass fractions M and static temperature T [K].
 
    This replaces the hardcoded `cp_gas = 0.2*1000` placeholder in
    EncoreHeatTransfer.py's run_engine(). That constant was applied to every
    station regardless of local gas temperature -- cp for real combustion
    products varies meaningfully from the (hot) chamber to the (cooler)
    nozzle exit, so this should be called per-station inside run_section
    using that station's own T1, not computed once outside the loop. See
    the wiring note below.
    """
    _set_state(M, T, P)
    return _gas.cp_mass  # J/kg-K
 
 
if __name__ == "__main__":
    # Sanity check against the stub values used previously (mu=k=0.3, cp=200)
    M_example = [0.05, 0.36, 0.29, 0.01, 0.05, 0.24]  # same mixture as Engine(...) in EncoreHeatTransfer.py
    for T in [3200, 2500, 1700]:
        mu = calculate_mu_gas(M_example, T)
        k = calculate_k_gas(M_example, T)
        cp = calculate_cp_gas(M_example, T)
        Pr = cp * mu / k
        print(f"T={T:5.0f} K   mu={mu:.3e} Pa*s   k={k:.4f} W/m-K   "
              f"cp={cp:8.2f} J/kg-K   Pr={Pr:.4f}")