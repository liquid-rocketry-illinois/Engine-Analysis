import numpy as np
from scipy.optimize import minimize_scalar
from rocketcea.cea_obj_w_units import CEA_Obj
from rocketcea.cea_obj import add_new_fuel

# ---------------- Inputs ----------------
altitude = 2000 * 0.3048      # ft -> m
Pc       = 300 * 6894.76      # psi -> Pa
mdot     = 2.0                # kg/s
Tc_max   = 99999               # K
g        = 9.81
OF_min, OF_max = 0.5, 4.0


# ---------------- Propellant ----------------
card = """
        fuel C3H8O-2propanol C 3 H 8 O 1    wt%=62.4
        h,cal=-65133.     t(k)=298.15   rho=0.786
        fuel water H 2.0 O 1.0  wt%=37.6
        h,cal=-68308.  t(k)=298.15 rho,g/cc = 0.9998
        """
add_new_fuel('IPA70', card)

rcea = CEA_Obj(oxName='LOX', fuelName='IPA70', cstar_units='m/s',
               pressure_units='Pa', temperature_units='K',
               sonic_velocity_units='m/s', specific_heat_units='kJ/kg-K')

# ---------------- Ambient pressure (ISA troposphere) ----------------
def isa_pressure(h):
    return 101325.0 * (1 - 2.25577e-5 * h) ** 5.25588

Pa = isa_pressure(altitude)

# ---------------- Thrust vs. OF ----------------
def evaluate(OF):
    """Return (thrust N, eps, Tc K, Isp_eff s) for a given OF."""
    eps = rcea.get_eps_at_PcOvPe(Pc=Pc, MR=OF, PcOvPe=Pc / Pa)
    Tc    = rcea.get_Tcomb(Pc=Pc, MR=OF)
    cstar = rcea.get_Cstar(Pc=Pc, MR=OF)
    Cf, CfAmb, mode = rcea.get_PambCf(Pamb=Pa, Pc=Pc, MR=OF, eps=eps)
    F = mdot * cstar * CfAmb
    return F, eps, Tc, F / (mdot * g)

def objective(OF):
    F, eps, Tc, _ = evaluate(OF)
    if Tc > Tc_max:                 # penalize violating the temp limit
        return 1e9 + (Tc - Tc_max)
    return -F

# Coarse scan first (thrust vs OF can be flat/multimodal), then refine
OFs = np.linspace(OF_min, OF_max, 60)
vals = np.array([objective(o) for o in OFs])
i = int(np.argmin(vals))
lo, hi = OFs[max(i - 1, 0)], OFs[min(i + 1, len(OFs) - 1)]

res = minimize_scalar(objective, bounds=(lo, hi), method='bounded',
                      options={'xatol': 1e-4})
OF_best = res.x
F, eps, Tc, Isp_eff = evaluate(OF_best)

print(f"Altitude        : {altitude:.0f} m   (Pa = {Pa/1000:.2f} kPa)")
print(f"Best OF         : {OF_best:.3f}")
print(f"Max thrust      : {F:.1f} N")
print(f"Effective Isp   : {Isp_eff:.1f} s")
print(f"Chamber temp    : {Tc:.0f} K  (limit {Tc_max} K)")
print(f"Expansion ratio : {eps:.2f}")
print(f"Throat area     : {mdot * rcea.get_Cstar(Pc=Pc, MR=OF_best) / Pc * 1e4:.3f} cm^2")