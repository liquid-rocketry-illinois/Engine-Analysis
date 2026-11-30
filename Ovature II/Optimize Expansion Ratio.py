from rocketcea.cea_obj_w_units import CEA_Obj
from rocketcea.cea_obj import add_new_fuel

# ---------------- Inputs ----------------
dry_mass = 100            # kg
wet_mass = 120            # kg
starting_alt = 2000 * 0.3048   # ft -> m
Pc = 300 * 6894.76        # psi -> Pa
drag_coeff = 1
cross_sec_area = 0.01267     # m^2
rho_air = 1.225           # kg/m^3
mdot = 2                  # kg/s
dt = 0.1                # s
Tc_max = 3000             # K
g = 9.81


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

ENFORCE_EXPANSION_LIMITS = True
PE_PA_MIN = 0.4
PE_PA_MAX = 2.5

def amb_press(alt_m):
    """Ambient pressure [Pa] from altitude in meters."""
    return 101325 * (1 - alt_m * 2.25577e-5) ** 5.25588

def alt_for_pressure(P):
    """Inverse of amb_press: altitude [m] where ambient pressure = P."""
    return (1 - (P / 101325) ** (1 / 5.25588)) / 2.25577e-5

def chamber_temp(eps, OF):
    return rcea.get_Temperatures(Pc, MR=OF, eps=eps)[0]

def design_alt(eps, OF):
    """Altitude [m] where the nozzle is perfectly expanded (Pe = Pa)."""
    Pe = Pc / rcea.get_PcOvPe(Pc=Pc, MR=OF, eps=eps)
    return alt_for_pressure(Pe)

# ---------------- Simulation ----------------
def calculate_max_altitude(eps, OF):
    """Returns (apogee_or_penalty [m], design altitude [m])."""
    alt_perfect = design_alt(eps, OF)

    Tc = chamber_temp(eps, OF)
    if Tc > Tc_max:
        return -1000.0 - 10.0 * (Tc - Tc_max), alt_perfect

    cstar = rcea.get_Cstar(Pc=Pc, MR=OF)
    Pe = Pc / rcea.get_PcOvPe(Pc=Pc, MR=OF, eps=eps)

    alt, v, m, t = starting_alt, 0.0, wet_mass, 0.0

    while t < 600:
        if m > dry_mass:
            Pa = amb_press(alt)
            _, Cf, mode = rcea.get_PambCf(Pamb=Pa, Pc=Pc, MR=OF, eps=eps)

            ratio = Pe / Pa
            if ENFORCE_EXPANSION_LIMITS and (ratio < PE_PA_MIN or ratio > PE_PA_MAX):
                violation = max(PE_PA_MIN / ratio, ratio / PE_PA_MAX, 1.0) - 1.0
                return -1000.0 - 500.0 * violation, alt_perfect

            thrust = Cf * cstar * mdot
            m_next = m - mdot * dt
        else:
            thrust, m_next = 0.0, m

        drag = 0.5 * rho_air * v**2 * drag_coeff * cross_sec_area
        v += ((thrust - drag) / m - g) * dt
        alt += v * dt
        m, t = m_next, t + dt
        if v < 0:
            break

    return alt, alt_perfect

# ---------------- Optimizer ----------------
def gradient_ascent_2d(f, x, y, bounds_x, bounds_y, step=0.1,
                       hx_frac=0.01, hy_frac=0.01, iters=50):
    (xl, xh), (yl, yh) = bounds_x, bounds_y
    u = (x - xl) / (xh - xl)
    w = (y - yl) / (yh - yl)
    F = lambda u, w: f(xl + u * (xh - xl), yl + w * (yh - yl))[0]
    best = F(u, w)
    Pc_psi = Pc / 6894.76

    for it in range(iters):
        su = (F(u + hx_frac, w) - F(u - hx_frac, w)) / (2 * hx_frac)
        sw = (F(u, w + hy_frac) - F(u, w - hy_frac)) / (2 * hy_frac)
        norm = (su**2 + sw**2) ** 0.5
        if norm == 0:
            break
        su, sw = su / norm, sw / norm

        s = step
        while s > 1e-4:
            u_new = max(0.0, min(1.0, u + s * su))
            w_new = max(0.0, min(1.0, w + s * sw))
            f_new = F(u_new, w_new)

            eps_new = xl + u_new * (xh - xl)
            OF_new  = yl + w_new * (yh - yl)
            accepted = f_new > best
            Tc_new = chamber_temp(eps_new, OF_new)
            h_opt = design_alt(eps_new, OF_new)
            print(f"iter {it:2d} | step {s:.4f} | eps={eps_new:6.2f}  O/F={OF_new:5.3f} "
                  f"| Pc={Pc_psi:5.0f} psi | Tc={Tc_new:6.0f} K "
                  f"| opt alt={h_opt:7.0f} m | apogee={f_new:9.1f} m "
                  f"| change={f_new - best:+8.1f} m | {'ACCEPT' if accepted else 'reject'}")

            if accepted:
                break
            s /= 2
        else:
            break

        u, w, best = u_new, w_new, f_new
    return xl + u * (xh - xl), yl + w * (yh - yl), best

# ---------------- Run ----------------
OF_start = 1.3
Pa_start = amb_press(starting_alt)
eps_start = rcea.get_eps_at_PcOvPe(Pc=Pc, MR=OF_start, PcOvPe=Pc / Pa_start)

best_eps, best_OF, best_alt = gradient_ascent_2d(
    calculate_max_altitude, eps_start, OF_start,
    bounds_x=(2.0, 25.0), bounds_y=(0.8, 2.5),
)
best_alt = best_alt - starting_alt
h_opt = design_alt(best_eps, best_OF)
cstar = rcea.get_Cstar(Pc=Pc, MR=best_OF)
Cf = rcea.get_PambCf(Pamb=amb_press(starting_alt), Pc=Pc, MR=best_OF, eps=best_eps)[1]
thrust = Cf * cstar * mdot
TWR = thrust/(wet_mass * g)
print(f"\neps = {best_eps:.2f}, O/F = {best_OF:.3f}, Pc = {Pc/6894.76:.0f} psi, "
      f"nozzle optimized for {h_opt:.0f} m ({h_opt/0.3048:.0f} ft), "
      f"apogee = {best_alt:.0f} m", f'Liftoff TWR: {TWR:.2f}')
print(thrust)
