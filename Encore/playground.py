# Playground used to test functions 

from stress_funcs import * 

# test vals 
t_BW = 1/1000 # m
w_chan = 5/1000
dp = 6894.75729 * 100 # 100 psid -> Pa

# test values only 
thw = 1200 #k
tcw = 950 #K

# calculate bending stress using the old and new solvers

sigma_old = calc_bending_stress(t_BW, w_chan, dp)

sigma_new_hot, sigma_new_cold = calc_bending_stress_sharp(t_BW, w_chan, dp, thw, tcw, num_cells=10000) # stress goes to zero with num cells ;( ????!!

print(f"OLD STRESS VALUE {sigma_old / 6894.75729 } psi")
print(f"NEW STRESS VALUE (HOT) {sigma_new_hot / 6894.75729 } psi")
print(f"NEW STRESS VALUE (COLD) {sigma_new_cold / 6894.75729 } psi")
print(40*"-")
print("\n")

# test the new thermal gradient thing

ri = 4 * 0.0254 #m
ro = 4.5 * 0.0254 #m

sigmah_old_therm = calc_thermal_stress_inco(thw)

sigmar_therm_inner, sigmah_therm_inner, sigmar_therm_out, sigmah_therm_out = calc_thermal_stress_inco_sharp(thw, tcw, ri, ro) 

print(f"Old Thermal Hoop Stress: {sigmah_old_therm / 6894.75729} psi")

print(f"New Thermal Radial Stress Inner: {sigmar_therm_inner / 6894.75729} psi")
print(f"New Thermal Hoop Stress Inner: {sigmah_therm_inner / 6894.75729} psi")
print(f"New Thermal Radial Stress Outer: {sigmar_therm_out / 6894.75729} psi")
print(f"New Thermal Hoop Stress Outer: {sigmah_therm_out / 6894.75729} psi")

# test out the axial stress due to pressure 

P_chamber = 450 * 6894.7572
A_cross = 3.14 * (4*0.0254)**2
r_inner = 2 * 0.0254
t_BW = 2/1000
h_fin = 1.5 / 1000
w_fin = 1.5 / 1000
n_chans = 90
t_closure = 0.125 * 0.0254

szz = calc_axial_stress(P_chamber, A_cross, r_inner, t_BW, h_fin, w_fin, n_chans, t_closure)

print("\n")
print(f"Axial Stress: {szz / 6894.7572} psi")