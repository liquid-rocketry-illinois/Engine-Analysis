# Playground used to test functions 

from stress_funcs import * 

# test vals 
t_BW = 1/1000 # m
w_chan = 5/1000
dp = 6894.75729 * 100 # 100 psid -> Pa

thw = 1200 #k
tcw = 950 #K

# calculate bending stress using the old and new solvers

sigma_old = calc_bending_stress(t_BW, w_chan, dp)

sigma_new = calc_bending_stress_sharp(t_BW, w_chan, dp, thw, tcw, num_cells=100) # stress goes to zero with num cells ;( ????!!

print(f"OLD STRESS VALUE {sigma_old / 6894.75729 } psi")
print(f"NEW STRESS VALUE {sigma_new / 6894.75729 } psi")
