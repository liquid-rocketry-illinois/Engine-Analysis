import numpy as np
from sympy import *
import pandas as pandas
from Solid_Equations import *
from Flow_Functions import *
from EngineHF import *


#defining material constants
k_w = 383  #thermal condactivity of the material used for the chamber and fins
Cu_melt = 1084 + 273.15 #copper melting temp *K
Cu_room = 20 + 273.15 # roomish tempish

def heat_into_fluid(area, T_c, T_wall, T_fin, init):

    A_fc = area[0]
    A_wf = area[1]
    A_wc = area[2]

    h_cf = init[4]
    h_cw = init[3]

    Q_wc = A_wc * q_wall_coolant(h_cw, T_wall, T_c)

    Q_fc = A_fc * q_fin_coolant(h_cf, T_fin, T_c)

    return Q_wc + Q_fc #returns in watts

def setup_init(T_c): # TO BE PASSED THROUGH HERE:  |  function sets up solver
                #COOLANT TEMPERATURE FROM PAST ITERATION
    
    #fixed elements of the solver
    
    init_temp_range = Cu_melt - Cu_room  # |COULD ADJUST TO FORCE TEMPERATURE RANGE BETWEEN PAST VALUE AND MELTING
    step_numb = 50 #Arbitrary
    step_size = init_temp_range/step_numb


    T_wall = np.zeros(step_numb) 
    T_fin = np.zeros(step_numb)

    #sets up first values to i = terate through
    for i in range(step_numb): #COULD ADJUST TO FORCE TEMPERATURE RANGE BETWEEN PAST VALUE AND MELTING
        T_wall[i] = Cu_room + step_size * i
        T_fin[i] = Cu_room + step_size * i

    #collects elements that initialize the solver
        
    #GUESS
    h_cw = 500 
    h_cf = 500

    init = [step_numb, step_size, T_c, h_cw, h_cf]
    return T_wall, T_fin, init

def setup(T_fin_guess, T_wall_guess, error, last_error, init, geo):  #Function sets up successive iterations

    h_cf = init[4]
    h_cw = init[3]
    T_c = init[2]
    step_size = init[1]
    step_numb = init[0]
    
    h = geo[0]
    b = geo[2]

    #convergence condition
    if error/last_error < 0.1: #if change in error is small enough, then values met
        return T_fin_guess, T_wall_guess, init, True
    
    new_step = step_size/step_numb
    T_f0 = T_fin_guess - 25 * new_step
    T_w0 = T_wall_guess - 25 * new_step

    T_wall = np.zeros(step_numb) 
    T_fin = np.zeros(step_numb)

    #sets up first values to iterate through
    for i in range(step_numb):
        T_wall[i] = T_f0 + step_size * i
        T_fin[i] = T_w0 + step_size * i

    #finds new convection coefficients
  
    h_cw = subcoolHeatTranCoef(q_wall_coolant(h_cw, T_wall_guess, T_c), T_c, h, b)

    h_cf = subcoolHeatTranCoef(q_wall_coolant(h_cw, T_wall_guess, T_c), T_c, h, b)

    init = [step_numb, step_size, T_c, h_cw, h_cf]
    return T_wall, T_fin, init, False
    
def iterate(T_wall, T_fin, init, area, geo, Pineapple, index): #Function runs iteration
                                            #Pineapple is TCA object
    h = geo[0]
    w = geo[1]

    h_cf = init[4]
    h_cw = init[3]
    T_c = init[2]

    A_fc = area[0]
    A_wf = area[1]
    A_wc = area[2]

    T_wall_guess = 0
    T_fin_guess = 0
    error = 100

    #loops through current iteration to find guess values for T_wall and T_fin
    for i in T_wall: 

        for j in T_fin:






            #IMPORTED THE PINEAPPLE CLASS, BUT WHAT mach AND A_Ratio to call?
            local_mach = Pineapple.M_list[index]
            A_ratio = np.pi*(Pineapple.y_list[index])**2 / (np.pi * (Pineapple.D_THROAT/2)**2)
            Q_gw =  Pineapple.get_Bartz(local_mach, i, A_ratio) #LINK WITH FLUIDS, APPLY FUNCTION HERE




            Q_wf = A_wf * q_wall_fin(h, w, k_w, h_cf, i, T_c)

            Q_wc = A_wc * q_wall_coolant(h_cw, i, T_c)

            Q_fc = A_fc * q_fin_coolant(h_cf, j, T_c)

            if Q_wf/Q_fc < 0.95 or Q_wf/Q_fc > 1.05: #checks to see if heat entering fin and heat leaving fin match | DOUBLE CHECK THIS REASONING
                continue
            
            iter_error = np.abs(Q_gw - (Q_wc + Q_fc))
            if iter_error < error:
                error = iter_error
                T_wall_guess = i
                T_fin_guess = j 



    return T_fin_guess, T_wall_guess, error, init

def solid_solving(Pineapple, T_c, A_fc, A_wf, A_wc, h , w, b, index): #Function that should be called the run entire solver
                #COOLANT TEMPERATURE FROM PAST ITERATION
                #SURFACE AREAS OF DIFFERENT SECTIONS
                #h = fin & channel cross sectional height
                #w = fin width
                #b = channel width
                #i = cell index
    
    T_wall_array, T_fin_array, initializer = setup_init(T_c)
    area = [A_fc, A_wf, A_wc]
    geo = [h, w, b]

    #initializes description of solver
    error_history = np.array([0])
    iteration = 0
    iteration_history = np.array([0])

    convergence = False

    while convergence == False: #runs solver ad infinitum until convergence condition is met

        T_fin_guess, T_wall_guess, error, initializer = iterate(T_wall_array, T_fin_array, initializer, area, geo, Pineapple, index)

        T_wall, T_fin, initializer, convergence = setup(T_fin_guess, T_wall_guess, error, error_history[-1], initializer, geo)

        iteration += 1
        error_history = np.append(error_history, error)
        iteration_history = np.append(iteration_history, iteration)

        print(iteration)

    delta_enthalpy = heat_into_fluid(area, T_c, T_wall, T_fin, initializer)
     
    print('Value Reached')

    return T_wall, T_fin, delta_enthalpy
