import numpy as np

#Main function inputs
    # T_gw = Temperature of wall @ gas side (K)
    # T_wc = Temperature of wall @ coolant side (K)
    # T_wf = Temperature of wall @ fin side (K)
        # T_wc == T_wf
    # T_c = Bulk temperature of coolant (K)
    # T_fx = Temperature of at distance d from the start (K)
    # W = width of the fin (m)
    # d = distnce from the beginning of the fin (m)
    # b = width of the channel (m)
    # h = height of the channel/fin (m)
    # q_w1 = heat flux from wall to the bace of the regen channels 
    # q_w2 = heat flux from wall to the base of the fin
    # q_wf = heat flux from base of the fin to the top 
    # q_wc = heat flux from base of regen channel to the coolant 
    # h_c = convection coeeficient of coolant
    # A_f = cross sectional surface area of the fin
    # A_c = cross sectional surface area of the regen channel
    # k_w = thermal condactivity of the material used for the chamber and fins

#for use in the riper model
def q_w2(k_w, T_gw, T_wf):
    q_w2 = k_w * (T_wf - T_gw)
    return q_w1
def q_w1(k_w, T_gw, T_wc):
    q_w2 = k_w * (T_wc - T_gw)
    return q_w1
def m(h_c, k_w, W):
    m= ((2 * h_c) / (k_w * W))**0.5
    return m
def q_wf(m, h, k_w, T_wf, T_c):
   q_wf= (np.cosh(m * h) * k_w * m * (T_wf - T_c)) / np.sinh(m * h)
   return q_wf
def q_wc (h_c, T_wc, T_c):
    q_wc = h_c * (T_c - T_wc)
    return q_wc

#unripe pineapple functions

def q_gas_wall(k, T_g, T_w): #DEPRECIATED
    q_gw = k * (T_g - T_w)
    return q_gw

def q_wall_fin(h, w, k, h_c, T_w, T_c): #should not be a T_f, TO BE ADDRESSED LATER
   m = sqrt((2 * h_c)/ (k * w))
   q_wf= (np.cosh(m * h) / np.sinh(m * h) * k * m * (T_w - T_c))
   return q_wf

def q_fin_coolant(h_c, T_f, T_c):
    q_fc = h_c * (T_f - T_c)
    return q_fc

def q_wall_coolant(h_c, T_w, T_c):
    q_wc = h_c * (T_w - T_c)
    return q_wc
