#READ ME
#this file is for creating a correlation factor look up table
#Only need running once, save the CorrF_Table.csv it created

import csv
import numpy as np
import tempfile
import pandas as pd
import Bartz_Base


#we need gamma with real data
GAMMA = Bartz_Base.GAMMA
T_c_ns = 3427.52

#initial setting
mach_range = [0, 6]
mach_stepSize = 0.01
T_w_range = [2000, 3600]
T_w_stepSize = 0.01
#A_ratio_range = [1, 10]
#A_ratio_stepSize = 0.1
#decimal limit
#set up a temp file
CorrF_Table = tempfile.TemporaryFile() 
CorrF_Table.name = 'CorrF_Table.csv'

#fuctions for actual correlation factor, still needed actual one to be implemented
def CorrF(mach, T_w):
    return 1/((0.5*(T_w/T_c_ns)*(1+(GAMMA-1)/2*mach**2)+0.5)**0.68)*(1+(GAMMA-1)/2*mach**2)**0.12



def Set_CorrF_Table():
    # set array based on range and stepsize we got: eg. 0, 0.05, 0.1, 0.15...1
    mach_V = np.arange(mach_range[0], mach_range[1], mach_stepSize).round(5)
    T_w_V = np.arange(T_w_range[0], T_w_range[1], T_w_stepSize).round(5)
    #A_ratio_V = np.arange(A_ratio_range[0], A_ratio_range[1], A_ratio_stepSize).round(5)
    #for checking reason
    #print(mach_V)
    #print(T_w_V)
    #print(A_ratio_V)
    
    #open the file and write into it
    with open(CorrF_Table.name, mode='w') as csv_Table:
        fieldnames = ['mach', 'T_w', 'CorrF']
        writer = csv.DictWriter(csv_Table, fieldnames=fieldnames)
        writer.writeheader()
        
        #write into file as a loop
        for mach in mach_V:
            for T_w in T_w_V:
                    
                writer.writerow({'mach': mach, 'T_w': T_w, 'CorrF': CorrF(mach, T_w)})

#set up the lookup table
Set_CorrF_Table()





