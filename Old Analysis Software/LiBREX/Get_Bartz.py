import pandas as pd
import Bartz_Base
#READ ME


#IF not work, load Create_CorrF_table first
df = pd.read_csv('CorrF_Table.csv')
#the get function for correction coefficient
def get_CorrF(mach, T_w):

    row = df.loc[(df['mach'] == mach) & (df['T_w'] == T_w)]
    #need for sake of getting single value, not all type thing
    CorrF =  row.iloc[0]['CorrF']
    return CorrF

#Get function for Bartz heat transfer coefficient
def get_Bartz(mach, T_w, A_ratio):
    Bartz_Base.h_g_constantpart  *  ((A_ratio)**0.9) *  get_CorrF(round(mach, ndigits=2), round(T_w, ndigits=2))



#Record
#TODO: csv file refresh everytime, not sure why cant use float
#shit 2386.5200000000004, round()
#TODO: first version: still need it to be inside decimal
#finished, 2 decimals
    
print(get_Bartz(0, 2000, 4))