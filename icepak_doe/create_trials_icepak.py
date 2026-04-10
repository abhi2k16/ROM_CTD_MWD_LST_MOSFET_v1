# -*- coding: utf-8 -*-
"""
Created on Thu Aug  3 15:10:45 2023

@author: JChakkungalthodikay
"""

import pandas as pd

samples = pd.read_csv('LHS_samples.csv')

text = '''# TRIALS DATA
#
Trials,random
#
# VARIABLE INFORMATION
# Variable Name,Discrete/In range,Values
htc,,discrete,2000,2000
P_mosfet,,discrete,3,3
T_ambient,,discrete,175,175
#
# TRIALS INFORMATION
# Trial Name,Trial selected,Restart ID,Restart type,Order
'''

for i in range(len(samples)):
    text += 'trial' + str(i+1).zfill(3) + ',1,,0,' + str(i+1) + '\n'
    
text += '''#
# VARIABLE VALUES
# Variable Names,htc,P_mosfet,T_ambient,
'''

for i in range(len(samples)):
    htc_i = samples.iloc[i]['htc']
    P_mosfet_i = samples.iloc[i]['W']
    T_ambient_i = samples.iloc[i]['T']
    text += 'trial' + str(i+1).zfill(3) + ',{},{},{},\n'.format(htc_i, P_mosfet_i, T_ambient_i)
    
text += '\n'
    
with open('LHS_trials.csv', 'w') as fileh:
    fileh.write(text)