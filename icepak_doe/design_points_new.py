# -*- coding: utf-8 -*-
"""
Created on Fri Jul 14 17:13:53 2023

@author: JChakkungalthodikay
"""
#%%
import numpy as np
from scipy.stats import qmc
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from pyDOE2 import ccdesign, lhs
from scipy.stats.distributions import uniform
from mpl_toolkits.mplot3d import Axes3D
from convective_heat_transfer_coeff import get_heat_transfer_coeff
#%%
if __name__ == '__main__':
    
    # T_C = 175 # C (temperature)
    # P_psi = 4000 # psi (pressure)
    # Q_GPM = 96 # gallons/min. (flow rate)
    
    T_0 = 175 # C (temperature)
    # P_0 = 4000 # psi (pressure)
    Q_0 = 96 # GPM (flow rate)
    W_0 = 3 # W (power dissipation)
    
    # nominal = [W_0, Q_0, T_0, P_0]
    nominal = [W_0, Q_0, T_0]
    lower = [0.5*xx for xx in nominal]
    upper = [1.5*xx for xx in nominal]
    
    loc = lower
    scale = [xx-yy for (xx, yy) in zip(upper, lower)]
    
    n_params = len(nominal)
    n_samples = 20*n_params # recommended number is 10*n_params (https://www.asc.ohio-state.edu/statistics/comp_exp//jour.club/LoeppkySacksWelch_TNX2009.pdf)
    
    sampler = qmc.LatinHypercube(d=n_params, optimization='random-cd', seed=0)
    sample_0 = sampler.random(n=n_samples)
    sample = qmc.scale(sample_0, lower, upper)
    
    # sample = lhs(n_params, samples=n_samples, criterion='centermaximin')
    # for i in range(n_params):
    #     sample[:, i] = uniform(loc=loc[i], scale=scale[i]).ppf(sample[:, i])
        
    # sample = ccdesign(n_params, center=(0, 1), face='ccf')
    # sample = sample*0.5 + 1
    # for i in range(n_params):
    #     sample[:, i] = sample[:, i] * nominal[i]
    
    df = pd.DataFrame(sample, columns=['W', 'Q', 'T'])
    htc = np.zeros((df.shape[0], ))
    for i in range(df.shape[0]):
        htc[i] = get_heat_transfer_coeff(df['T'][i], 4000, df['Q'][i])
    df['htc'] = htc
    
    # sns.pairplot(df)
    fig = plt.figure()
    ax = fig.add_subplot(projection='3d')
    ax.view_init(elev=17, azim=-19)
    ax.scatter(df['W'], df['Q'], df['T'])
    ax.set_xlabel('Power dissipation (W)')
    ax.set_ylabel('FLow rate (GPM)')
    ax.set_zlabel('Temperature (C)')
    fig.savefig('LHS_samples.png', dpi=300)
    
    df.round(2).to_csv('LHS_samples_2.csv')
# %%
