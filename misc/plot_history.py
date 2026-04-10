# -*- coding: utf-8 -*-
"""
Created on Wed Sep 27 16:33:53 2023

@author: JChakkungalthodikay
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern
from sklearn.model_selection import GridSearchCV
import joblib
import math
#import pyvista as pv

def read_csv_reports(root_dir, i_start, i_end, t_step=10):
    
    df0 = pd.read_csv(root_dir+'report.{}.csv'.format(str(i_start).zfill(2)), sep=',')
    
    time = df0.Time.unique()[:-1]
    time = time[::t_step]
    
    mask = (df0.Time == time[0])
    coords = df0[mask][['X', 'Y', 'Z']][:-1]
    temp = df0[mask]['Value'].values[:-1][:, None]
    for ti in time[1:]:
        mask = (df0.Time == ti)
        temp = np.append(temp, df0[mask]['Value'].values[:-1][:, None], axis=1)
    del df0
    
    for i in range(i_start+1, i_end+1):
        df = pd.read_csv(root_dir+'report.{}.csv'.format(str(i).zfill(2)), sep=',')
        for ti in time:
            mask = (df.Time == ti)
            temp = np.append(temp, df[mask]['Value'].values[:-1][:, None], axis=1)
        del df
    
    return temp, time, coords


if __name__ == '__main__':
    
    root_dir = 'icepak_project/results/AlChassisCoverPotting_LHS_transient/'
    scaling = 1 # subtract ambient temperature
    # scaling = 2 # subtract ambient temperature, divide by ambient temperature
    
    # data = np.load('lhs_transient_data.npz')
    data = np.load('lhs_transient_data_tstep_2.npz')
    time = data['time']
    coords = data['coords']
    temp = data['temp']
    del data
    
    
    factors = ['P_mosfet', 'V_annulus', 'T_ambient']    
    X_lhs = pd.read_csv('LHS_results.csv')[factors]
    X = pd.DataFrame(columns=factors+['Time'])
    for i in range(X_lhs.shape[0]):
        X_i = pd.DataFrame(columns=factors+['Time'])
        X_i['Time'] = time
        X_i[factors] = X_lhs.iloc[i]
        X = pd.concat((X, X_i))
    # X = X.assign(**{'P_mosfet^2': lambda row: row.P_mosfet**2})
    y_idx = np.arange(X.shape[0])
    
    i = 45
    X_i = X_lhs.iloc[i]
    P_i, V_i, T_i = X_i['P_mosfet'], X_i['V_annulus'], X_i['T_ambient']
    # q_i = 'P_mosfet == {} and V_annulus=={} and T_ambient=={}'.format(P_i, V_i, T_i)
    # X_plot = X.query(q_i)
    # X_plot = X_plot.sort_values(by='Time')
        
    mask = (X.P_mosfet == P_i) & (X.V_annulus == V_i) & (X.T_ambient == T_i)
    # X_plot = X[mask]
    # t_plot = np.linspace(time[0], time[-1], 500)
    t_plot = time
    X_plot = pd.DataFrame({'P_mosfet': P_i, 'V_annulus': V_i, 'T_ambient': T_i, 'Time': t_plot})
        
    # find node with max. temperature at last time step
    # dT_last = np.dot(U, c_plot[:, -1])
    i_max = np.argmax(temp[:, mask][:, -1], axis=0)
    #     
    T_plot = temp[i_max, mask]

    #np.savetxt('lhs_transient_{}.csv'.format(i+1), np.column_stack((time, T_plot)))

    data_mlab = pd.read_excel('D:/Work/New_Export.xlsx')
        
    fig, ax = plt.subplots()
    ax.plot(data_mlab['time'], data_mlab['Die_Temp'], '-', label='Simscape')
    ax.plot(time, T_plot, 'o', label='CFD')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Temperature (C)')
    ax.legend()
    ax.grid()
    ax.set_title('P_mosfet={:.2f} W, V_annulus={:.2f} GPM, T_ambient={:.2f} C'.format(
        P_i, V_i, T_i))
    fig.savefig('lhs_transient_history_{}.png'.format(i+1), dpi=300, bbox_inches='tight')
        
        
        