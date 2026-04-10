# -*- coding: utf-8 -*-
"""
Created on Tue Aug  8 18:15:22 2023

@author: JChakkungalthodikay
"""

# # from ansys.dpf import post
# import ansys.dpf.core as dpf

# simpath = 'D:\\Work\\2023\\Q3\\Thermal ROM\\icepak_project\\results\\AlChassisCoverPotting_LHS\\'
# trial = 'trial001.cfd'
# trialpath = simpath+trial

# # sim = post.FluidSimulation(cas=[trialpath+'.cas'], dat=[trialpath+'.dat'])

# ds = dpf.DataSources()
# ds.set_result_file_path('trial001.cfd.cas', "cas")
# ds.add_file_path('trial001.cfd.dat', "dat")
# streams = dpf.operators.metadata.streams_provider(data_sources=ds)
# rinfo = dpf.operators.metadata.result_info_provider(streams_container=streams).eval()
# print(rinfo)
#%%
import numpy as np
import pandas as pd
import pyvista as pv
# from pyvistaqt import BackgroundPlotter
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import BayesianRidge
import joblib
import sys
#%%
def get_report_file(trial, path):
    return path + '/report.' + str(trial).zfill(2)

def read_report(filename):
    print('Reading {} ...'.format(filename))
    data = pd.read_csv(filename, sep='\s+', skiprows=19, on_bad_lines='skip')
    data = data.dropna()
    data = data[~data['Node'].str.contains('Node')]
    data = data.astype({'Node': int, 'X': float, 'Y': float, 'Z': float, 'Value': float})
    return data

def get_snapshots(trials, path):
    snapshots = []
    for trial in trials:
        filename = get_report_file(trial, path)
        data = read_report(filename)
        snapshots.append(data['Value'].values[:, None])
    coords = data[['X', 'Y', 'Z']]
    return coords, np.hstack(snapshots)

def pv_plot_report(data, title='', cpos=None, filename=None):
    cloud = pv.PolyData(data[['X','Y','Z']].values)
    cloud['Temperature'] = data['Value'].values
    
    if cpos==None:
        cpos=[(-1.2432248213022519, 0.051782732203998816, 0.046586637072980934),
         (-1.2202243743135366, 0.004832723247722576, 0.001013101471654293),
         (0.7503808263019662, 0.6114221232897016, -0.25118041856460727)]
    
    # surf = cloud.delaunay_3d()
    
    plotter = pv.Plotter()
    # plotter = BackgroundPlotter()
    plotter.add_mesh(cloud, scalars='Temperature',
                     render_points_as_spheres=True,
                     point_size=10.,
                     )
    # plotter.add_mesh(surf)
    plotter.camera_position = cpos
    plotter.add_title(title)
    # plotter.enable_eye_dome_lighting()
    if filename != None:
        plotter.save_graphic(filename+'.svg')
    plotter.show()
    
def pv_plot_with_coords(coords, value, title='', cpos=None, filename=None):
    coords['Value'] = value
    return pv_plot_report(coords, title, cpos, filename)

def error_func(T_actual, T_recon):
    return np.max(T_actual) - np.max(T_recon)

def get_POD_projection(trial, path, U, T_ambient):
    data = read_report(get_report_file(trial, path))
    T_actual = data['Value'].values - T_ambient
    c = np.dot(U.T, T_actual[:, None])
    T_recon = np.dot(U, c)
    err = mean_squared_error(T_actual, T_recon, squared=False) # RMS error
    # err = error_func(T_actual, T_recon)
    return c, err

def get_reconstruction_error(trial, path, U, c, T_ambient):
    data = read_report(get_report_file(trial, path))
    data_recon = np.dot(U, c) + T_ambient
    err = mean_squared_error(data['Value'].values, data_recon, squared=False) # RMS error
    # err = error_func(data['Value'].values, data_recon)
    return err

def ihs(t):
    return np.log(t + (t**2 + 1)**0.5)


# def transform_y(y):
#     y[:, 0] = ihs(y[:, 0])
#     return y

# def inv_transform_y(y):
#     y[:, 0] = np.sinh(y[:, 0])
#     return y
#%%
if __name__ == '__main__':
    np.random.seed(0)
    path = "D:/2025/ROM/ROM_CTD_MOSFET/Data/AlChassisCoverPotting_LHS_MOD_steady/AlChassisCoverPotting_LHS_MOD"
    
    # model_name = 'PTV'
    # model_name = 'PT'
    model_name = 'P'
    
    if model_name == 'PTV':
        factors = ['P_mosfet', 'V_annulus', 'T_ambient']
    elif model_name == 'PT':
        factors = ['P_mosfet', 'T_ambient']
    elif model_name == 'P':
        factors = ['P_mosfet']
    else:
        print('Bad model name. Check model_name variable!')
        sys.exit(0)
        
    X = pd.read_csv('LHS_results.csv')[factors]
    # X = X.assign(**{'P_mosfet^2': lambda row: row.P_mosfet**2})
    y_idx = np.arange(X.shape[0])
    X_train, X_test, i_train, i_test = train_test_split(X, y_idx, test_size=0.4, random_state=0)
    
    T_ambient = pd.read_csv('LHS_results.csv')['T_ambient']
    T_ambient_train = T_ambient[i_train]
    T_ambient_test = T_ambient[i_test]
    
    # trial = 9
    # report = path+'/report.'+str(trial).zfill(2)
    
    # data = read_report(report)
    # pv_plot(data, title='Trial 1', filename='test_3d')
    
    trials_train = i_train+1
    coords, snapshots = get_snapshots(trials_train, path)
    for i in range(snapshots.shape[1]):
        snapshots[:, i] = snapshots[:, i] - T_ambient_train.iloc[i]
    
    U, S, Vh = np.linalg.svd(snapshots, full_matrices=False)
    
    fig, ax = plt.subplots()
    ax.stem(np.arange(1, len(S)+1), np.log10(S))
    ax.set_xlabel('POD mode')
    ax.set_ylabel('log(Singular value)')
    ax.grid()
    ax.set_title('POD singular values')
    fig.savefig('POD_{}_singular_values.png'.format(model_name), dpi=300, bbox_inches='tight')
    
    n_keep = 3
    U = U[:, :n_keep]
    # for i in range(n_keep):
    #     pv_plot_with_coords(coords, U[:, i], title='POD mode {}'.format(i+1),
    #                         filename='POD_mode_{}'.format(i+1))
    
    
    # Get POD coeffs, and check reconstruction error
    trials = y_idx+1
    coeffs = []
    rmse = []
    for i, trial in enumerate(trials):
        c_i, rmse_i = get_POD_projection(trial, path, U, T_ambient.iloc[i])
        coeffs.append(c_i)
        rmse.append(rmse_i)
    coeffs = np.hstack(coeffs)
    rmse = np.array(rmse)
    
    fig, ax = plt.subplots()
    ax.stem(trials[i_train], rmse[i_train], '-o', label='Training set')
    ax.stem(trials[i_test], rmse[i_test], '-o', label='Testing set')
    ax.set_xlabel('Design point')
    ax.set_ylabel('RMS error (C)')
    ax.set_title('POD reconstruction error')
    ax.legend()
    ax.grid()
    fig.savefig('POD_{}_reconstruction_error.png'.format(model_name), dpi=300, bbox_inches='tight')
    
    y = np.copy(coeffs.T)
    for i in range(n_keep):
        y[:, i] = y[:, i]/S[i]
    # y = ihs(coeffs.T)
    y_train = y[i_train, :]
    y_test = y[i_test, :]
    models = []
    for i in range(y.shape[1]):
        models.append(BayesianRidge(tol=1e-6, fit_intercept=True, compute_score=True))
        models[i].fit(X_train, y_train[:, i])
        print('Model {}, R2 score (train): {}'.format(i, models[i].score(X_train, y_train[:, i])))
    
    y_test_pred = np.zeros(y_test.shape)
    y_pred = np.zeros(y.shape)
    std_pred = np.zeros(y.shape)
    for i in range(y.shape[1]):
        y_test_pred[:, i] = models[i].predict(X_test)
        print('Model {}, R2 score (test): {}'.format(i, models[i].score(X_test, y_test[:, i])))
        y_pred[:, i], std_pred[:, i] = models[i].predict(X, return_std=True)
    
    # mse_reg = mean_squared_error(y_test, y_test_pred)
    
    # feat = 'P_mosfet'
    # # feat = 'T_ambient'
    # # feat = 'V_annulus'
    # i_sort = X[feat].argsort().values
    # for i_coeff in range(n_keep):
    #     fig, ax = plt.subplots()
    #     ax.plot(X_train[feat], y_train[:, i_coeff], 'o', label='Training set')
    #     ax.plot(X_test[feat], y_test[:, i_coeff], 'o', label='Testing set')
    #     ax.plot(X[feat].iloc[i_sort], y_pred[i_sort, i_coeff], color='red', label='Prediction mean')
    #     ax.fill_between(X[feat].iloc[i_sort], (y_pred - std_pred)[i_sort, i_coeff], (y_pred + std_pred)[i_sort, i_coeff],
    #                     color='pink', alpha=0.5, label='Prediction $\pm$ std')
    #     ax.legend()
    #     ax.set_xlabel(feat)
    #     ax.set_ylabel('Coeff. {}'.format(i_coeff+1))
    #     fig.savefig('POD_regression_c{}.png'.format(i_coeff+1), dpi=300, bbox_inches='tight')
    
    c_pred = np.copy(y_pred.T)
    for i in range(n_keep):
        c_pred[i, :] = c_pred[i, :]*S[i]
    # c_pred = np.sinh(y_pred.T)
    rmse_pred = []
    for i, trial in enumerate(trials):
        rmse_i = get_reconstruction_error(trial, path, U, c_pred[:, i][:, None], T_ambient.iloc[i])
        rmse_pred.append(rmse_i)
    rmse_pred = np.array(rmse_pred)
    
    fig, ax = plt.subplots()
    ax.stem(trials[i_train], rmse_pred[i_train], '-o', label='Training set')
    ax.stem(trials[i_test], rmse_pred[i_test], '-o', label='Testing set')
    ax.set_xlabel('Design point')
    ax.set_ylabel('RMS error (C)')
    ax.set_title('Prediction error')
    ax.legend()
    ax.grid()
    fig.savefig('POD_{}_prediction_error.png'.format(model_name), dpi=300, bbox_inches='tight')
    
    # Save model
    model_save = {'U': U, 'S': S[:n_keep], 'models': models, 'coords': coords.values}
    joblib.dump(model_save, 'POD_{}_ROM.joblib'.format(model_name))
    
    # Compare with predicted temperature
    i_plot = i_test[0]
    data_plot = read_report(get_report_file(i_plot+1, path))
    pv_plot_report(data_plot, title='Actual (Trial {})'.format(i_plot+1),
                    filename='POD_{}_trial_{}_actual'.format(model_name, i_plot+1))
    pred_plot = np.dot(U, c_pred[:, i_plot][:, None]) + T_ambient.iloc[i_plot]
    pv_plot_with_coords(coords, pred_plot, title='Prediction (Trial {})'.format(i_plot+1),
                        filename='POD_{}_trial_{}_predict'.format(model_name, i_plot+1))
# %%
