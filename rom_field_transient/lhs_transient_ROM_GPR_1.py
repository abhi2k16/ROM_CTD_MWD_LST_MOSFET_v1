# -*- coding: utf-8 -*-
"""
Created on Wed Sep 27 16:33:53 2023

@author: JChakkungalthodikay
"""
#%%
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
import pyvista as pv
#%%
def pv_plot_report(coords, temp, title='', cpos=None, opacity=1.0, filename=None):
    cloud = pv.PolyData(coords)
    cloud['Temperature'] = temp
    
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
                     opacity=opacity
                     )
    # plotter.add_mesh(surf)
    plotter.camera_position = cpos
    plotter.add_title(title, font_size=8)
    plotter.show_axes()
    # plotter.enable_eye_dome_lighting()
    if filename != None:
        plotter.save_graphic(filename+'.svg')
    plotter.show()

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
#%%

if __name__ == '__main__':
    
    root_dir = 'D:/2025/ROM/ROM_CTD_MOSFET/data/AlChassisCoverPotting_LHS_transient/'
    scaling = 1 # subtract ambient temperature
    # scaling = 2 # subtract ambient temperature, divide by ambient temperature
    
    create_train_data = True
    if create_train_data:
        t_step = 10
        temp, time, coords = read_csv_reports(root_dir, 1, 60, t_step=t_step)
        
        # df1 = pd.read_csv(root_dir+'report.03.csv', sep=',')
        # df2 = pd.read_csv(root_dir+'report.25.csv', sep=',')
        
        # temp1, time, coords = read_csv_reports(root_dir, 1, 1)
        # temp2, _, _ = read_csv_reports(root_dir, 25, 25)
        
        np.savez('lhs_transient_data_tstep_{}.npz'.format(t_step), time=time, coords=coords, temp=temp)
    """   
    data_path = "D:/2025/ROM/ROM_CTD_MOSFET/data/lhs_transient_data_tstep/lhs_transient_data_tstep_1.npz"
    # data = np.load('lhs_transient_data.npz')
    data = np.load('lhs_transient_data_tstep_1.npz')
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
    X_train, X_test, i_train, i_test = train_test_split(X, y_idx, test_size=0.4, random_state=0)
    
    if scaling == 1:
        temp_rise = temp - X['T_ambient'].values[None,:]
    else:
        temp_rise = (temp - X['T_ambient'].values[None,:])/X['T_ambient'].values[None,:]
    
    temp_train = temp_rise[:, i_train]
    temp_test = temp_rise[:, i_test]
    
    U_all, S, Vh = np.linalg.svd(temp_train, full_matrices=False)
    
    fig, ax = plt.subplots()
    ax.plot(np.arange(1, len(S)+1), np.log10(S), 'o')
    ax.set_xlabel('POD mode')
    ax.set_ylabel('log(Singular value)')
    ax.grid()
    ax.set_title('POD singular values')
    fig.savefig('lhs_transient_singular_values.png', dpi=300, bbox_inches='tight')
    plt.show()

    # S_threshold = 0.9999
    # S_sum = np.cumsum(S)/np.sum(S)
    # n_keep = (S_sum>S_threshold).argmax()
    n_keep = 4
    
    U = U_all[:, :n_keep]
    # for i in range(n_keep):
    #     pv_plot_report(coords, U[:, i], title='POD mode {}'.format(i+1), opacity=0.95,
    #                    filename='lhs_transient_POD_mode_{}'.format(i))
    
    coeffs = np.dot(np.transpose(U), temp_rise)
    temp_recon = np.dot(U, coeffs)
    rms_err_recon = np.sqrt(np.mean(np.square(temp_rise-temp_recon), axis=0))
    
    fig, ax = plt.subplots()
    # ax.plot(np.arange(1, temp.shape[1]+1), rms_err_recon, 'o')
    ax.plot(i_train, rms_err_recon[i_train], 'o', label='Training set')
    ax.plot(i_test, rms_err_recon[i_test], 'o', label='Testing set')
    ax.set_xlabel('Sample #')
    if scaling == 1:
        ax.set_ylabel('RMS error (C)')
    else:
        ax.set_ylabel('RMS error $(\Delta T/T_{ambient})$')
    ax.set_title('POD reconstruction error')
    ax.grid()
    ax.legend()
    fig.savefig('lhs_transient_POD_error.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    y_train = coeffs[:, i_train].transpose()
    y_test = coeffs[:, i_test].transpose()
    
    # from scipy.io import savemat
    # savemat('py_to_matlab_data.mat', {'X_train': X_train, 'y_train': y_train,
    #                                   'X_test': X_test, 'y_test': y_test,
    #                                   'U': U, 'coords': coords, 'time': time})
    
    if scaling == 1:
        kernel = Matern(length_scale=[0.01, 10, 100, 100], nu=1.5)
    elif scaling == 2:
        kernel = Matern(length_scale=[0.1, 10, 100, 10], nu=1.5)
    # kernel = Matern(length_scale=np.ones(X.shape[1]))
    model = GaussianProcessRegressor(kernel=kernel)
    
    # # length_scales = [[l1, l2, l3, l4] for l1 in np.logspace(-2, 2, 5) for l2 in np.logspace(-2, 2, 5)
    # #                   for l3 in np.logspace(-2, 2, 5) for l4 in np.logspace(-2, 2, 5)]
    # length_scales = [[l1, l2, l3, l4] for l1 in np.logspace(-2, 2, 5) for l2 in np.logspace(-2, 2, 5)
    #                   for l3 in np.logspace(-2, 2, 5) for l4 in np.logspace(-2, 2, 5)]
    # kernels = [Matern(length_scale=li, nu=1.5) for li in length_scales]
    # param_grid = {'kernel': kernels}
    # model = GridSearchCV(GaussianProcessRegressor(), param_grid, cv=5,
    #                       scoring='neg_root_mean_squared_error', n_jobs=-1)
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    if n_keep == 1:
        y_pred = y_pred[:, None]
    joblib.dump(model, 'lhs_transient_GPR.joblib')
    
    temp_pred = np.dot(U, y_pred.transpose())
    rms_err_pred = np.sqrt(np.mean(np.square(temp_test-temp_pred), axis=0))
    
    y_pred_train = model.predict(X_train)
    if n_keep == 1:
        y_pred_train = y_pred_train[:, None]
    temp_pred_train = np.dot(U, y_pred_train.transpose())
    rms_err_pred_train = np.sqrt(np.mean(np.square(temp_train-temp_pred_train), axis=0))
    
    fig, ax = plt.subplots()
    ax.plot(i_test, rms_err_pred, 'o', label='Testing set')
    ax.plot(i_train, rms_err_pred_train, 'o', label='Training set')
    ax.set_xlabel('Sample #')
    if scaling == 1:
        ax.set_ylabel('RMS error (C)')
    else:
        ax.set_ylabel('RMS error $(\Delta T/T_{ambient})$')
    ax.set_title('Prediction error')
    ax.legend()
    ax.grid()
    fig.savefig('lhs_transient_prediction_error.png', dpi=300, bbox_inches='tight')
    plt.show()

    nrows = round(y_pred.shape[1]**0.5)
    ncols = math.ceil(y_pred.shape[1]/nrows)
    fig, ax = plt.subplots(nrows=nrows, ncols=ncols)
    k = 0
    for ax_j in ax.flatten():
        if k < y_pred.shape[1]:
            ax_j.plot(y_test[:, k], y_pred[:, k], 'o')
            ax_j.axline([0, 0], [1, 1], c='k')
            ax_j.set_title('$c_{}$'.format(k))
            # ax_j.set_xlabel
        else:
            fig.delaxes(ax_j)
        k = k + 1
    fig.supxlabel('Actual')
    fig.supylabel('Predicted')
    plt.tight_layout()
    fig.savefig('lhs_transient_pred_v_actual.png', dpi=300, bbox_inches='tight')
    plt.show()

    plot_history = True
    if plot_history:
        i = i_test[150]
        X_i = X.iloc[i]
        P_i, V_i, T_i = X_i['P_mosfet'], X_i['V_annulus'], X_i['T_ambient']
        # q_i = 'P_mosfet == {} and V_annulus=={} and T_ambient=={}'.format(P_i, V_i, T_i)
        # X_plot = X.query(q_i)
        # X_plot = X_plot.sort_values(by='Time')
        
        mask = (X.P_mosfet == P_i) & (X.V_annulus == V_i) & (X.T_ambient == T_i)
        # X_plot = X[mask]
        # t_plot = np.linspace(time[0], time[-1], 500)
        t_plot = time
        X_plot = pd.DataFrame({'P_mosfet': P_i, 'V_annulus': V_i, 'T_ambient': T_i, 'Time': t_plot})
        
        c_plot, std_plot = model.predict(X_plot, return_std=True)
        if n_keep == 1:
            c_plot = c_plot[:, None]
            std_plot = std_plot[:, None]
        c_plot = c_plot.transpose()
        std_plot = std_plot.transpose()
        
        # find node with max. temperature at last time step
        dT_last = np.dot(U, c_plot[:, -1])
        i_max = np.argmax(dT_last)
        
        if scaling == 1:
            T_plot_pred = T_i + np.dot(U[i_max, :], c_plot)
            T_plot_upper = T_i + np.dot(U[i_max, :], (c_plot+std_plot))
            T_plot_lower = T_i + np.dot(U[i_max, :], (c_plot-std_plot))
        else:
            T_plot_pred = T_i + np.dot(U[i_max, :], c_plot)*T_i
            T_plot_upper = T_i + np.dot(U[i_max, :], (c_plot+std_plot))*T_i
            T_plot_lower = T_i + np.dot(U[i_max, :], (c_plot-std_plot))*T_i
        
        T_plot = temp[i_max, mask]
        
        fig, ax = plt.subplots()
        ax.plot(time, T_plot, 'o', label='Actual')
        ax.plot(t_plot, T_plot_pred, '-r', label='Prediction')
        # ax.plot(t_plot, T_plot_upper, '--r', label='Prediction+std')
        # ax.plot(t_plot, T_plot_lower, '--g', label='Prediction-std')
        ax.fill_between(t_plot, T_plot_lower, T_plot_upper, color='tab:red', alpha=0.25)
        ax.set_xlabel('Time (s)')
        ax.set_ylabel('Temperature (C)')
        ax.legend()
        ax.grid()
        ax.set_title('P_mosfet={:.2f} W, V_annulus={:.2f} GPM, T_ambient={:.2f} C'.format(
            P_i, V_i, T_i))
        fig.savefig('lhs_transient_max_temp_compare_{}.png'.format(i), dpi=300, bbox_inches='tight')
        plt.show()

    plot_contour = False
    if plot_contour:
        i = i_test[400]
        X_i = X.iloc[i]
        P_i, V_i, T_i = X_i['P_mosfet'], X_i['V_annulus'], X_i['T_ambient']
        t_i = X_i['Time']
        
        c_plot = model.predict(X_i.values[None, :]).transpose()
        T_plot_pred = T_i + np.dot(U, c_plot)
        
        T_plot = temp[:, i]
        
        title = 'Actual (P_mosfet={:.2f} W, V_annulus={:.2f} GPM, T_ambient={:.2f} C, t={} s)'.format(
            P_i, V_i, T_i, t_i)
        pv_plot_report(coords, T_plot, title=title, opacity=0.95,
                       filename='lhs_transient_contour_actual_{}'.format(i))
        
        title = 'Predicted (P_mosfet={:.2f} W, V_annulus={:.2f} GPM, T_ambient={:.2f} C, t={} s)'.format(
            P_i, V_i, T_i, t_i)
        pv_plot_report(coords, T_plot_pred, title=title, opacity=0.95,
                       filename='lhs_transient_contour_pred_{}'.format(i))"""
        
# %%
