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
    """This function is designed to visualize 3D temperature data using 
    the PyVista library. 
    The function is use to visualizing temperature distributions in 3D space. 
    It provides an intuitive way to analyze spatial temperature variations.
    Input Parameters:
    coords: A 2D array of 3D coordinates (x, y, z) representing points in space.
    temp: A 1D array of temperature values corresponding to the coordinates.
    title: A string for the plot title (default is an empty string).
    cpos: Camera position for the plot (default is a predefined position).
    opacity: Opacity of the points in the plot (default is 1.0, fully opaque).
    filename: If provided, saves the plot as an SVG file with the given filename.
    """

    """Creates a PolyData object from the coordinates and assigns the temperature 
    values as a scalar field."""
    cloud = pv.PolyData(coords)
    cloud['Temperature'] = temp
    
    if cpos==None: #If cpos is not provided, a default camera position is used.
        cpos=[(-1.2432248213022519, 0.051782732203998816, 0.046586637072980934),
          (-1.2202243743135366, 0.004832723247722576, 0.001013101471654293),
          (0.7503808263019662, 0.6114221232897016, -0.25118041856460727)]
    
    # surf = cloud.delaunay_3d()
    
    plotter = pv.Plotter() #Initializes a PyVista Plotter object.
    # plotter = BackgroundPlotter()
    """Adds the PolyData object to the plot with temperature values visualized as 
    colors. Points are rendered as spheres with a specified size and opacity."""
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
    if filename != None: #If a filename is provided, the plot is saved as an SVG file.
        plotter.save_graphic(filename+'.svg')
    plotter.show()

def read_csv_reports(root_dir, i_start, i_end, t_step=1):
    """This function reads multiple CSV files containing simulation data and processes
    them to extract temperature values, time steps, and spatial coordinates.
    Input Parameters:
    root_dir: The root directory containing the CSV files.
    i_start: The starting index of the CSV files to read.
    i_end: The ending index of the CSV files to read.
    t_step: The time step interval for sampling the data (default is 1).
    """
    print(root_dir+'report.{}.csv'.format(str(i_start).zfill(2)))
    df0 = pd.read_csv(root_dir+'report.{}.csv'.format(str(i_start).zfill(2)), sep=',',low_memory=False)
    print(f'df0 dataFrame head {df0.head()}')
    
    time = df0.Time.unique()[:-1] #Extracts unique time steps from the Time column, excluding the last value.
    print(f'time {time} and shape {time.shape}')
    time = time[::t_step] #Samples the time steps based on the t_step interval.
    print(f'time after sampling {time} and shape {time.shape}')
    """The next lines of script, filters the data for the first time step and extracts:
    coords: A DataFrame containing the X, Y, and Z coordinates.
    temp: A 2D array of temperature values for the first time step. 
    [The temp variable stores the temperature values corresponding to the first time step (time[0]) 
    in the dataset. The reshaping ensures that the data is in the correct format for matrix operations]"""
    mask = (df0.Time == time[0]) #Creates a boolean mask that identifies rows in df0 where the Time column matches the first time step in the time array (time[0])
    #print(time[0])
    coords = df0[mask][['X', 'Y', 'Z']][:-1]
    #print(coords.head(20))
    temp = df0[mask]['Value'].values[:-1].reshape(-1, 1) 
    print('shape of intial temp {temp.shape}')
    """Extracts the temperature values for the first time step and reshapes them into a column vector."""
  
    for ti in time[1:]:
        """The loop iterates over time steps (excluding the first one) and appends temperature values 
        corresponding to each time step to the temp array."""
        mask = (df0.Time == ti) # Create a boolean mask to filter rows where the 'Time' column matches the current time step.
        temp = np.append(temp, df0[mask]['Value'].values[:-1].reshape(-1,1), axis=1) 
        """Append the 'Value' column (temperature data) for the current time step to the 'temp' array.
        values[:-1] excludes the last value, and .reshape(-1,1) reshapes it into a column vector.
        axis=1 ensures the new data is appended as additional columns."""
        print(temp[0:1,:], temp.shape)
    del df0 # Delete the DataFrame to free up memory.

    #for i in range(i_start+1, i_end+1): # Loop through the range of file indices.
    #    """The loop proccess multiple CSV files to extract temperature data for specific time
    #    steps and appends it to the temp array"""
    #    df = pd.read_csv(root_dir+'report.{}.csv'.format(str(i).zfill(2)), sep=',',low_memory=False)
    #    print(df.head())
    #    for ti in time: # Iterate over the specified time steps.
    #        mask = (df.Time == ti)
    #        temp = np.append(temp, df[mask]['Value'].values[:-1][:, None], axis=1)
    #        """Append the 'Value' column (temperature data) for the current time step to the `temp` array.
    #        values[:-1]` excludes the last value, and `[:, None]` reshapes it into a column vector.
    #        axis=1` ensures the new data is appended as additional columns."""
    #        print(temp[0:3,:], temp.shape)
    #    del df
    temp_list = [temp]  # Start with the initial `temp` array.
    for i in range(i_start+1, i_end+1):
        """The loop proccess multiple CSV files to extract temperature data for specific time
        steps and appends it to the temp array"""
        df = pd.read_csv(root_dir+'report.{}.csv'.format(str(i).zfill(2)), sep=',', low_memory=False)
        print(df.head())
        for ti in time: # Iterate over the specified time steps.
            mask = (df.Time == ti)
            temp_list.append(df[mask]['Value'].values[:-1].reshape(-1,1))  # Append to the list.
            """Append the 'Value' column (temperature data) for the current time step to the `temp` array.
            values[:-1]` excludes the last value, and `[:, None]` reshapes it into a column vector.
            axis=1` ensures the new data is appended as additional columns."""
            print(temp_list[0][0:3, :], temp_list[0].shape, temp_list[1].shape)
        del df
    temp = np.hstack(temp_list)  # Concatenate all arrays along axis 1.
    print(temp.shape,time.shape,coords.shape)
    return temp, time, coords

#%%
if __name__ == '__main__':
    
    root_dir = 'D:/2025/ROM/ROM_CTD_MOSFET/data/AlChassisCoverPotting_LHS_transient/'
    scaling = 1 # subtract ambient temperature
    # scaling = 2 # subtract ambient temperature, divide by ambient temperature

    create_train_data = False
    if create_train_data:
        t_step = 3
        temp, time, coords = read_csv_reports(root_dir, 1, 60, t_step=t_step)
        
        # df1 = pd.read_csv(root_dir+'report.03.csv', sep=',')
        # df2 = pd.read_csv(root_dir+'report.25.csv', sep=',')
        
        # temp1, time, coords = read_csv_reports(root_dir, 1, 1)
        # temp2, _, _ = read_csv_reports(root_dir, 25, 25)
        data_dir = 'D:/2025/ROM/ROM_CTD_MOSFET/data/lhs_transient_data_tstep/'
        #print(data_dir+f'lhs_transient_data_tstep_{t_step}.npz')
        np.savez(data_dir + f'lhs_transient_data_tstep_{t_step}.npz', time=time, coords=coords, temp=temp)
    
    lhs_transient_data_dir= "D:/2025/ROM/ROM_CTD_MOSFET/data/lhs_transient_data_tstep/"
    # data = np.load('lhs_transient_data.npz')
    data = np.load(lhs_transient_data_dir + 'lhs_transient_data_tstep_3.npz')
    time = data['time']
    coords = data['coords']


    """time: A 1D array of time steps.
    coords: A 2D array of spatial coordinates (e.g., x, y, z).
    temp: A 2D array of temperature values (rows: spatial points, columns: time steps)."""
    del data
    print(time.shape, coords.shape, temp.shape)
    
    factors = ['P_mosfet', 'V_annulus', 'T_ambient']    
    X_lhs = pd.read_csv('LHS_results.csv')[factors]
    X = pd.DataFrame(columns=factors+['Time'])
    for i in range(X_lhs.shape[0]):
        X_i = pd.DataFrame(columns=factors+['Time'])
        X_i['Time'] = time 
        """Sets the Time column to the time array (associating the row 
        with all time steps)."""
        X_i[factors] = X_lhs.iloc[i] 
        """Copies the values of the current row (X_lhs.iloc[i]) into the 
        corresponding columns of X_i."""
        X = pd.concat((X, X_i))
        """The final DataFrame X contains: Repeated rows for each entry in 
        LHS_results.csv, one for each time step in the time array."""
    # X = X.assign(**{'P_mosfet^2': lambda row: row.P_mosfet**2})
    print(X.shape,X_lhs.shape)

    y_idx = np.arange(X.shape[0])
    X_train, X_test, i_train, i_test = train_test_split(X, y_idx, test_size=0.4, random_state=0)
    
    if scaling == 1:
        temp_rise = temp - X['T_ambient'].values.reshape(1,-1)
    else:
        temp_rise = (temp - X['T_ambient'].values.reshape(1,-1))/X['T_ambient'].values.reshape(1,-1)
    
    temp_train = temp_rise[:, i_train]
    temp_test = temp_rise[:, i_test]
    
    U_all, S, Vh = np.linalg.svd(temp_train, full_matrices=False)
    """U: A matrix of shape (m, min(m, n)).
    U_all: Contains the left singular vectors (orthonormal basis for the column space of temp_train).
    S: Singular values (diagonal matrix, stored as a 1D array).
    Vh: Right singular vectors"""
    
    fig, ax = plt.subplots()
    ax.plot(np.arange(1, len(S)+1), np.log10(S), 'o')
    ax.set_xlabel('POD mode')
    ax.set_ylabel('log(Singular value)')
    ax.grid()
    ax.set_title('POD singular values')
    #fig.savefig('lhs_transient_singular_values.png', dpi=300, bbox_inches='tight')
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
    #fig.savefig('lhs_transient_POD_error.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    y_train = coeffs[:, i_train].transpose()
    y_test = coeffs[:, i_test].transpose()
    
    # from scipy.io import savemat
    # savemat('py_to_matlab_data.mat', {'X_train': X_train, 'y_train': y_train,
    #                                   'X_test': X_test, 'y_test': y_test,
    #                                   'U': U, 'coords': coords, 'time': time})
    """The Matern kernel is a covariance function used in Gaussian Process regression. 
    It defines the similarity between two points in the input space based on their distance.
    length_scale=[0.01, 10, 100, 100]:
    Here the length scale for each input dimension.
    In this case, the kernel is applied to a 4-dimensional input space, with different length scales for each dimension:
    Dimension 1: 0.01 (very sensitive to small changes).
    Dimension 2: 10.
    Dimension 3: 100.
    Dimension 4: 100.
    nu=1.5:
    Specifies the smoothness of the kernel. Here, the kernel is once differentiable, meaning the 
    resulting function is relatively smooth but not overly restrictive."""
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
    """trains a Gaussian Process Regressor (GPR) model using the training data. X_train: A DataFrame or array 
    of shape (n_samples, n_features) containing the training input features. 
    X_train: Contains features like P_mosfet, V_annulus, T_ambient, and Time.
    y_train: An array of shape (n_samples, n_targets) containing the target values (e.g., coefficients from 
    the POD decomposition in this case).
    The model learns a mapping from the 4 input features to the 4 target coefficients"""


    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    if n_keep == 1:
        y_pred = y_pred[:, None]
    joblib.dump(model, 'lhs_transient_GPR.joblib') # Save the train model in .joblib file for future use
 
    """Computes the predicted temperature field by reconstructing it from the POD modes and the 
    predicted coefficients obtained from the Gaussian Process Regressor (GPR).
    Reconstructs the predicted temperature field (temp_pred) at all spatial nodes and time steps using:
    U: The matrix of left singular vectors (POD modes).
    y_pred: The predicted POD coefficients for the test data."""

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
    #fig.savefig('lhs_transient_prediction_error.png', dpi=300, bbox_inches='tight')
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
    #fig.savefig('lhs_transient_pred_v_actual.png', dpi=300, bbox_inches='tight')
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
        #fig.savefig('lhs_transient_max_temp_compare_{}.png'.format(i), dpi=300, bbox_inches='tight')
        plt.show()

    plot_contour = True
    if plot_contour:
        i = i_test[400]
        X_i = X.iloc[i]
        P_i, V_i, T_i = X_i['P_mosfet'], X_i['V_annulus'], X_i['T_ambient']
        t_i = X_i['Time']
        
        #c_plot = model.predict(X_i.values[None, :]).transpose()
        c_plot = model.predict(pd.DataFrame([X_i], columns=X_train.columns)).transpose()
        T_plot_pred = T_i + np.dot(U, c_plot)
        
        T_plot = temp[:, i]
        
        title = 'Actual (P_mosfet={:.2f} W, V_annulus={:.2f} GPM, T_ambient={:.2f} C, t={} s)'.format(
            P_i, V_i, T_i, t_i)
        pv_plot_report(coords, T_plot, title=title, opacity=0.95,
                       filename='lhs_transient_contour_actual_{}'.format(i))
        
        title = 'Predicted (P_mosfet={:.2f} W, V_annulus={:.2f} GPM, T_ambient={:.2f} C, t={} s)'.format(
            P_i, V_i, T_i, t_i)
        pv_plot_report(coords, T_plot_pred, title=title, opacity=0.95,
                       filename='lhs_transient_contour_pred_{}'.format(i)) 
# %%
