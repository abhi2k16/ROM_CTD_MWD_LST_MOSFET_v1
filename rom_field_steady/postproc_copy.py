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
    """This function generates a file path for a report file based on the given 
    trial number and path. The trial number, which is converted to a zero-padded 
    string using zfill(2) to ensure it has at least two digits (e.g., 1 becomes 01)"""
    return path + '/report.' + str(trial).zfill(2)

def read_report(filename):
    print('Reading {}'.format(filename))
    """Reads the file using whitespace (\s+) as the delimiter.
    Skips the first 19 rows (likely header or metadata).
    Ignores lines that cannot be parsed (on_bad_lines='skip')."""
    data = pd.read_csv(filename, sep='\s+', skiprows=19, on_bad_lines='skip')
    #print('Shape of original data: {}'.format(data.shape))
    data = data.dropna()
    #print('Shape of data after dropping NaN: {}'.format(data.shape))
    """Removes rows where the Node column contains the string 'Node'.The ~ operator 
    negates the condition, keeping rows where 'Node' does not contain 'Node'."""
    data = data[~data['Node'].str.contains('Node')]
    data = data.astype({'Node': int, 'X': float, 'Y': float, 'Z': float, 'Value': float})
    #print('Shape of data after cleaning: {}'.format(data.shape))
    """Converts the 'Node' column to an integer type and the 'X', 'Y', 'Z', and 'Value'"""
    #print(data.head())
    return data
    

def get_snapshots(trials, path):
    """For each trial: The file path is generated using get_report_file.
    The file is read using read_report, which processes the data into a clean DataFrame.
    The Value column (e.g., temperature) is extracted and reshaped into a column vector ([:, None]). 
    This column vector is appended to the snapshots list.
    After processing all trials, the snapshots list contains column vectors for each trial.
    Outputs:
    coords: A DataFrame containing the spatial coordinates (X, Y, Z) from the last trial.
    np.hstack(snapshots): A 2D NumPy array where each column corresponds to the Value data from a trial."""
    snapshots = []
    for trial in trials:
        filename = get_report_file(trial, path)
        data = read_report(filename)
        snapshots.append(data['Value'].values[:, None])
    coords = data[['X', 'Y', 'Z']]
    return coords, np.hstack(snapshots) #Stack arrays in sequence horizontally (column wise)


def pv_plot_report(data, title='', cpos=None, filename=None):
    """The pv_plot_report function is designed to visualize 3D spatial data using PyVista. 
    It creates a point cloud from the input data and plots it with a scalar field (e.g., temperature)
    for each point.

    This function is used to:
    1. Visualize the actual or predicted temperature distribution in 3D space.
    2. Compare the actual and predicted results by plotting them side by side.
    3. Save the plots for documentation or further analysis."""


    """The pyvista.PolyData() function is used to create a point cloud or polygonal dataset in PyVista, 
    which is a Python library for 3D visualization and mesh processing. This function is commonly used 
    to represent spatial data, such as points, lines, or surfaces, in 3D space.
    
    pv.PolyData(data[['X', 'Y', 'Z']].values):
    Creates a PolyData object using the X, Y, and Z columns from the data DataFrame.
    This represents the spatial coordinates of the points in 3D space.
    
    cloud['Temperature'] = data['Value'].values:
    Adds a scalar field named 'Temperature' to the PolyData object.
    This associates the Value column (e.g., temperature or another scalar field) with each 
    point in the dataset."""
    cloud = pv.PolyData(data[['X','Y','Z']].values)
    cloud['Temperature'] = data['Value'].values
    
    if cpos==None: #If no camera position is provided, a default position is used.
        cpos=[(-1.2432248213022519, 0.051782732203998816, 0.046586637072980934),
         (-1.2202243743135366, 0.004832723247722576, 0.001013101471654293),
         (0.7503808263019662, 0.6114221232897016, -0.25118041856460727)]
    
    # surf = cloud.delaunay_3d()
    
    plotter = pv.Plotter() #Creates a PyVista plotter for rendering the 3D visualization.
    # plotter = BackgroundPlotter()
    """Adds the PolyData object to the plot. Colors the points based on the 'Temperature' scalar field.
    Renders the points as spheres with a specified size."""
    plotter.add_mesh(cloud, scalars='Temperature',
                     render_points_as_spheres=True,
                     point_size=10.,
                     )
    # plotter.add_mesh(surf)
    plotter.camera_position = cpos
    plotter.add_title(title)
    # plotter.enable_eye_dome_lighting()
    """If a filename is provided, saves the plot as an SVG file.
    Displays the plot in an interactive window."""
    if filename != None:
        plotter.save_graphic(filename+'.svg')
    plotter.show()
    
def pv_plot_with_coords(coords, value, title='', cpos=None, filename=None):
    """This function is a wrapper around the pv_plot_report function. It allows
    to visualize 3D spatial data by combining spatial coordinates (coords) with 
    a scalar field (value) and passing the resulting data to pv_plot_report()"""
    coords['Value'] = value
    return pv_plot_report(coords, title, cpos, filename)

def error_func(T_actual, T_recon):
    """This function calculates the difference between the maximum values 
    of two arrays, T_actual and T_recon. This function is used to measure 
    the error between the actual and reconstructed temperature values 
    in dataset"""
    return np.max(T_actual) - np.max(T_recon)

def get_POD_projection(trial, path, U, T_ambient):
    """This function computes the Proper Orthogonal Decomposition (POD) coefficients
    for a given trial and calculates the reconstruction error"""
    data = read_report(get_report_file(trial, path))
    T_actual = data['Value'].values - T_ambient
    c = np.dot(U.T, T_actual[:, None]) 
    #print(f'shape of matrix U: {U.shape}, T_actual: {T_actual.shape} and c: {c.shape}')
    """Projects the actual temperature field (T_actual) onto the POD basis (U) 
    to compute the POD coefficients (c).
    T_actual[:, None] reshapes T_actual 1D array into a 2D column vector with shape (n, 1) 
    to make it compatible for matrix multiplication"""
    T_recon = np.dot(U, c)
    err = mean_squared_error(T_actual, T_recon, squared=False) # RMS error
    # err = error_func(T_actual, T_recon)
    return c, err

def get_reconstruction_error(trial, path, U, c, T_ambient):
    """This function calculates the reconstruction error for a given trial by comparing 
    the actual temperature field with the reconstructed temperature field."""
    data = read_report(get_report_file(trial, path))
    data_recon = np.dot(U, c) + T_ambient
    err = mean_squared_error(data['Value'].values, data_recon, squared=False) # RMS error
    # err = error_func(data['Value'].values, data_recon)
    return err

def ihs(t):
    """This function implements the inverse hyperbolic sine (IHS) transformation"""
    return np.log(t + (t**2 + 1)**0.5)

# def transform_y(y):
#     y[:, 0] = ihs(y[:, 0])
#     return y

# def inv_transform_y(y):
#     y[:, 0] = np.sinh(y[:, 0])
#     return y
#%%
if __name__ == '__main__':
    np.random.seed(0) #sets the seed for NumPy's random number generator to ensure reproducibility of random operations
    path = "D:/2025/ROM/ROM_CTD_MOSFET/data/AlChassisCoverPotting_LHS_MOD_steady"
    
    model_name = 'PTV'
    #model_name = 'PT'
    #model_name = 'P'
    
    if model_name == 'PTV':
        factors = ['P_mosfet', 'V_annulus', 'T_ambient']
    elif model_name == 'PT':
        factors = ['P_mosfet', 'T_ambient']
    elif model_name == 'P':
        factors = ['P_mosfet']
    else:
        print('Bad model name. Check model_name variable!')
        sys.exit(0)
        
    X = pd.read_csv('LHS_results.csv')[factors] #X will contain only the columns specified in factors.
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
    print(f"shape of snapshot {snapshots.shape}, and shape of coords {coords.shape}")
    print(coords.head())
    print(snapshots[0:3])
    #shape of snapshot (29345, 36), and shape of coords (29345, 3)
    for i in range(snapshots.shape[1]):
        snapshots[:, i] = snapshots[:, i] - T_ambient_train.iloc[i]
    
    U, S, Vh = np.linalg.svd(snapshots, full_matrices=False)
    print(f"shape of original U: {U.shape}, Shape of :S {S.shape}, shape of Vh: {Vh.shape}")
    # shape of original U: (29345, 36), Shape of :S (36,), shape of Vh: (36, 36)
    """Performs Singular Value Decomposition (SVD) on the snapshots matrix 
    using NumPy's np.linalg.svd function. This is a key step in Proper Orthogonal 
    Decomposition (POD) for dimensionality reduction and feature extraction.
    For a matrix snapshots of shape (m, n):

    U: A matrix of shape (m, m) (or (m, n) if full_matrices=False) containing the left 
    singular vectors (spatial modes in POD).
    S: A 1D array of length min(m, n) containing the singular values (importance of each mode).
    Vh: A matrix of shape (n, n) (or (n, n) if full_matrices=False) containing the right singular 
    vectors (temporal modes in POD).
    """
    
    fig, ax = plt.subplots()
    ax.stem(np.arange(1, len(S)+1), np.log10(S))
    ax.set_xlabel('POD mode')
    ax.set_ylabel('log(Singular value)')
    ax.grid()
    ax.set_title('POD singular values')
    #fig.savefig('POD_{}_singular_values.png'.format(model_name), dpi=300, bbox_inches='tight')
    #plt.show()
    
    n_keep = 3
    U = U[:, :n_keep] # Keep only the first n_keep POD modes
    print(f"Shape of U (truncated): {U.shape}") #Shape of U (truncated): (29345, 3)
    for i in range(n_keep):
        pv_plot_with_coords(coords, U[:, i], title='POD mode {}'.format(i+1),
                           filename='POD_mode_{}'.format(i+1))
    
    # Get POD coeffs, and check reconstruction error
    trials = y_idx+1
    coeffs = []
    rmse = []
    for i, trial in enumerate(trials):
        c_i, rmse_i = get_POD_projection(trial, path, U, T_ambient.iloc[i])
        print(f"shape of c_i: {c_i.shape}") #shape of c_i: (3, 1)
        coeffs.append(c_i)
        rmse.append(rmse_i)
    coeffs = np.hstack(coeffs) #Combines the list of POD coefficients into a single 2D NumPy array.
    print(f"Shape of coeffs: {coeffs.shape}") #Shape of coeffs: (3, 60)
    rmse = np.array(rmse)
    
    fig, ax = plt.subplots()
    ax.stem(trials[i_train], rmse[i_train], '-o', label='Training set')
    ax.stem(trials[i_test], rmse[i_test], '-o', label='Testing set')
    ax.set_xlabel('Design point')
    ax.set_ylabel('RMS error (C)')
    ax.set_title('POD reconstruction error')
    ax.legend()
    ax.grid()
    #fig.savefig('POD_{}_reconstruction_error.png'.format(model_name), dpi=300, bbox_inches='tight')
    #plt.show()
    # Normalization of the coefficients
    y = np.copy(coeffs.T)
    for i in range(n_keep):
        y[:, i] = y[:, i]/S[i]
        print(f"shape of y[:, {i}]: {y[:, i].shape}") #shape of y[:, 0]: (60,)
    # y = ihs(coeffs.T)
    y_train = y[i_train, :]
    y_test = y[i_test, :]
    print(f"shape of y_train and y_test: {y_train.shape, y_test.shape}")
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
    
    mse_reg = mean_squared_error(y_test, y_test_pred)
    feat = 'P_mosfet'
    # feat = 'T_ambient'
    # feat = 'V_annulus'
    i_sort = X[feat].argsort().values
    for i_coeff in range(n_keep):
        fig, ax = plt.subplots()
        ax.plot(X_train[feat], y_train[:, i_coeff], 'o', label='Training set')
        ax.plot(X_test[feat], y_test[:, i_coeff], 'o', label='Testing set')
        ax.plot(X[feat].iloc[i_sort], y_pred[i_sort, i_coeff], color='red', label='Prediction mean')
        ax.fill_between(X[feat].iloc[i_sort], (y_pred - std_pred)[i_sort, i_coeff], (y_pred + std_pred)[i_sort, i_coeff],
                        color='pink', alpha=0.5, label='Prediction $\pm$ std')
        ax.legend()
        ax.set_xlabel(feat)
        ax.set_ylabel('Coeff. {}'.format(i_coeff+1))
        #fig.savefig('POD_regression_c{}.png'.format(i_coeff+1), dpi=300, bbox_inches='tight')
        plt.show
    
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
    #fig.savefig('POD_{}_prediction_error.png'.format(model_name), dpi=300, bbox_inches='tight')
    plt.show()
    # Save model
    """
    model_save = {'U': U, 'S': S[:n_keep], 'models': models, 'coords': coords.values}
    joblib.dump(model_save, 'POD_{}_ROM.joblib'.format(model_name))"""
    
    # Compare with predicted temperature
    n_test = 1 #Number of test cases
    for i_plot in i_test[0:n_test]:
        #i_plot = i_test[2]
        data_plot = read_report(get_report_file(i_plot+1, path))
        pv_plot_report(data_plot, title='Actual (Trial {})'.format(i_plot+1),
                        filename='POD_{}_trial_{}_actual'.format(model_name, i_plot+1))
        pred_plot = np.dot(U, c_pred[:, i_plot][:, None]) + T_ambient.iloc[i_plot]
        pv_plot_with_coords(coords, pred_plot, title='Prediction (Trial {})'.format(i_plot+1),
                            filename='POD_{}_trial_{}_predict'.format(model_name, i_plot+1))
#%%
"""
def pv_plot_with_coords(
        coords, value, title='', 
        cpos=None, filename=None):
    coords['Value'] = value
    return pv_plot_report(coords, title, 
                          cpos, filename)

n_test = 3 #Number of test cases
for i_plot in i_test[0:n_test]:
    data_plot = read_report(get_report_file(i_plot+1, path))
    pv_plot_report(data_plot, title='Actual (Trial {})'.format(i_plot+1),
                    filename='POD_{}_trial_{}_actual'.format(model_name, i_plot+1))
    pred_plot = np.dot(U, c_pred[:, i_plot][:, None]) + T_ambient.iloc[i_plot]
    pv_plot_with_coords(coords, pred_plot, title='Prediction (Trial {})'.format(i_plot+1),
                        filename='POD_{}_trial_{}_predict'.format(model_name, i_plot+1))"""