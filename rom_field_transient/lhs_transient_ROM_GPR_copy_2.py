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
    print(f'df0 shape {df0.shape} and columns {df0.columns}')
    print(df0.head())
    print(df0.tail()) 
    t_time_value = 0  # Replace with your desired tTime value
    count = len(df0[df0['Time'] == t_time_value])
    print(f"Number of rows with tTime = {t_time_value}: {count}")
    
    time = df0.Time.unique()[:-1] #Extracts unique time steps from the Time column, excluding the last value.
    print(f'printing all unique time steps {time} and shape of same {time.shape}')
    time = time[::t_step] #Samples the time steps based on the t_step interval.
    print(f'time steps after sampling {time} and shape of same {time.shape}')
    """The next lines of script, filters the data for the first time step and extracts:
    coords: A DataFrame containing the X, Y, and Z coordinates.
    temp: A 2D array of temperature values for the first time step. 
    [The temp variable stores the temperature values corresponding to the first time step (time[0]) 
    in the dataset. The reshaping ensures that the data is in the correct format for matrix operations]"""
    mask = (df0.Time == time[0]) #Creates a boolean mask that identifies rows in df0 where the Time column matches the first time step in the time array (time[0])
    #print(time[0])
    coords = df0[mask][['X', 'Y', 'Z']][:-1]
    print(coords.head())
    temp = df0[mask]['Value'].values[:-1].reshape(-1, 1) 
    print(f'shape of intial temp {temp.shape}')
    """Extracts the temperature values for the first time step and reshapes them into a column vector."""
  
    for ti in time[1:]:
        """The loop iterates over time steps (excluding the first one) and appends temperature values 
        corresponding to each time step to the temp array."""
        mask = (df0.Time == ti) # Create a boolean mask to filter rows where the 'Time' column matches the current time step.
        #print(f'ti is {ti} and mask: {mask}') 
        temp = np.append(temp, df0[mask]['Value'].values[:-1].reshape(-1,1), axis=1) 
        """Append the 'Value' column (temperature data) for the current time step to the 'temp' array.
        values[:-1] excludes the last value, and .reshape(-1,1) reshapes it into a column vector.
        axis=1 ensures the new data is appended as additional columns."""
        print(f'ti is {ti} and temp[0:1,:] is {temp[0:1,:]}, temp shape {temp.shape}')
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
    print(f'shape of appended temp {temp.shape}')
    temp_list = [temp]  
    for i in range(i_start+1, i_end+1):
        """The loop proccess multiple CSV files to extract temperature data for specific time
        steps and appends it to the temp array"""
        df = pd.read_csv(root_dir+'report.{}.csv'.format(str(i).zfill(2)), sep=',', low_memory=False)
        print(df.head())
        for ti in time: # Iterate over the specified sampled time steps.
            #print(f'ti is {ti} and df shape {df.shape}') 
            mask = (df.Time == ti)
            temp_mask = df[mask]['Value'].values[:-1].reshape(-1,1)
            temp_list.append(temp_mask)
            #temp_list.append(df[mask]['Value'].values[:-1].reshape(-1,1))  
            """Append the 'Value' column (temperature data) for the current time step to the 'temp' array.
            values[:-1]` excludes the last value, and `[:, None]` reshapes it into a column vector.
            axis=1` ensures the new data is appended as additional columns."""
            #print(f'shape of temp mask {temp_mask.shape}')
            #print(f'length of temp_list {len(temp_list)}')
            #print(temp_list[0].shape, temp_list[1].shape)
            #print(f'ti is {ti} and temp_list[0:1,:] is {temp_list[0][:1,:]}, temp_list shape {temp_list[0].shape}')   
        del df
    print(f'shape of appended temp_list {temp_list[0].shape} {temp_list[1].shape} {temp_list[2].shape}') 
    print(f'length of appended temp_list {len(temp_list)}')
    temp = np.hstack(temp_list)  # Concatenate all arrays along axis 1.
    print(temp.shape,time.shape,coords.shape)
    return temp, time, coords

#%%
if __name__ == '__main__':
    root_dir = 'D:/2025/ROM/ROM_CTD_MOSFET/data/AlChassisCoverPotting_LHS_transient/'
    scaling = 1 # subtract ambient temperature
    # scaling = 2 # subtract ambient temperature, divide by ambient temperature
    temp, time, coords = read_csv_reports(root_dir, 1, 4, t_step=3)
# %%
factors = ['P_mosfet', 'V_annulus', 'T_ambient']    
X_lhs = pd.read_csv('LHS_results.csv')[factors]
X = pd.DataFrame(columns=factors+['Time'])
for i in range(X_lhs.shape[0]):
    X_i = pd.DataFrame(columns=factors+['Time'])
    X_i['Time'] = time 
    X_i[factors] = X_lhs.iloc[i] 
    X = pd.concat((X, X_i))

