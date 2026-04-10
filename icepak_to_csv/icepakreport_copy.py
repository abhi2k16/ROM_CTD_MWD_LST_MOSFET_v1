# -*- coding: utf-8 -*-
"""
Created on Thu Sep 14 13:27:05 2023
@author: JChakkungalthodikay
"""
#%% import numpy as np
import pandas as pd
# import itertools
from io import StringIO
from timeit import default_timer as timer
#%%
class IcepakReport(object):
    """This class is designed to parse a text-based report file,extract time and object-related
    data, and convert it into a structured format using pandas DataFrames."""
    def __init__(self, filename):
        """Initialize the IcepakReport object with the filename of the report."""
        self.filename = filename
    
    def read_objects(self):
        """This method processes a text-based report file to extract time and object-related 
        data."""
        self.objects = [] #A list to store information about objects in the report.
        self.times = [] #A list to store time values extracted from the report.
        with open(self.filename, 'r') as fh:
            """Opens the file specified by self.filename in read mode.Iterates through each line
            of the file using enumerate(fh) to keep track of the line index (i)."""
            # lines = fh.readlines()
            # for i, line in enumerate(lines):
            for i, line in enumerate(fh):
                """Identifies lines starting with 'Time ='. Extracts the time value (third word 
                in the line) and appends it to self.times."""
                # time
                if line.startswith('Time ='):
                    time = line.split()[2]
                    #print(time)
                    # if len(self.times) > 0:
                        # self.times[-1]['line_end'] = i
                    # self.times.append({'time': time, 'line_start': i})
                    self.times.append(time)
                # object
                elif line.startswith('Object:'):
                    """Identifies lines starting with 'Object:'.Extracts the object name (text within double quotes).
                    If there are existing objects in self.objects, sets the line_end of the last object to the current 
                    line index minus one (i-1)."""
                    obj_name = line.split('"')[1]
                    if len(self.objects) > 0:
                        self.objects[-1]['line_end'] = i-1
                    # self.objects.append({'object': obj_name, 'line_start': i})
                    if len(self.times) > 0:
                        """If self.times is not empty (len(self.times) > 0), it uses the most recent time value 
                        (self.times[-1]) for the object."""
                        self.objects.append({'object': obj_name, 'time': self.times[-1]})
                    else:
                        """If self.times is empty, it assigns a default time value of 0.0."""
                        self.objects.append({'object': obj_name, 'time': 0.0})
                elif line.startswith('Node'):
                    """If a line starts with 'Node', it marks the beginning of the data section for the most recently 
                    added object in self.objects. Updates the 'line_start' key of the last object in self.objects to 
                    the current line index (i)."""
                    self.objects[-1]['line_start'] = i
                else:
                    pass    
            """After the loop, sets the 'line_end' of the last object in self.objects to the last line index (i)"""
            self.objects[-1]['line_end'] = i
    
    def read(self):
        """This method processes the objects extracted by the read_objects method and reads the corresponding data 
        sections from the file"""
        self.read_objects()
        # for i, obj in enumerate(self.objects):
        #     # print('object:', i)
        #     # with open(filename, 'r') as fh:
        #     #     obj['temp'] = np.loadtxt(itertools.islice(fh, obj['line_start'],
        #     #                                               obj['line_end']))
        #     #                              # usecols=(0,1,2,3,4))
        #     #     self.objects[i] = obj
        #     rows = range(obj['line_start'], obj['line_end'])
        #     obj['temp'] = pd.read_csv(filename, delimiter='\s+', skiprows=lambda x: x not in rows)
        with open(self.filename, 'r') as fh:
            lines = fh.readlines() #read each line in the file
            for i in range(len(self.objects)):
                line_1 = self.objects[i]['line_start']
                line_2 = self.objects[i]['line_end']
                # file from string
                """Joins the lines in the specified range (lines[line_1:line_2]) into a single string using ''.join(...)."""
                table_str = StringIO(''.join(lines[line_1:line_2]))
                self.objects[i]['temp'] = pd.read_table(table_str, sep='\s+')
                # add additional columns for time and object
                """Adds two additional columns to the DataFrame:
                Time: The time value associated with the object, converted to a float.
                Object: The name of the object"""
                self.objects[i]['temp']['Time'] = float(self.objects[i]['time'])
                self.objects[i]['temp']['Object'] = self.objects[i]['object']
                
    def get_temperature_df(self):
        """This method combines the temperature data from all objects into a single pandas DataFrame.
        [x['temp'] for x in self.objects] extracts the temp DataFrame for each object"""
        return pd.concat([x['temp'] for x in self.objects])
        

def icepak_to_pandas(report_dir, i_start, i_end, step=1, pd_dir=None):
    if pd_dir == None:
        pd_dir = report_dir
    n_zfill = len(str(i_end))
    for i in range(i_start, i_end+1, step):
        #report = 'report.{}'.format(str(i).zfill(n_zfill))
        report = f'report.0{str(i)}' if i <10 else f'report.{str(i)}'
        print('Processing ' + report)
        filename = report_dir + '/' + report
        reader = IcepakReport(filename)
        reader.read()
        df = reader.get_temperature_df()
        print("Printing DataFrame row by row:")
        for index, row in df.iterrows():
            if index % 1000 == 0:  # Print every 1000th row
                print(f"{row.to_list()}")
        #df.to_csv(pd_dir+'/'+report+'.csv')
        
        del df
        del reader
    
if __name__ == '__main__':
    # filename = 'D:/Work/2023/Q3/Thermal ROM/icepak_project/results/AlChassisCoverPotting_LHS_transient/report.01'
    # reader = IcepakReport(filename)
    # start = timer()
    # reader.read()
    # end = timer()
    # print('Elapsed time: Reading, t = {} s'.format(end - start))
    # df = reader.get_temperature_df()
    
    # start = timer()
    # df.to_csv(filename+'.csv')
    # end = timer()
    # print('Elapsed time: Saving (csv), t = {} s'.format(end - start))
    
    # start = timer()
    # df.to_csv(filename+'.csv.gz', compression='gzip')
    # end = timer()
    # print('Elapsed time: Saving (csv+gzip), t = {} s'.format(end - start))
    
    # start = timer()
    # df.to_csv(filename+'.csv.bz2', compression='bz2')
    # end = timer()
    # print('Elapsed time: Saving (csv+bz2), t = {} s'.format(end - start))
    
    #report_dir = "D:/2025/ROM/ROM_CTD_MOSFET/Data/AlChassisCoverPotting_LHS_transient/AlChassisCoverPotting_LHS_transient"
    report_dir = "D:/2025/ROM/ROM_CTD_MOSFET/data/AlChassisCoverPotting_LHS_MOD_steady"
    
    icepak_to_pandas(report_dir, 1, 60)
    #"D:\2025\ROM\ROM_CTD_MOSFET\Data\AlChassisCoverPotting_LHS_transient\AlChassisCoverPotting_LHS_transient\report.01"
# %%
