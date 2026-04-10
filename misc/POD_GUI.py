# -*- coding: utf-8 -*-
"""
Created on Thu Aug 10 11:18:38 2023

@author: JChakkungalthodikay
"""
import numpy as np
import joblib
import pyvista as pv
from pyvistaqt import BackgroundPlotter
import tkinter as tk
from tkinter import ttk

def load_model(filename=None):
    if filename==None:
        filename = 'POD_ROM.joblib'
    model_dic = joblib.load(filename)
    return model_dic

def predict(model_dic, P_mosfet, V_annulus, T_ambient):
    U = model_dic['U']
    S = model_dic['S']
    models = model_dic['models']
    X = [[P_mosfet, V_annulus, T_ambient]]
    
    c = []
    for i, model in enumerate(models):
        c_i = model.predict(X)
        c.append(c_i*S[i])
        
    return np.dot(U, c)

def pv_plot(T, coords, title='', cpos=None, filename=None):
    cloud = pv.PolyData(coords)
    cloud['Temperature'] = T
    
    if cpos==None:
        cpos=[(-1.2432248213022519, 0.051782732203998816, 0.046586637072980934),
         (-1.2202243743135366, 0.004832723247722576, 0.001013101471654293),
         (0.7503808263019662, 0.6114221232897016, -0.25118041856460727)]
    
    # surf = cloud.delaunay_3d()
    
    # plotter = pv.Plotter()
    plotter = BackgroundPlotter()
    plotter.add_mesh(cloud, scalars='Temperature',
                     render_points_as_spheres=True,
                     point_size=10.,
                     )
    # plotter.add_mesh(surf)
    plotter.camera_position = cpos
    # plotter.add_title(title)
    # plotter.enable_eye_dome_lighting()
    if filename != None:
        plotter.save_graphic(filename+'.svg')
    plotter.show()

class Window():
    def __init__(self, root):
        self.root = root
        root.title('ROM for CTD MWD-LTS MOSFET heating')
        # root.geometry('400x200')
        
        # set font size
        # default_font = tk.font.nametofont("TkDefaultFont")
        # default_font.configure(size=64)
        # root.option_add("*Font", default_font)
        root.option_add("*Font", 32)
        
        lbl = tk.Label(root, text='MOSFET power dissipation (P_mosfet) [W]:')
        lbl.grid(row=0, column=0, sticky=tk.E)
        
        lbl = tk.Label(root, text='Flow rate (V_annulus) [GPM]:')
        lbl.grid(row=1, column=0, sticky=tk.E)
        
        lbl = tk.Label(root, text='Ambient temperature (T_ambient) [C]:')
        lbl.grid(row=2, column=0, sticky=tk.E)
        
        btn_solve = tk.Button(root, text='Solve', command=self.click_solve)
        btn_solve.grid(row=3, column=1)
        
        lbl = tk.Label(root, text='Recommended parameter limits:\nP_mosfet [1.5, 4.5] W\nV_annulus [48, 144] GPM\nT_ambient [87.5, 262.5] C')
        lbl.grid(row=5, columnspan=4)
        
        self.P_mosfet = tk.Entry(root)
        self.P_mosfet.grid(row=0, column=1)
        self.V_annulus = tk.Entry(root)
        self.V_annulus.grid(row=1, column=1)
        self.T_ambient = tk.Entry(root)
        self.T_ambient.grid(row=2, column=1)
        
        ttk.Separator(root, orient=tk.VERTICAL).grid(column=2, row=0, rowspan=5, sticky='ns', padx=10)
        
        tk.Label(root, text='Solution statistics:').grid(row=0, column=3, columnspan=2)
        tk.Label(root, text='Min:').grid(row=1, column=3, sticky=tk.E)
        tk.Label(root, text='Mean:').grid(row=2, column=3, sticky=tk.E)
        tk.Label(root, text='Std.:').grid(row=3, column=3, sticky=tk.E)
        tk.Label(root, text='Max.:').grid(row=4, column=3, sticky=tk.E)
        
        self.T_min = tk.Label(root, text='')
        self.T_min.grid(row=1, column=4)
        self.T_mean = tk.Label(root, text='')
        self.T_mean.grid(row=2, column=4)
        self.T_std = tk.Label(root, text='')
        self.T_std.grid(row=3, column=4)
        self.T_max = tk.Label(root, text='')
        self.T_max.grid(row=4, column=4)
        
        self.btn_plot = tk.Button(root, text='Plot', command=self.click_plot, state=tk.DISABLED)
        self.btn_plot.grid(row=5, column=4)
        
        root.resizable(width=0,height=0) # disable window resizing
        root.protocol("WM_DELETE_WINDOW", self.quit) # exit mainloop when closing window
        
        # Load regression model
        self.model_dic = load_model()
        self.T_mosfet = None # initialize temperature data
    
    def click_solve(self):
        try:
            P = float(self.P_mosfet.get())
            V = float(self.V_annulus.get())
            T = float(self.T_ambient.get())
        except:
            tk.messagebox.showerror('Error', 'Please enter valid numbers as input!', parent=self.root)
            # dialog(self.root, 'Error', 'Please enter valid numbers as input!')
        else:
            self.delta_T_mosfet = predict(self.model_dic, P, V, T)
            self.T_mosfet = self.delta_T_mosfet + T
            
            self.T_min.config(text = str(round(self.T_mosfet.min(), 2)) + ' [C]')
            self.T_mean.config(text = str(round(self.T_mosfet.mean(), 2)) + ' [C]')
            self.T_std.config(text = str(round(self.T_mosfet.std(), 2)) + ' [C]')
            self.T_max.config(text = str(round(self.T_mosfet.max(), 2)) + ' [C]')
            
            self.btn_plot['state'] = tk.NORMAL
    
    def click_plot(self):
        pv_plot(self.T_mosfet, self.model_dic['coords'])
        
    def quit(self):
        self.root.quit()
        self.root.destroy()

def dialog(root, title, text, makemodal=True):
    win = tk.Toplevel(root) # make a new window
    win.title(title)
    tk.Label(win, text=text).pack() # add a few widgets
    tk.Button(win, text='OK', command=win.destroy).pack() # set destroy callback
    if makemodal:
        win.focus_set() # take over input focus,
        win.grab_set() # disable other windows while I'm open,
        win.wait_window() # and wait here until win destroyed

if __name__ == '__main__':
    # P = 2.4
    # V = 86.45
    # T = 102.82
    
    model_dic = load_model()
    # delta_T_mosfet = predict(model_dic, P, V, T)
    
    # T_mosfet = delta_T_mosfet + T
    
    # stats = {'Min.': round(T_mosfet.min(), 2),
    #          'Mean': round(T_mosfet.mean(), 2),
    #          'Std.': round(T_mosfet.std(), 2),
    #          'Max.': round(T_mosfet.max(), 2),
    #          }
    
    root = tk.Tk()
    window = Window(root)
    root.mainloop()
    