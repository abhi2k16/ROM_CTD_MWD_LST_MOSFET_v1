# -*- coding: utf-8 -*-
from math import pi
import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
import matplotlib.animation as animation

def get_heat_transfer_coeff(T_C, P_psi, Q_GPM):
    fluid = 'Nitrogen'
    # T_C = 175 # C (temperature)
    # P_psi = 4000 # psi (pressure)
    # Q_GPM = 96 # gallons/min. (flow rate)
    
    # mu = 2.82e-5 # Pa-s (viscosity)
    # rho = 181 # kg/m^3 (density)
    # Cp = 1174 # J/(kg-K) (specific heat coeff.)
    # k = 0.0454 # W/(m-K)
    
    Do = 0.065786 # m (OD)
    Di = 0.0508 # m (ID)
    
    T = T_C + 273.15 # K (temperature)
    P = P_psi * 6894.757 # Pa (pressure)
    
    rho = CP.PropsSI('DMASS', 'T', T, 'P', P, fluid) # kg/m^3 (density)
    mu = CP.PropsSI('VISCOSITY', 'T', T, 'P', P, fluid) # Pa-s (viscosity)
    Cp = CP.PropsSI('CPMASS', 'T', T, 'P', P, fluid) # J/(kg-K) (specific heat coeff.)
    k = CP.PropsSI('CONDUCTIVITY', 'T', T, 'P', P, fluid) # W/(m-K) (thermal conductivity)
    
    Dh = Do-Di
    A = 0.25*pi*Do**2 - 0.25*pi*Di**2 # m2 (area)
    
    Q = Q_GPM*6.309E-5 # m3/s (flow rate in m3/s)
    V = Q/A # (velocity)
    
    Re = (rho/mu) * Dh * V # Reynolds number
    Pr = mu*Cp/k # Prandtl number
    
    Nu = 0.023 * Re**0.8 * Pr**(1/3)
    h = Nu*k/Dh # W/(m^2-K) (heat transfer coeff.)
    
    return h

if __name__ == '__main__':
    
    # T_C = 175 # C (temperature)
    # P_psi = 4000 # psi (pressure)
    # Q_GPM = 96 # gallons/min. (flow rate)
    # h = get_heat_transfer_coeff(T_C, P_psi, Q_GPM)
    
    T_0 = 175 # C (temperature)
    P_0 = 4000 # psi (pressure)
    Q_0 = 96 # GPM (flow rate)
    
    T = np.linspace(0.5*T_0, 1.5*T_0, 20)
    P = np.linspace(0.5*P_0, 1.5*P_0, 20)
    Q = np.linspace(0.5*Q_0, 1.5*Q_0, 20)
    # Q = [Q_0]
    
    aspect = np.max(P)/np.max(T)
    extent = (np.min(P), np.max(P), np.min(T), np.max(T))
    vmin = 500
    vmax = 4500
    
    
    # for k, Q_k in enumerate(Q):
    #     h = np.zeros((T.shape[0], P.shape[0]))
    #     for i in range(T.shape[0]):
    #         for j in range(P.shape[0]):
    #             h[i, j] = get_heat_transfer_coeff(T[i], P[j], Q_k)
        
    #     fig, ax = plt.subplots()
    #     im = ax.imshow(h, origin='lower', aspect=aspect, extent=extent, vmin=vmin, vmax=vmax)
    #     ax.set_xlabel('Pressure (psi)')
    #     ax.set_ylabel('Temperature (C)')
    #     # im = ax.pcolor(P, T, h, vmin=vmin, vmax=vmax)
    #     # ax.set_xlabel('Temperature (C)')
    #     # ax.set_ylabel('Pressure (psi)')
    #     fig.colorbar(im)
        
    #     ax.set_title('Heat transfer coeff. (W/m$^2$/K) (Nitrogen, Q={:.2f} GPM)'.format(Q_k))
    #     fig.savefig('h_{}.png'.format(k), dpi=300, bbox_inches='tight')
    #     plt.close(fig)
    
    h = np.zeros((T.shape[0], P.shape[0]))
    for i in range(T.shape[0]):
        for j in range(P.shape[0]):
            h[i, j] = get_heat_transfer_coeff(T[i], P[j], Q[0])
    fig, ax = plt.subplots()
    im = ax.imshow(h, origin='lower', aspect=aspect, extent=extent, vmin=vmin, vmax=vmax)
    ax.set_xlabel('Pressure (psi)')
    ax.set_ylabel('Temperature (C)')
    ax.set_title('Heat transfer coeff. (W/m$^2$/K) (Nitrogen, Q={:.2f} GPM)'.format(Q[0]))
    fig.colorbar(im)

    def update(k):
        Q_k = Q[k]
        h = np.zeros((T.shape[0], P.shape[0]))
        for i in range(T.shape[0]):
            for j in range(P.shape[0]):
                h[i, j] = get_heat_transfer_coeff(T[i], P[j], Q_k)
        im.set_data(h)
        ax.set_title('Heat transfer coeff. (W/m$^2$/K) (Nitrogen, Q={:.2f} GPM)'.format(Q_k))
    
    interval = 500
    anim = animation.FuncAnimation(fig=fig, func=update, frames=Q.shape[0], interval=interval)
    
    # writer = animation.PillowWriter(fps=1000/interval)
    # writer.setup(fig, 'h_anim.gif', dpi=300)
    # anim.save(filename='h_anim.gif', writer=writer)
    
    anim.save(filename='h_anim.mp4', writer='ffmpeg')
        
        