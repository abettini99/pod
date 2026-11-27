#!/usr/bin/env python

## -PROCESS RECONSTRUCTED PROFILE FILE-
## 2024-02-12
## Andrea Bettini
## ================================================================ 
## Process nekRS reconstructed profiles as a function of time.
## Compares profiles to cha and modal decomposition.
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
import pandas as pd
from enum import IntEnum
import matplotlib.pyplot as plt
plt.style.use('/home/andreabettini/llibs/mpl_utils/andrea.style')
import mplutils.standardplot
import mplutils.standardcontour
from time import time

## Set up dictionary-styled indices for arrays:
class _idx(IntEnum):
    y  = 0
    u  = 1
    v  = 2
    w  = 3
    up = 4
    vp = 5
    wp = 6

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "compare POD amplitudes for Nek", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
#parser.add_argument("n",    help = "POD Variable", type = int  , default = None)

# Parse arguments
args = parser.parse_args()

#### ========== ####
#### parameters ####
#### ========== ####
eps = 1e-10
kmax = 128
jmax = 128
## Check how many modes are used
with open(f"./nekdata/reconstructed_profile.dat") as file:
    m = file.readline().strip('\n')
    m = m.strip('nModeMax = ')
    m = int(m)

## Read time array
with np.load(f'./exports/arrays/uarr.npz') as data:
    u_cha  = (data['Y'].T)
    t_cha  = data['t'] - data['t'][0]
    y_cha  = data['y'][0,:]
    z_cha  = data['z'][:,0]

    psi    = data['psi']
    coeffs = data['coeffs']
    Y_avg  = data['Y_avg']

    # Reshape
    ones   = np.ones(coeffs.shape[0]) ## Append amplitudes of mean mode to start of coeffs
    coeffs = np.insert(coeffs, 0, ones, axis=1)
    coeffs = coeffs[:,:m]

    psi    = np.insert(psi, 0, Y_avg.flatten(), axis=1) ## Append mean mode to start of psi
    psi    = psi[:,:m]

    u_pod  = (psi @ coeffs.T).T
with np.load(f'./exports/arrays/varr.npz') as data:
    v_cha  = (data['Y']).T

    psi    = data['psi']
    coeffs = data['coeffs']
    Y_avg  = data['Y_avg']
    
    # Reshape
    ones   = np.ones(coeffs.shape[0]) ## Append amplitudes of mean mode to start of coeffs
    coeffs = np.insert(coeffs, 0, ones, axis=1)
    coeffs = coeffs[:,:m]

    psi    = np.insert(psi, 0, Y_avg.flatten(), axis=1) ## Append mean mode to start of psi
    psi    = psi[:,:m]

    v_pod  = (psi @ coeffs.T).T
with np.load(f'./exports/arrays/warr.npz') as data:
    w_cha  = (data['Y']).T

    psi    = data['psi']
    coeffs = data['coeffs']
    Y_avg  = data['Y_avg']
    
    # Reshape
    ones   = np.ones(coeffs.shape[0]) ## Append amplitudes of mean mode to start of coeffs
    coeffs = np.insert(coeffs, 0, ones, axis=1)
    coeffs = coeffs[:,:m]

    psi    = np.insert(psi, 0, Y_avg.flatten(), axis=1) ## Append mean mode to start of psi
    psi    = psi[:,:m]

    w_pod  = (psi @ coeffs.T).T

## read amplitude file into pandas dataframe
df = pd.read_csv(f"./nekdata/reconstructed_profile.dat",
                 skiprows=1,
                 header=0, #0-th row is header row
                 sep="\s+")

#### === ####
#### nek ####
#### === ####

## Get arrays
z_nek     = df["z"].to_numpy()
#_u_nek    = df["<u>"].to_numpy()
#_v_nek    = df["<v>"].to_numpy()
#_w_nek    = df["<w>"].to_numpy()
_upup_nek = df["<u'u'>"].to_numpy()
_vpvp_nek = df["<v'v'>"].to_numpy()
_wpwp_nek = df["<w'w'>"].to_numpy()
_upwp_nek = df["<u'w'>"].to_numpy()
t_nek     = df["time"].to_numpy()

## Get unique values, reconstructed profile does not have duplicate entries
## unlike interpolated
t_nek     = np.unique(t_nek)
t_shape   = t_nek.shape[0]

## Reshape values by time slice
z_nek     = z_nek.reshape(t_shape,-1)[0] # dont need so many z_nek now
_upup_nek = _upup_nek.reshape(t_shape,-1)
_vpvp_nek = _vpvp_nek.reshape(t_shape,-1)
_wpwp_nek = _wpwp_nek.reshape(t_shape,-1)
_upwp_nek = _upwp_nek.reshape(t_shape,-1)

## Read in interpolation times
df = pd.read_csv(f"./nekdata/reconstructed_profile.his",
                 header=0, #0-th row is header row
                 sep="\s+")
t_interp = df['t'].to_numpy()[1:]#[:-1] # it is observed that nekRS does not compute statistics on the very last timestep, nor first.
nek_idx     = np.digitize(t_nek, t_interp); nek_idx = np.clip(nek_idx, 0, t_interp.shape[0]-1)

## Get y_interpolation
## TODO make sure y_nek is an array that is read in instead of hardcoded. Currently used y array for nek for 7-th order polynomial, 18 elements in y.
y_nek    = np.asarray([0., 0.0142511, 0.0453666, 0.0878556, 0.134367, 0.176856, 0.207971, 0.222222, 0.236473, 0.267589, 0.310078, 0.356589, 0.399078, 0.430193, 0.444444, 0.458696, 0.489811, 0.5323, 0.578811, 0.6213, 0.652416, 0.666667, 0.680918, 0.712033, 0.754522, 0.80103, 0.843522, 0.874638, 0.888889, 0.90314, 0.934256, 0.976745, 1.02326, 1.06574, 1.09686, 1.11111, 1.12536, 1.15648, 1.19897, 1.24548, 1.28797, 1.31908, 1.33333, 1.34758, 1.3787, 1.42119, 1.4677, 1.51019, 1.5413, 1.55556, 1.56981, 1.60092, 1.64341, 1.68992, 1.73241, 1.76353, 1.77778, 1.79203, 1.82314, 1.86563, 1.91214, 1.95463, 1.98575, 2., 2.01425, 2.04537, 2.08786, 2.13437, 2.17686, 2.20797, 2.22222, 2.23647, 2.26759, 2.31008, 2.35659, 2.39908, 2.43019, 2.44444, 2.4587, 2.48981, 2.5323 , 2.57881, 2.6213, 2.65242, 2.66667, 2.68092, 2.71203, 2.75452, 2.80103, 2.84352, 2.87464, 2.88889, 2.90314, 2.93426, 2.97674, 3.02326, 3.06574, 3.09686, 3.11111, 3.12536, 3.15648, 3.19897, 3.24548, 3.28797, 3.31908, 3.33333, 3.34758, 3.3787, 3.42119, 3.4677, 3.51019, 3.5413, 3.55556, 3.56981, 3.60092, 3.64341, 3.68992, 3.73241, 3.76353, 3.77778, 3.79203, 3.82314, 3.86563, 3.91214, 3.95463, 3.98575, 4.])

# https://numpy.org/doc/stable/reference/generated/numpy.digitize.html
#### ============================================= ####
#### cha averages based on nekRS statistic routine ####
#### ============================================= ####
## 'declare' mean values
_u_interp2d  = 0 
_v_interp2d  = 0
_w_interp2d  = 0
_uu_interp2d = 0
_vv_interp2d = 0
_ww_interp2d = 0
_uw_interp2d = 0
_upup_interp2d, _upup_interp = 0, [None]*len(t_interp)
_vpvp_interp2d, _vpvp_interp = 0, [None]*len(t_interp)
_wpwp_interp2d, _wpwp_interp = 0, [None]*len(t_interp)
_upwp_interp2d, _upwp_interp = 0, [None]*len(t_interp)
## declare other variables
t1                  = t_interp[0] 
t0                  = t_interp[0]

## Find which values to interpolate from
tinterp_idx = np.digitize(t_interp, t_cha)
yinterp_idx = np.digitize(y_nek, y_cha)

tl_idx_arr  = tinterp_idx - 1;   tl_idx_arr = np.clip(tl_idx_arr, 0, t_cha.shape[0]-1)
th_idx_arr  = tinterp_idx * 1;   th_idx_arr = np.clip(th_idx_arr, 0, t_cha.shape[0]-1)
yl_idx_arr  = yinterp_idx - 1;   yl_idx_arr = np.clip(yl_idx_arr, 0, y_cha.shape[0]-1)
yh_idx_arr  = yinterp_idx * 1;   yh_idx_arr = np.clip(yh_idx_arr, 0, y_cha.shape[0]-1)
eps         = 1e-10
td_arr      = (t_interp - t_cha[tl_idx_arr]) / (t_cha[th_idx_arr] - t_cha[tl_idx_arr] + eps)
yd_arr      = (y_nek    - y_cha[yl_idx_arr]) / (y_cha[yh_idx_arr] - y_cha[yl_idx_arr] + eps)

## Calculate statistics. Note that the current u_pod, v_pod, w_pod contain the mean mode so these
## represent instantaneous values.
for i in range(td_arr.shape[0]):
    
    ## Calculate coefficients for temporal update
    dt           = t_interp[i] - t1

    ## Calculate *running* average 
    ## http://notmatthancock.github.io/2017/03/23/simple-batch-stat-updates.html
    ## First time step is skipped (counter = 0 in tavg function)
    if i > 0:
        ## Simplify some variables
        tl_idx = tl_idx_arr[i]
        th_idx = th_idx_arr[i]
        td     = td_arr[i]
        
        u_tl = u_pod[tl_idx].reshape((kmax,jmax))
        u_th = u_pod[th_idx].reshape((kmax,jmax))
        v_tl = v_pod[tl_idx].reshape((kmax,jmax))
        v_th = v_pod[th_idx].reshape((kmax,jmax))
        w_tl = w_pod[tl_idx].reshape((kmax,jmax))
        w_th = w_pod[th_idx].reshape((kmax,jmax))

        ## Calculate spatial interpolations
        u_tl = u_tl[:, yl_idx_arr] * (1-yd_arr) + u_tl[:, yh_idx_arr] * yd_arr
        u_th = u_th[:, yl_idx_arr] * (1-yd_arr) + u_th[:, yh_idx_arr] * yd_arr
        v_tl = v_tl[:, yl_idx_arr] * (1-yd_arr) + v_tl[:, yh_idx_arr] * yd_arr
        v_th = v_th[:, yl_idx_arr] * (1-yd_arr) + v_th[:, yh_idx_arr] * yd_arr
        w_tl = w_tl[:, yl_idx_arr] * (1-yd_arr) + w_tl[:, yh_idx_arr] * yd_arr
        w_th = w_th[:, yl_idx_arr] * (1-yd_arr) + w_th[:, yh_idx_arr] * yd_arr

        ## Calculate temporal interpolations
        u_interp2d  = u_tl * (1-td) + u_th * td
        v_interp2d  = v_tl * (1-td) + v_th * td
        w_interp2d  = w_tl * (1-td) + w_th * td
        #uu_interp2d = u_tl*u_tl * (1-td) + u_th*u_th * td  
        #vv_interp2d = v_tl*v_tl * (1-td) + v_th*v_th * td  
        #ww_interp2d = w_tl*w_tl * (1-td) + w_th*w_th * td  
        #uw_interp2d = u_tl*w_tl * (1-td) + u_th*w_th * td  
        
        # Calculate fraction
        #a  = (t1 - dt - t0)/(t1 - t0) # t1 = t1 + dt    at this point 
        #b  = dt/(t1-t0)
        a  = (t1 - t0)/(t1 + dt - t0)
        b  = dt/(t1 + dt - t0)

        if i<30:
            if i==1: print(f'i, a, b, dt, tacc, t')
            print(f'{i}, {a:.6f}, {b:.6f}, {dt:.8f}. {t1+dt-t0:.6f}, {(t_interp[i]):.6f}')
        
        # Get updated temporal expectation (uses backward euler approximation) 
        _u_interp2d  = a * _u_interp2d  + b * u_interp2d
        _v_interp2d  = a * _v_interp2d  + b * v_interp2d
        _w_interp2d  = a * _w_interp2d  + b * w_interp2d
        _uu_interp2d = a * _uu_interp2d + b * u_interp2d*u_interp2d
        _vv_interp2d = a * _vv_interp2d + b * v_interp2d*v_interp2d
        _ww_interp2d = a * _ww_interp2d + b * w_interp2d*w_interp2d
        _uw_interp2d = a * _uw_interp2d + b * u_interp2d*w_interp2d

        #plt.plot(z_cha,np.mean(u_pod[tl_idx].reshape((kmax,jmax)), axis=1))
        #plt.plot(z_cha,np.mean(u_pod[th_idx].reshape((kmax,jmax)), axis=1))
        #plt.plot(z_cha,np.mean(_u_interp2d.reshape((kmax,jmax)), axis=1))
        #plt.show()

        # integrate to get planar values
        _u_interp1d  = sp.integrate.simpson(_u_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])
        _v_interp1d  = sp.integrate.simpson(_v_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])
        _w_interp1d  = sp.integrate.simpson(_w_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])
        _uu_interp1d = sp.integrate.simpson(_uu_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])
        _vv_interp1d = sp.integrate.simpson(_vv_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])
        _ww_interp1d = sp.integrate.simpson(_ww_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])
        _uw_interp1d = sp.integrate.simpson(_uw_interp2d, x=y_nek, axis=1) / (y_nek[-1] - y_nek[0])

        
        ## Make use of following property:
        ## <X'Y'> = <XY> - <X><Y>
        _upup_interp[i] = (_uu_interp1d - _u_interp1d*_u_interp1d)#.reshape((kmax,jmax))
        _vpvp_interp[i] = (_vv_interp1d - _v_interp1d*_v_interp1d)#.reshape((kmax,jmax))
        _wpwp_interp[i] = (_ww_interp1d - _w_interp1d*_w_interp1d)#.reshape((kmax,jmax))
        _upwp_interp[i] = (_uw_interp1d - _u_interp1d*_w_interp1d)#.reshape((kmax,jmax))

    # Update timer
    t1 += dt

    # Update counter
    if (i%2000==0): print(f'i = {i} done')

#### ================ ####
#### POD modes my way ####
#### ================ ####
## truncate POD modes between t_interp
bool_interval = (t_cha>=t_cha[tl_idx_arr[0]]) & (t_cha<=t_cha[th_idx_arr[-1]])
t_pod   = t_cha[bool_interval]

## =========================================== ##
## Expectations given full time signal already ## 
## =========================================== ##
_u_pod  = u_pod[bool_interval, :];         _u_pod  = np.trapz(_u_pod, x=t_pod, axis=0)  / (t_pod[-1] - t_pod[0])
_v_pod  = v_pod[bool_interval, :];         _v_pod  = np.trapz(_v_pod, x=t_pod, axis=0)  / (t_pod[-1] - t_pod[0])
_w_pod  = w_pod[bool_interval, :];         _w_pod  = np.trapz(_w_pod, x=t_pod, axis=0)  / (t_pod[-1] - t_pod[0])
_uu_pod = (u_pod*u_pod)[bool_interval, :]; _uu_pod = np.trapz(_uu_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
_vv_pod = (v_pod*v_pod)[bool_interval, :]; _vv_pod = np.trapz(_vv_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
_ww_pod = (w_pod*w_pod)[bool_interval, :]; _ww_pod = np.trapz(_ww_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
_uw_pod = (u_pod*w_pod)[bool_interval, :]; _uw_pod = np.trapz(_uw_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])

## ============================================================ ##
## Calculate expectation of instantaneous -> E( (u-bu) (v-bv) ) ##
## ============================================================ ##
# Calculate instantaneous
up_pod = u_pod[bool_interval, :] - _u_pod
vp_pod = v_pod[bool_interval, :] - _v_pod
wp_pod = w_pod[bool_interval, :] - _w_pod

# Time
upup_pod = up_pod*up_pod; _upup_pod1 = np.trapz(upup_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
vpvp_pod = vp_pod*vp_pod; _vpvp_pod1 = np.trapz(vpvp_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
wpwp_pod = wp_pod*wp_pod; _wpwp_pod1 = np.trapz(wpwp_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
upwp_pod = up_pod*wp_pod; _upwp_pod1 = np.trapz(upwp_pod, x=t_pod, axis=0) / (t_pod[-1] - t_pod[0])
# Space
_upup_pod1 = _upup_pod1.reshape((kmax,jmax)); _upup_pod1 = sp.integrate.simpson(_upup_pod1, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
_vpvp_pod1 = _vpvp_pod1.reshape((kmax,jmax)); _vpvp_pod1 = sp.integrate.simpson(_vpvp_pod1, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
_wpwp_pod1 = _wpwp_pod1.reshape((kmax,jmax)); _wpwp_pod1 = sp.integrate.simpson(_wpwp_pod1, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
_upwp_pod1 = _upwp_pod1.reshape((kmax,jmax)); _upwp_pod1 = sp.integrate.simpson(_upwp_pod1, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])

## ========================================================== ##
## Calculate expectation of instantaneous -> E(uv) - E(u)E(v) ##
## ========================================================== ##
# Time
_upup_pod2 = _uu_pod - _u_pod*_u_pod; _upup_pod2 = _upup_pod2.reshape((kmax,jmax))
_vpvp_pod2 = _vv_pod - _v_pod*_v_pod; _vpvp_pod2 = _vpvp_pod2.reshape((kmax,jmax))
_wpwp_pod2 = _ww_pod - _w_pod*_w_pod; _wpwp_pod2 = _wpwp_pod2.reshape((kmax,jmax))
_upwp_pod2 = _uw_pod - _u_pod*_w_pod; _upwp_pod2 = _upwp_pod2.reshape((kmax,jmax))

# Space
_upup_pod2 = sp.integrate.simpson(_upup_pod2, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
_vpvp_pod2 = sp.integrate.simpson(_vpvp_pod2, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
_wpwp_pod2 = sp.integrate.simpson(_wpwp_pod2, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
_upwp_pod2 = sp.integrate.simpson(_upwp_pod2, x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])

## ======================================== ##
## Running average POD                      ##
## i.e. expectations not determined already ##
## ======================================== ##
t0 = t_pod[0]
t1 = t_pod[0]
dt = 0
_u_pod2d = _v_pod2d = _w_pod2d = _uu_pod2d = _vv_pod2d = _ww_pod2d = _uw_pod2d = 0
for i, t in enumerate(t_pod):
    dt = t - t1
    
    if i > 0:
        
        a  = (t1 - t0)/(t1 + dt - t0)
        b  = dt/(t1 + dt - t0)
        
        # Get updated temporal expectation (uses backward euler approximation) 
        _u_pod2d  = a * _u_pod2d + b * u_pod[i]
        _v_pod2d  = a * _v_pod2d + b * v_pod[i]
        _w_pod2d  = a * _w_pod2d  + b * w_pod[i]
        _uu_pod2d = a * _uu_pod2d + b * u_pod[i]*u_pod[i]
        _vv_pod2d = a * _vv_pod2d + b * v_pod[i]*v_pod[i]
        _ww_pod2d = a * _ww_pod2d + b * w_pod[i]*w_pod[i]
        _uw_pod2d = a * _uw_pod2d + b * u_pod[i]*w_pod[i]

        #plt.plot(z_cha,np.mean(u_pod[tl_idx].reshape((kmax,jmax)), axis=1))
        #plt.plot(z_cha,np.mean(u_pod[th_idx].reshape((kmax,jmax)), axis=1))
        #plt.plot(z_cha,np.mean(_u_interp2d.reshape((kmax,jmax)), axis=1))
        #plt.show()

        # integrate to get planar values
        _u_pod1d  = sp.integrate.simpson(_u_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
        _v_pod1d  = sp.integrate.simpson(_v_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
        _w_pod1d  = sp.integrate.simpson(_w_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
        _uu_pod1d = sp.integrate.simpson(_uu_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
        _vv_pod1d = sp.integrate.simpson(_vv_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
        _ww_pod1d = sp.integrate.simpson(_ww_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])
        _uw_pod1d = sp.integrate.simpson(_uw_pod2d.reshape((kmax,jmax)), x=y_cha, axis=1) / (y_cha[-1] - y_cha[0])

        ## Make use of following property:
        ## <X'Y'> = <XY> - <X><Y>
        _upup_pod3 = (_uu_interp1d - _u_interp1d*_u_interp1d)#.reshape((kmax,jmax))
        _vpvp_pod3 = (_vv_interp1d - _v_interp1d*_v_interp1d)#.reshape((kmax,jmax))
        _wpwp_pod3 = (_ww_interp1d - _w_interp1d*_w_interp1d)#.reshape((kmax,jmax))
        _upwp_pod3 = (_uw_interp1d - _u_interp1d*_w_interp1d)#.reshape((kmax,jmax))

    t1 = t


#### ================ ####
#### Plotting Routine ####
#### ================ ####
fig, ax = plt.subplots(3,3, squeeze=False, figsize=(19.2,14.4), sharex=True)

ax[0,0].set_title(r'$\langle u^{\prime}u^{\prime} \rangle$')#; ax[0,0].set_xlim(z_nek[0], z_nek[-1])

fig.delaxes(ax[0,1])

fig.delaxes(ax[0,2])

ax[1,0].set_title(r'$\langle u^{\prime}v^{\prime} \rangle$')#; ax[1,0].set_xlim(z_nek[0], z_nek[-1])

ax[1,1].set_title(r'$\langle v^{\prime}v^{\prime} \rangle$')#; ax[1,1].set_xlim(z_nek[0], z_nek[-1])

fig.delaxes(ax[1,2])

ax[2,0].set_title(r'$\langle u^{\prime}w^{\prime} \rangle$')#; ax[2,0].set_xlim(z_nek[0], z_nek[-1])

ax[2,1].set_title(r'$\langle v^{\prime}w^{\prime} \rangle$')#; ax[2,1].set_xlim(z_nek[0], z_nek[-1])

ax[2,2].set_title(r'$\langle w^{\prime}w^{\prime} \rangle$')#; ax[2,2].set_xlim(z_nek[0], z_nek[-1])

# nek output
l1, = ax[0,0].plot(z_nek, _upup_nek[-1], label='nek_output')
ax[1,1].plot(z_nek, _vpvp_nek[-1])
ax[2,0].plot(z_nek, _upwp_nek[-1])
ax[2,2].plot(z_nek, _wpwp_nek[-1])

# pod interpolated
l2, = ax[0,0].plot(z_cha, _upup_interp[nek_idx[-1]], label='pod_interpolated')
ax[1,1].plot(z_cha, _vpvp_interp[nek_idx[-1]])
ax[2,0].plot(z_cha, _upwp_interp[nek_idx[-1]])
ax[2,2].plot(z_cha, _wpwp_interp[nek_idx[-1]])

#ax[0,0].plot(z_cha, _upup_pod1)
#ax[1,1].plot(z_cha, _vpvp_pod1)
#ax[2,0].plot(z_cha, _upwp_pod1)
#ax[2,2].plot(z_cha, _wpwp_pod1)

#ax[0,0].plot(z_cha, _upup_pod2)
#ax[1,1].plot(z_cha, _vpvp_pod2)
#ax[2,0].plot(z_cha, _upwp_pod2)
#ax[2,2].plot(z_cha, _wpwp_pod2)

# pod reconstruction
l3, = ax[0,0].plot(z_cha, _upup_pod3, label='pod_reconstruction')
ax[1,1].plot(z_cha, _vpvp_pod3)
ax[2,0].plot(z_cha, _upwp_pod3)
ax[2,2].plot(z_cha, _wpwp_pod3)

ax_c = fig.add_subplot(111, frameon=False)
ax_c.clear()
ax_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
ax_c.set_xlabel(r'$z$ [$L$]', labelpad=5)

ax_c.legend(handles=[l1,l2,l3], loc='upper right')


mplutils.standardplot.layout(ax)

fig.tight_layout()
plt.show()
