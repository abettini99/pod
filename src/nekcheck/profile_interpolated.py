#!/usr/bin/env python

## -PROCESS INTERPOLATED PROFILE FILE-
## 2024-02-09
## Andrea Bettini
## ================================================================ 
## Process nekRS interpolated profiles as a function of time.
## Compares profiles to cha and modal decomposition.
## TODO: Make it a function of time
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
from utils.xyzMesh import xyzMesh
from utils.psiFile import psiFile
from utils.coefFile import coefFile

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "compare POD amplitudes for Nek", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("exportpath", help = "POD Variable", type = str,   default = None)

# Parse arguments
args = parser.parse_args()

## Set up dictionary-styled indices for arrays:
class _idx(IntEnum):
    y  = 0
    u  = 1
    v  = 2
    w  = 3
    up = 4
    vp = 5
    wp = 6

#### ========= ####
#### Read Data ####
#### ========= ####
exportpath = args.exportpath
eps        = 1e-10
## Check how many modes are used
with open(f"./nekdata/interpolated_profile.dat") as file:
    m = file.readline().strip('\n')
    m = m.strip('nModeMax = ')
    m = int(m)

# Get Mesh
Mesh     = xyzMesh(f'{exportpath}/modes/mesh.xyz')
y_ref    = Mesh.get_y()
z_ref    = Mesh.get_z()
YY       = Mesh.get_y(oneD=False) [:,:,0]
ZZ       = Mesh.get_y(oneD=False) [:,:,0]
kmax     = Mesh.kmax
jmax     = Mesh.jmax

# Get mode
uPsi     = psiFile(f'{exportpath}/modes/umodes.q')
vPsi     = psiFile(f'{exportpath}/modes/vmodes.q')
wPsi     = psiFile(f'{exportpath}/modes/wmodes.q')

# Get coefficients
uCoefs   = coefFile(f'{exportpath}/modes/ucoefs.dat')
vCoefs   = coefFile(f'{exportpath}/modes/vcoefs.dat')
wCoefs   = coefFile(f'{exportpath}/modes/wcoefs.dat')

# Read amplitude file into pandas dataframe
df = pd.read_csv(f"./nekdata/interpolated_profile.dat",
                 skiprows=1,
                 header=0, #0-th row is header row
                 sep=" ")

#### === ####
#### nek ####
#### === ####

## Get arrays
y = df['y'].to_numpy()
z = df['z'].to_numpy()
u = df['u'].to_numpy()
v = df['v'].to_numpy()
w = df['w'].to_numpy()
T = df['t'].to_numpy()

## Sort arrays
idx_sort = np.argsort(z)
y = y[idx_sort]
z = z[idx_sort]
u = u[idx_sort]
v = v[idx_sort]
w = w[idx_sort]

## Get unique values/indices
T                 = np.unique(T)
z_nek, idx_unique = np.unique(z, return_index=True)

## Seperate data by z
data = [None]*idx_unique.shape[0]
for i in range(idx_unique.shape[0]):
    
    # Establish how many elements need to be sorted
    if i < idx_unique.shape[0]-1:
        length = idx_unique[i+1]-idx_unique[i]
    else:
        length = z.shape[0]-idx_unique[i]

    # Create temporary array
    tmp = np.zeros((7,length)) # [y,u,v,w,u',v',w']

    # Take data
    if i < idx_unique.shape[0]-1:
        idx0 = idx_unique[i]
        idx1 = idx_unique[i+1]

        tmp[_idx.y] = y[idx0:idx1]
        tmp[_idx.u] = u[idx0:idx1]
        tmp[_idx.v] = v[idx0:idx1]
        tmp[_idx.w] = w[idx0:idx1]
        
        # Sort by y
        idx_sort = np.argsort(tmp[0])
        tmp = tmp[:,idx_sort]

        # Take only unique entries
        _, idx_unique_tmp = np.unique(tmp[0], return_index=True)
        tmp = tmp[:,idx_unique_tmp]        
    else:
        idx0 = idx_unique[i]

        tmp[_idx.y] = y[idx0:]
        tmp[_idx.u] = u[idx0:]
        tmp[_idx.v] = v[idx0:]
        tmp[_idx.w] = w[idx0:]

        # Sort by y
        idx_sort = np.argsort(tmp[0])
        tmp = tmp[:,idx_sort]

        # Take only unique entries
        # Seems to be duplicate entries in every array
        _, idx_unique_tmp = np.unique(tmp[0], return_index=True)
        tmp = tmp[:,idx_unique_tmp]        

    data[i] = 1.*tmp

## Take statistics
u_avg_nek = np.zeros(len(data))
v_avg_nek = np.zeros(len(data))
w_avg_nek = np.zeros(len(data))
_uu_nek   = np.zeros(len(data))
_vv_nek   = np.zeros(len(data))
_ww_nek   = np.zeros(len(data))
_uw_nek   = np.zeros(len(data))

for i, arr in enumerate(data):
    
    # Calculate average at each height level z
    y_interval = arr[_idx.y][-1] - arr[_idx.y][0]
    u_avg_nek[i] = np.trapz(arr[_idx.u], x=arr[_idx.y]) / y_interval
    v_avg_nek[i] = np.trapz(arr[_idx.v], x=arr[_idx.y]) / y_interval
    w_avg_nek[i] = np.trapz(arr[_idx.w], x=arr[_idx.y]) / y_interval
    
    # Calculate fluctuations
    arr[_idx.up] = arr[_idx.u] - u_avg_nek[i]
    arr[_idx.vp] = arr[_idx.v] - v_avg_nek[i]
    arr[_idx.wp] = arr[_idx.w] - w_avg_nek[i]

    # Get average fluctuations, use simpsons as linear*linear = quadratic
    _uu_nek[i]  = sp.integrate.simpson(arr[_idx.up]*arr[_idx.up], x=arr[_idx.y]) / y_interval
    _vv_nek[i]  = sp.integrate.simpson(arr[_idx.vp]*arr[_idx.vp], x=arr[_idx.y]) / y_interval
    _ww_nek[i]  = sp.integrate.simpson(arr[_idx.wp]*arr[_idx.wp], x=arr[_idx.y]) / y_interval
    _uw_nek[i]  = sp.integrate.simpson(arr[_idx.up]*arr[_idx.wp], x=arr[_idx.y]) / y_interval

#### ============= ####
#### decomposition ####
#### ============= ####
## temporal coefficients (interpolated)
# Setup incrementer
t0, c0u      = uCoefs.nextValue(); tl_idx  = 0
_ , c0v      = vCoefs.nextValue()
_ , c0w      = wCoefs.nextValue()
t1, c1u      = uCoefs.nextValue()
_ , c1v      = vCoefs.nextValue()
_ , c1w      = wCoefs.nextValue()
toffset = 1.*t0
t       = T[0]
t0      = t0 - toffset # Zeros the coefficients around the first set of values
t1      = t1 - toffset

# Get correct values
while t1 <= t:
    t0, c0u, c0v, c0w = 1.*t1, 1.*c1u, 1.*c1v, 1.*c1w; tl_idx += 1
    t1, c1u = uCoefs.nextValue()
    _ , c1v = vCoefs.nextValue()
    _ , c1w = wCoefs.nextValue()
    t1      = t1 - toffset

# Calculate td fraction
td = (t-t0) / (t1-t0 + eps)

# temporal interpolation
cu = c0u * (1-td) + c1u * td
cv = c0v * (1-td) + c1v * td
cw = c0w * (1-td) + c1w * td


## spatial profile (non-interpolated)
upod      = np.zeros(kmax*jmax)
vpod      = np.zeros(kmax*jmax)
wpod      = np.zeros(kmax*jmax)
u_avg_pod = np.zeros(kmax)
v_avg_pod = np.zeros(kmax)
w_avg_pod = np.zeros(kmax)
_uu_pod   = np.zeros(kmax)
_vv_pod   = np.zeros(kmax)
_ww_pod   = np.zeros(kmax)
_uw_pod   = np.zeros(kmax)

# reconstruct instantaneous
for i in range(m):
    upod += cu[i] * uPsi(i)
    vpod += cv[i] * vPsi(i)
    wpod += cw[i] * wPsi(i)

# reconstruct averages
upod = upod.reshape((kmax,jmax))
vpod = vpod.reshape((kmax,jmax))
wpod = wpod.reshape((kmax,jmax))
for i in range(kmax):
    u_avg_pod[i] = np.trapz(upod[i], x=y_ref) / y_interval
    v_avg_pod[i] = np.trapz(vpod[i], x=y_ref) / y_interval
    w_avg_pod[i] = np.trapz(wpod[i], x=y_ref) / y_interval
    
    # Calculate fluctuations
    up = upod[i] - u_avg_pod[i]
    vp = vpod[i] - v_avg_pod[i]
    wp = wpod[i] - w_avg_pod[i]

    # Get average fluctuations, use simpsons as linear*linear = quadratic
    _uu_pod[i]  = sp.integrate.simpson(up*up, x=y_ref) / y_interval
    _vv_pod[i]  = sp.integrate.simpson(vp*vp, x=y_ref) / y_interval
    _ww_pod[i]  = sp.integrate.simpson(wp*wp, x=y_ref) / y_interval
    _uw_pod[i]  = sp.integrate.simpson(up*wp, x=y_ref) / y_interval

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

ax[2,1].set_title(r'$\langle v^{\prime}w^{\prime} \rangle$')#; ax[2,0].set_xlim(z_nek[0], z_nek[-1])

ax[2,2].set_title(r'$\langle w^{\prime}w^{\prime} \rangle$')#; ax[2,2].set_xlim(z_nek[0], z_nek[-1])

line0, = ax[0,0].plot(z_nek, _uu_nek, label='nek')
ax[1,1].plot(z_nek, _vv_nek)
ax[2,0].plot(z_nek, _uw_nek)
ax[2,2].plot(z_nek, _ww_nek)

# results should be different: nek has different grid for which interpolation occurs on 
line1, = ax[0,0].plot(z_ref, _uu_pod, label='pod')
ax[1,1].plot(z_ref, _vv_pod)
ax[2,0].plot(z_ref, _uw_pod)
ax[2,2].plot(z_ref, _ww_pod)

ax_c = fig.add_subplot(111, frameon=False)
ax_c.clear()
ax_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
ax_c.set_xlabel(r'$z$ [$L$]', labelpad=5)
ax_c.legend(handles=[line0,line1], loc='upper right')

mplutils.standardplot.layout(ax)

fig.tight_layout()
plt.show()

