#!/usr/bin/env python

## -POST FILE-
## 2023-12-07
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes export data and creates postprocessing one-point 
## statistics from them.
##
## Inputs:
## exportpath - filepath where export data lives
## k          - #modes to plot for channel videos 
## ================================================================

## Library imports
import argparse
import numpy as np
import os as os
import matplotlib.pyplot as plt
import matplotlib.animation as animation
plt.style.use('/home/andreabettini/llibs/mpl_utils/andrea.style')
import mplutils.standardplot
import mplutils.standardcontour
import re
import scipy as sp
from utils.xyzMesh import xyzMesh
from utils.psiFile import psiFile
from utils.coefFile import coefFile

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Postprocess POD modes", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("exportpath", help = "filepath for exported data", type = str, default = None)
parser.add_argument("keigs",      help = "# modes for stats", type = int, default = None)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
exportpath = args.exportpath
keigs      = args.keigs

# Get Mesh
print('Reading mesh                   ... ', end='', flush=True)
Mesh     = xyzMesh(f'{exportpath}/modes/mesh.xyz')
y        = Mesh.get_y()
z        = Mesh.get_z()
YY       = Mesh.get_y(oneD=False) [:,:,0]
ZZ       = Mesh.get_y(oneD=False) [:,:,0]
kmax     = Mesh.kmax
jmax     = Mesh.jmax
print('done')

# Get modes
print('Reading mode files             ... ', end='', flush=True)
uPsi     = psiFile(f'{exportpath}/modes/umodes.q')
vPsi     = psiFile(f'{exportpath}/modes/vmodes.q')
wPsi     = psiFile(f'{exportpath}/modes/wmodes.q')
pPsi     = psiFile(f'{exportpath}/modes/pmodes.q')
print('done')

# Get coefficients
print('Reading mode coefficients      ... ', end='', flush=True)
uCoefs   = coefFile(f'{exportpath}/modes/ucoefs.dat')
vCoefs   = coefFile(f'{exportpath}/modes/vcoefs.dat')
wCoefs   = coefFile(f'{exportpath}/modes/wcoefs.dat')
pCoefs   = coefFile(f'{exportpath}/modes/pcoefs.dat')
print('done')

# Get postprocessing arrays
print('Reading decomposition arrays   ... ', end='', flush=True)
uArr     = np.load(f'{exportpath}/arrays/u_dpod.npz')
vArr     = np.load(f'{exportpath}/arrays/v_dpod.npz')
wArr     = np.load(f'{exportpath}/arrays/w_dpod.npz')
pArr     = np.load(f'{exportpath}/arrays/p_dpod.npz')
print('done')

#### ================= ####
#### Create Statistics ####
#### ================= ####
u = 0
v = 0
w = 0
_u_ = 0
_v_ = 0
_w_ = 0
_uu_ = 0
_vv_ = 0
_ww_ = 0
_uw_ = 0
_upup_ = 0
_vpvp_ = 0
_wpwp_ = 0
_upwp_ = 0

## We skip the first set of values: statistics can only be calculated using all values except first
t0, uA = uCoefs.nextValue() 
_,  vA = vCoefs.nextValue() 
_,  wA = wCoefs.nextValue()
t1 = 1.*t0

for n in range(1,uCoefs.nsteps):
    
    ## Get data
    tn, uA = uCoefs.nextValue() 
    _,  vA = vCoefs.nextValue() 
    _,  wA = wCoefs.nextValue()
    for k in range(keigs):
        u += uA[k]*uPsi(k)
        v += vA[k]*vPsi(k)
        w += wA[k]*wPsi(k)

    ## Get fractions for update
    dt = tn - t1
    a  = (t1 - t0) / (t1 + dt - t0)
    b  = dt / (t1 + dt - t0)
    
    if n < 30:
        print(f'n = {n} a = {a:.4f} b = {b:.4f}')

    ## Update expectation
    _u_  = a * _u_  + b * u 
    _v_  = a * _v_  + b * v 
    _w_  = a * _w_  + b * w 
    _uu_ = a * _uu_ + b * u*u 
    _vv_ = a * _vv_ + b * v*v 
    _ww_ = a * _ww_ + b * w*w 
    _uw_ = a * _uw_ + b * u*u 

    ## Update iteration values
    t1 += dt
    u *= 0
    v *= 0
    w *= 0 

    if n%2000 == 0: print(f'n = {n} done')

#### ======================= ####
#### Calculate 1D statistics ####
#### ======================= ####
_u_ = _u_.reshape((kmax,jmax))
_v_ = _v_.reshape((kmax,jmax))
_w_ = _w_.reshape((kmax,jmax))
_uu_ = _uu_.reshape((kmax,jmax))
_vv_ = _vv_.reshape((kmax,jmax))
_ww_ = _ww_.reshape((kmax,jmax))
_uw_ = _uw_.reshape((kmax,jmax))

## spanwise average
_u_ = sp.integrate.simpson(_u_, x=y, axis=1) / (y[-1] - y[0])
_v_ = sp.integrate.simpson(_v_, x=y, axis=1) / (y[-1] - y[0])
_w_ = sp.integrate.simpson(_w_, x=y, axis=1) / (y[-1] - y[0])
_uu_ = sp.integrate.simpson(_uu_, x=y, axis=1) / (y[-1] - y[0])
_vv_ = sp.integrate.simpson(_vv_, x=y, axis=1) / (y[-1] - y[0])
_ww_ = sp.integrate.simpson(_ww_, x=y, axis=1) / (y[-1] - y[0])
_uw_ = sp.integrate.simpson(_uw_, x=y, axis=1) / (y[-1] - y[0])

## Make use of following property:
## <X'Y'> = <XY> - <X><Y>
_upup_ = _uu_ - _u_*_u_
_vpvp_ = _vv_ - _v_*_v_
_wpwp_ = _ww_ - _w_*_w_
_upwp_ = _uw_ - _u_*_w_

## Save data
np.savez(f"{exportpath}/arrays/stats_dpod_k{keigs}", z = z,
                                                    _u_ = _u_,
                                                    _v_ = _v_,
                                                    _w_ = _w_,
                                                    _uu_ = _uu_,
                                                    _vv_ = _vv_,
                                                    _ww_ = _ww_,
                                                    _uw_ = _uw_,
                                                    _upup_ = _upup_,
                                                    _vpvp_ = _vpvp_,
                                                    _wpwp_ = _wpwp_,
                                                    _upwp_ = _upwp_
                                                    )
