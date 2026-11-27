#!/usr/bin/env python

## -PRE_STATISTICS FILE-
## 2024-02-15
## Andrea Bettini
## ================================================================ 
## CHA Statistics File
## Given a TCF folder in procdata, constructs the statistics of the
## TCF using purely the data provided. This can mismatch with cha
## as can be sampled at different rates
## ================================================================ 

## Library imports
import numpy as np
import scipy as sp
import pandas as pd
import os
import re
import argparse
from time import time
import matplotlib.pyplot as plt
plt.style.use('/home/andreabettini/llibs/mpl_utils/andrea.style')
import mplutils.standardplot
import mplutils.standardcontour

## https://stackoverflow.com/questions/5967500/how-to-correctly-sort-a-string-with-a-number-inside
def atoi(text):
    return int(text) if text.isdigit() else text
def natural_keys(text):
    '''
    alist.sort(key=natural_keys) sorts in human order
    http://nedbatchelder.com/blog/200712/human_sorting.html
    (See Toothy's implementation in the comments)
    '''
    return [ atoi(c) for c in re.split(r'(\d+)', text) ]

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Process raw data from TCF simulation into usable data", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("Retau",       help = "Retau to process", type = int, default = None)
parser.add_argument("exportpath",  help = "filepath where figures are exported to", type = str, default = None)

# Parse arguments
args = parser.parse_args()

#### ==== ####
#### Main ####
#### ==== ####

## ============== ##
## Reference Data ##
## ============== ##
df = pd.read_csv(f"./refdata/Re{args.Retau}.prof",
                 skiprows=25,
                 names=["y/h", "y+", "U+", "u'+", "v'+", "w'+", "-Om_z+", "om_x'+", "om_y'+", "om_z'+", "uv'+", "uw'+", "vw'+", "pr'+", "ps'+", "psto'+", "p'"],
                 sep=r'\s+')
                 
## ======== ##
## Cha Data ##
## ======== ##
print(f'Processing mesh file')
with np.load(f"./procdata/tau{args.Retau}/meshdata.npz") as data:
    y = data['y'][0,:]
    z = data['z'][:,0]

files = os.listdir(f"./procdata/tau{args.Retau}")
files = [file for file in files if 'pdata' in file]
files.sort(key=natural_keys)
print(f'Processing {len(files)} DNS datafiles')
_u_2d  = 0
_v_2d  = 0
_w_2d  = 0
_uu_2d = 0
_uv_2d = 0
_uw_2d = 0
_vv_2d = 0
_vw_2d = 0
_ww_2d = 0
t0     = 0
t1     = 0

#### ======================= ####
#### Calculate 2D statistics ####
#### ======================= ####
for i, file in enumerate(files):
    
    ## Load data
    with np.load(f"./procdata/tau{args.Retau}/{file}") as data:
        u = data['u']
        v = data['v']
        w = data['w']
        t = data['t']

    if i==0: 
        t0 = 1*t
        t1 = 1*t
        dt = t - t1
    
    else:
        ## Calculate coefficients
        dt = t - t1
        a = (t1 - t0)/(t1 + dt - t0)
        b = dt/(t1 + dt - t0)

        #if i<30:
        #    if i==1: print(f"i, a, b")
        #    print(f"{i}, {a:.6f}, {b:.6f}")
    
        ## Update expectation
        _u_2d  = a * _u_2d  + b * u
        _v_2d  = a * _v_2d  + b * v
        _w_2d  = a * _w_2d  + b * w
        _uu_2d = a * _uu_2d + b * u*u
        _uv_2d = a * _uv_2d + b * u*v
        _uw_2d = a * _uw_2d + b * u*w
        _vv_2d = a * _vv_2d + b * v*v
        _vw_2d = a * _vw_2d + b * v*w
        _ww_2d = a * _ww_2d + b * w*w

    t1 += dt
    if ( ((i%2000==0) & (i>0)) | (i==len(files)-1)): print(f"{i+1}/{len(files)} files processed", flush=True)

#### ======================= ####
#### Calculate 1D statistics ####
#### ======================= ####
## spanwise average
_u_1d  = sp.integrate.simpson(_u_2d,  x=y, axis=1) / (y[-1]-y[0]) 
_v_1d  = sp.integrate.simpson(_v_2d,  x=y, axis=1) / (y[-1]-y[0]) 
_w_1d  = sp.integrate.simpson(_w_2d,  x=y, axis=1) / (y[-1]-y[0]) 
_uu_1d = sp.integrate.simpson(_uu_2d, x=y, axis=1) / (y[-1]-y[0]) 
_uv_1d = sp.integrate.simpson(_uv_2d, x=y, axis=1) / (y[-1]-y[0]) 
_uw_1d = sp.integrate.simpson(_uw_2d, x=y, axis=1) / (y[-1]-y[0]) 
_vv_1d = sp.integrate.simpson(_vv_2d, x=y, axis=1) / (y[-1]-y[0]) 
_vw_1d = sp.integrate.simpson(_vw_2d, x=y, axis=1) / (y[-1]-y[0]) 
_ww_1d = sp.integrate.simpson(_ww_2d, x=y, axis=1) / (y[-1]-y[0]) 

## Make use of following property:
## <X'Y'> = <XY> - <X><Y>
_upup_1d = _uu_1d - _u_1d*_u_1d
_upvp_1d = _uv_1d - _u_1d*_v_1d
_upwp_1d = _uw_1d - _u_1d*_w_1d
_vpvp_1d = _vv_1d - _v_1d*_v_1d
_vpwp_1d = _vw_1d - _v_1d*_w_1d
_wpwp_1d = _ww_1d - _w_1d*_w_1d

#### ================ ####
#### Plotting Routine ####
#### ================ ####
# plot dns
# in TCF: u_tau = 1, hence u+ = u
# v -> w, w -> v
z_ref      = df["y/h"]
_u_ref    = df["U+"]
_upup_ref = df["u'+"]*df["u'+"]
_upwp_ref = df["uv'+"]
_vpvp_ref = df["w'+"]*df["w'+"]
_wpwp_ref = df["v'+"]*df["v'+"]

## Covariance
fig, ax = plt.subplots(3,3, squeeze=False, figsize=(19.2,14.4), sharex=True)

ax[0,0].set_title(r'$\langle u^{\prime}u^{\prime} \rangle$')#; ax[0,0].set_xlim(z_nek[0], z_nek[-1])

ax[0,1].set_title(r'$\langle u^{\prime}v^{\prime} \rangle$')#; ax[1,0].set_xlim(z_nek[0], z_nek[-1])

ax[0,2].set_title(r'$\langle u^{\prime}w^{\prime} \rangle$')#; ax[2,0].set_xlim(z_nek[0], z_nek[-1])

fig.delaxes(ax[1,0])

ax[1,1].set_title(r'$\langle v^{\prime}v^{\prime} \rangle$')#; ax[1,1].set_xlim(z_nek[0], z_nek[-1])

ax[1,2].set_title(r'$\langle v^{\prime}w^{\prime} \rangle$')#; ax[2,1].set_xlim(z_nek[0], z_nek[-1])

fig.delaxes(ax[2,0])

fig.delaxes(ax[2,1])

ax[2,2].set_title(r'$\langle w^{\prime}w^{\prime} \rangle$')#; ax[2,2].set_xlim(z_nek[0], z_nek[-1])

# reference
l1, = ax[0,0].plot(z_ref, _upup_ref, linestyle='-', color='black', marker='none', linewidth=1.25, label='dns_ref')
ax[0,2].plot(z_ref, _upwp_ref, linestyle='-', color='black', marker='none', linewidth=1.25)
ax[1,1].plot(z_ref, _vpvp_ref, linestyle='-', color='black', marker='none', linewidth=1.25)
ax[2,2].plot(z_ref, _wpwp_ref, linestyle='-', color='black', marker='none', linewidth=1.25)

plt.gca().set_prop_cycle(None)

# plots
l2, = ax[0,0].plot(z, _upup_1d, label='code_dns')
ax[0,1].plot(z, _upvp_1d, color='grey')
ax[0,2].plot(z, _upwp_1d)
ax[1,1].plot(z, _vpvp_1d)
ax[1,2].plot(z, _vpwp_1d, color='grey')
ax[2,2].plot(z, _wpwp_1d)

ax_c = fig.add_subplot(111, frameon=False)
ax_c.clear()
ax_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
ax_c.set_xlabel(r'$z$ [$L$]', labelpad=5)

ax_c.legend(handles=[l1,l2], loc='lower left')

mplutils.standardplot.layout(ax)

fig.tight_layout()

## Mean statistics
fig2, ax2 = plt.subplots(1,3, squeeze=False, figsize=(19.2,4.8))

ax2[0,0].set_title(r'$\langle u \rangle$')#; ax[0,0].set_xlim(z_nek[0], z_nek[-1])

ax2[0,1].set_title(r'$\langle v \rangle$')#; ax[1,0].set_xlim(z_nek[0], z_nek[-1])

ax2[0,2].set_title(r'$\langle w \rangle$')#; ax[2,0].set_xlim(z_nek[0], z_nek[-1])

# reference
ax2[0,0].semilogx(z_ref*args.Retau, _u_ref, linestyle='-', color='black', marker='none', linewidth=1.25)

# plots
ax2[0,0].semilogx(z*args.Retau, _u_1d)
ax2[0,1].plot(z*args.Retau, _v_1d, color='grey')
ax2[0,2].plot(z*args.Retau, _w_1d, color='grey')

ax2_c = fig2.add_subplot(111, frameon=False)
ax2_c.clear()
ax2_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
ax2_c.set_xlabel(r'$z^+$ [$-$]', labelpad=5)

mplutils.standardplot.layout(ax2)

fig2.tight_layout()

## Save files
if (args.exportpath == '.'):
    fig.savefig(f"./covariance.pdf")
    fig.savefig(f"./covariance.png")
    fig2.savefig(f"./meanflow.pdf")
    fig2.savefig(f"./meanflow.png")
    np.savez(f"./stats_dns", z = z,
                             _u_    = _u_1d,
                             _v_    = _v_1d,
                             _w_    = _w_1d,
                             _upup_ = _upup_1d,
                             _vpvp_ = _vpvp_1d,
                             _wpwp_ = _wpwp_1d,
                             _upwp_ = _upwp_1d
                             )
else:
    fig.savefig(f"{args.exportpath}/pdfs/covariance.pdf")
    fig.savefig(f"{args.exportpath}/pngs/covariance.png")
    fig2.savefig(f"{args.exportpath}/pdfs/meanflow.pdf")
    fig2.savefig(f"{args.exportpath}/pngs/meanflow.png")
    np.savez(f"{args.exportpath}/arrays/stats_dns", z = z,
                                                    _u_    = _u_1d,
                                                    _v_    = _v_1d,
                                                    _w_    = _w_1d,
                                                    _upup_ = _upup_1d,
                                                    _vpvp_ = _vpvp_1d,
                                                    _wpwp_ = _wpwp_1d,
                                                    _upwp_ = _upwp_1d
                                                    )

