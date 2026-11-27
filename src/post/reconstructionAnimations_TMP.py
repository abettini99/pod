#!/usr/bin/env python

## -POST FILE-
## 2024-06-18
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes processed data and export data and creates postprocessing 
## animation covering solution reconstruction.
##
## Inputs:
## procpath   - filepath where processed data lives
## exportpath - filepath where export data lives
## k          - #modes to plot for channel videos 
## ================================================================

## Library imports
import argparse
import numpy as np
import os as os
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.animation as animation
plt.style.use(f"{os.environ['LOCALLIBS']}/mplutils/andrea.style")
import mplutils.standardplot
import mplutils.standardcontour
import re
from utils.xyzMesh import xyzMesh
from utils.psiFile import psiFile
from utils.coefFile import coefFile

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Postprocess POD modes", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("procpath",   help = "filepath for processed data", type = str, default = None)
parser.add_argument("exportpath", help = "filepath for exported data", type = str, default = None)
parser.add_argument("keigs",      help = "# modes for stats", type = int, default = None)
parser.add_argument("nfiles",     help = "number of files for animation", type = int, default = -1)
# Parse arguments
args = parser.parse_args()


#### ========= ####
#### Read Data ####
#### ========= ####
procpath   = args.procpath
exportpath = args.exportpath
keigs      = args.keigs
nfiles     = args.nfiles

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
print('done')

# Get coefficients
print('Reading mode coefficients      ... ', end='', flush=True)
uCoefs   = coefFile(f'{exportpath}/modes/ucoefs.dat')
vCoefs   = coefFile(f'{exportpath}/modes/vcoefs.dat')
wCoefs   = coefFile(f'{exportpath}/modes/wcoefs.dat')
print('done')

# Get postprocessing arrays
print('Reading decomposition arrays   ... ', end='', flush=True)
uArr     = np.load(f'{exportpath}/arrays/u_dpod.npz')
vArr     = np.load(f'{exportpath}/arrays/v_dpod.npz')
wArr     = np.load(f'{exportpath}/arrays/w_dpod.npz')
print('done')

# Get DNS data 
print('Found                          ... ', end = '')
files = os.listdir(procpath);
files = [file for file in files if 'pdata' in file]
files.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
print(f'{len(files)} pdata files')


#### ========================= ####
#### Check if pp arrays exists ####
#### ========================= ####
ppFiles = os.listdir(f'{exportpath}/arrays')
ppFiles = [file for file in ppFiles if '_pp_dpod' in file]
ppArrExists = True if len(ppFiles) == 3 else False

if ppArrExists:
    print('Calculating min/max            ... ', end='', flush=True)
    with np.load(f'{exportpath}/arrays/u_pp_dpod.npz') as data:
        umax = data['Ymax']
        umin = data['Ymin']
    with np.load(f'{exportpath}/arrays/v_pp_dpod.npz') as data:
        vmax = data['Ymax']
        vmin = data['Ymin']
    with np.load(f'{exportpath}/arrays/w_pp_dpod.npz') as data:
        wmax = data['Ymax']
        wmin = data['Ymin']
    print('done')
else:
    umax = float('-inf')
    umin = float('inf')
    vmax = float('-inf')
    vmin = float('inf')
    wmax = float('-inf')
    wmin = float('inf')
    print('Calculating min/max            ... ', end='\r', flush=True)
    for n,file in enumerate(files):
        with np.load(f'{procpath}/{file}') as data:
            umax = max( umax, data['u'].max() )
            umin = min( umin, data['u'].min() )
            vmax = max( vmax, data['v'].max() )
            vmin = min( vmin, data['v'].min() )
            wmax = max( wmax, data['w'].max() )
            wmin = min( wmin, data['w'].min() )
        if n%500==0: print(f'Calculating min/max            ... {n}/{len(files)}', end='\r', flush=True)
    print('Calculating min/max            ... done                             ', flush=True)


#### =========== ####
#### Save Arrays ####
#### =========== ####
print('Saving postprocessing arrays   ... ', end='', flush=True)
np.savez(f"{exportpath}/arrays/u_pp_dpod", Ymax=umax,
                                           Ymin=umin
                                           )
np.savez(f"{exportpath}/arrays/v_pp_dpod", Ymax=vmax,
                                           Ymin=vmin
                                           )
np.savez(f"{exportpath}/arrays/w_pp_dpod", Ymax=wmax,
                                           Ymin=wmin
                                           )
print('done')



#### ======================== ####
#### Postprocessing Animation ####
#### ======================== ####
if nfiles != -1:
    files = files[:nfiles]
## Comparison between POD and interpolation
print(f'Saving mp4 reconstruction      ... 0/3 - 0/{len(files)}', end='\r', flush=True)
for i, (var,Ymin,Ymax,Psi,coefs) in enumerate( zip(['u'   ,'v'   ,'w'   ],
                                                   [umin  ,vmin  ,wmin  ],
                                                   [umax  ,vmax  ,wmax  ],
                                                   [uPsi  ,vPsi  ,wPsi  ],
                                                   [uCoefs,vCoefs,wCoefs]) ):

    fig1, ax1 = plt.subplots(2,2, squeeze=False, figsize=(12.8,9.6), sharex=True, sharey=True)
    ax1_c = fig1.add_subplot(111, frameon=False)

    # Add colorbar
    norm = mpl.colors.TwoSlopeNorm(vmin=Ymin, vcenter=0, vmax=Ymax)
    tmp = np.linspace(Ymin, Ymax, kmax*jmax).reshape(kmax,jmax)
    ref = ax1_c.contourf(y, z, tmp, levels=10, norm=norm, cmap='RdBu_r', extend='both')
    levels = np.asarray( ref.levels )
    fig1.subplots_adjust(right=0.8)
    cbar_ax1_c = fig1.add_axes([0.85, 0.15, 0.025, 0.7])
    fig1.colorbar(ref, cax=cbar_ax1_c)

    ax1_c.clear()
    ax1_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
    ax1_c.set_xlabel(r'$y/\delta$ [$-$]', labelpad=5)
    ax1_c.set_ylabel(r'$z/\delta$ [$-$]', labelpad=15)

    for j in range(len(files)):
        # Clear visual
        for text in fig1.texts:
            text.set_visible(False)
            del text
        for ax in ax1.flatten():
            ax.clear()

        # Load new data in
        Y    = np.load(f"{procpath}/{files[j]}")[var]
        Y_k  = np.zeros(kmax*jmax)
        
        t, a = coefs.nextValue()

        # Replot
        #fig1.text(0.02,0.95, rf'$t={t:.5f}$ [$T$]', fontsize=11, horizontalalignment='left')
        ax1[0,0].text(0.0, 1.025, rf'$t={t:.5f}$ [$T$]', fontsize=11,
                     horizontalalignment='left',
                     verticalalignment='bottom',
                     transform=ax1[0,0].transAxes)

        ax1[0,0].set_title(rf'${{{var}}}_{{51}}$',  fontsize=12, pad=10)
        ax1[0,1].set_title(rf'${{{var}}}_{{101}}$', fontsize=12, pad=10)
        ax1[1,0].set_title(rf'${{{var}}}_{{251}}$', fontsize=12, pad=10)
        ax1[1,1].set_title(rf'${{{var}}}_\textrm{{exact}}$',         fontsize=12, pad=10)
        
        for k in range(51):
            Y_k += a[k] * Psi(k)
        ax1[0,0].contourf(y, z, Y_k.reshape((kmax,jmax)), levels=levels, norm=norm, cmap='RdBu_r', extend='both')
        
        Y_k *= 0
        for k in range(101):
            Y_k += a[k] * Psi(k)
        ax1[0,1].contourf(y, z, Y_k.reshape((kmax,jmax)), levels=levels, norm=norm, cmap='RdBu_r', extend='both')
        
        Y_k *= 0
        for k in range(251):
            Y_k += a[k] * Psi(k)
        ax1[1,0].contourf(y, z, Y_k.reshape((kmax,jmax)), levels=levels, norm=norm, cmap='RdBu_r', extend='both')
        
        ax1[1,1].contourf(y, z, Y,                        levels=levels, norm=norm, cmap='RdBu_r', extend='both')
        mplutils.standardcontour.layout(ax1)

        # Save figure
        fig1.savefig(f"{exportpath}/mp4s/slices/{var}{j}.png", dpi=144, bbox_inches='tight')
        print(f'Saving mp4 reconstruction      ... {i+1}/3 - {j+1}/{len(files)}', end='\r', flush=True)
print(f'Saving mp4 reconstruction      ... done                                   ', flush=True)

