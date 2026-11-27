#!/usr/bin/env python

## -POST FILE-
## 2023-12-07
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes processed data and export data and creates postprocessing 
## visuals.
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
import matplotlib.pyplot as plt
import matplotlib.animation as animation
plt.style.use('/home/andreabettini/llibs/mpl_utils/andrea.style')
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

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
procpath   = args.procpath 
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
ppArrExists = True if len(ppFiles) == 4 else False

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
#t    = np.zeros(3000)
#amp  = np.zeros(3000)
#for i in range(3000):
#    t[i], c = uCoefs.nextValue()
#    amp[i] = c[251]
#
#
#plt.plot(t,amp,marker='none')
#plt.show()

#### ====================== ####
#### Postprocessing Visuals ####
#### ====================== ####
## Visualize eigenvalues
print('Saving eigenvalue graph        ... 0/4', end='\r', flush=True)
for i, (var,arr) in enumerate( zip(['u','v','w'], [uArr,vArr,wArr]) ):

    # Set local variables
    eigvals = arr['eigvals']
    P_TKE   = arr['P_TKE']
    T_TKE   = arr['T_TKE']

    ## Find largest integer k in log(A_m) = log(k) + b such that log(A) < log(A_m), with b smallest exponent in log(A)
    ## TODO Explain this better: it basically finds the min_val in the form of log(k) + b, with k integer,
    ## and b being the smallest exponent in log(data).
    log_eigvals  = np.log10(eigvals) 
    smallest_exp = np.min(log_eigvals.round())-1
    decade_pos   = np.log10([i for i in range(1,10)]) + smallest_exp # A = k x 10^b -> log(A) = log(k) + b
    min_pos      = np.abs( (decade_pos - log_eigvals.min()) ).argmin()
    min_val      = 10**decade_pos[min_pos] ## set_lim calculates the log value

    x = 1+np.asarray([i for i in range(eigvals.shape[0])])

    fig1, ax1 = plt.subplots(1,1, squeeze=False, figsize=(6.4,4.8))
    ax1[0,0].semilogy(x, eigvals, markevery=[i for i in range(15)])
    ax1[0,0].set_xlim(0, eigvals.shape[0])
    ax1[0,0].set_ylim(min_val, None)
    ax1[0,0].set_ylabel(r'$\lambda_i$ [$L{^2}\,\,\,T^{-2}$]')
    ax1[0,0].set_xlabel(r'Mode $i$')
    ax1_t = ax1[0,0].twinx()
    ax1_t.semilogy(x, P_TKE, alpha = 0)
    ax1_t.tick_params(axis='y', which='major', length=3.5, width=2, direction='in', color='red',
            bottom=True, top=True, left=True, right=True)
    ax1_t.tick_params(axis='y', which='minor', length=1.75, width=2, direction='in', color='red',
            bottom=True, top=True, left=True, right=True)
    ax1_t.set_ylim(min_val/T_TKE*100, None)
    ax1_t.set_ylabel(r'% TKE [$-$]')
    mplutils.standardplot.layout(ax1)

    # Save file
    fig1.savefig(f"{exportpath}/pdfs/{var}Lamb.pdf")
    fig1.savefig(f"{exportpath}/pngs/{var}Lamb.png")
    print(f'Saving eigenvalue graph        ... {i+1}/4', end='\r', flush=True)
print('Saving eigenvalue graph        ... done      ', flush=True)

## Visualize Cumulative Energy
print('Saving cumu. energy graph      ... ', end='', flush=True)
fig5, ax5 = plt.subplots(1,1, squeeze=False, figsize=(6.4,4.8))
ax5[0,0].plot(x, uArr['CS_TKE'], markevery=[i for i in range(15)])
ax5[0,0].plot(x, vArr['CS_TKE'], markevery=[i for i in range(15)])
ax5[0,0].plot(x, wArr['CS_TKE'], markevery=[i for i in range(15)])
ax5[0,0].set_xlim(0, uArr['CS_TKE'].shape[0])
ax5[0,0].set_ylim(0, 100)
ax5[0,0].set_ylabel(r'$\sum^i_n \lambda_n$ [$\%$]', labelpad=-2)
ax5[0,0].set_xlabel(r'Mode $i$')
mplutils.standardplot.layout(ax5)
fig5.savefig(f"{exportpath}/pngs/CS_TKE.png")
fig5.savefig(f"{exportpath}/pdfs/CS_TKE.pdf")
print('done')

# ## Comparison between POD and interpolation
# print(f'Saving mp4 reconstruction      ... 0/4', end='\r', flush=True)
# for i, (var,Ymin,Ymax,Psi,coefs) in enumerate( zip(['u'   ,'v'   ,'w'   ], 
#                                                    [umin  ,vmin  ,wmin  ], 
#                                                    [umax  ,vmax  ,wmax  ],
#                                                    [uPsi  ,vPsi  ,wPsi  ],
#                                                    [uCoefs,vCoefs,wCoefs]) ):
#     
#     Y   = np.load(f"{procpath}/{files[0]}")[var]
#     
#     fig2, ax2 = plt.subplots(1,2, squeeze=False, figsize=(12.8,4.8), sharey=True)
#     ax2_c = fig2.add_subplot(111, frameon=False)
# 
#     # Add colorbar
#     ref = ax2_c.contourf(y,z, Y, vmin=Ymin, vmax=Ymax, cmap='jet', levels=15 )
#     fig2.subplots_adjust(right=0.8)
#     cbar_ax2_c = fig2.add_axes([0.85, 0.15, 0.025, 0.7])
#     fig2.colorbar(ref, cax=cbar_ax2_c)
# 
#     ax2_c.clear()
#     ax2_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
#     ax2_c.set_xlabel(r'$y$ [$L$]', labelpad=5)
#     ax2_c.set_ylabel(r'$z$ [$L$]', labelpad=15)
# 
#     def animate(i):
#         # Clear visual
#         for text in fig2.texts:
#             text.set_visible(False)
#             del text
#         for ax in ax2.flatten():
#             ax.clear()
# 
#         # Load new data in
#         Y    = np.load(f"{procpath}/{files[i]}")[var]
#         Y_k  = np.zeros(kmax*jmax)
# 
#         t, a = coefs.nextValue()
#         for k in range(keigs):
#             Y_k += a[k] * Psi(k)
# 
#         # Replot
#         fig2.text(0.02,0.95, rf'$t={t:.5f}$ [$T$]', fontsize=11, horizontalalignment='left')
# 
#         ax2[0,0].set_title(rf'$Y_{{{keigs}}}$')
#         ax2[0,1].set_title(rf'$Y$')
#         ax2[0,0].contourf(y,z, Y_k.reshape((kmax,jmax)), vmin=Ymin, vmax=Ymax, cmap='jet', levels=15 )
#         ax2[0,1].contourf(y,z, Y,                        vmin=Ymin, vmax=Ymax, cmap='jet', levels=15 )
#         mplutils.standardcontour.layout(ax2)
# 
#     # Call animate method
#     ani = animation.FuncAnimation(fig2, animate, frames=1500, interval=0.05*1000, blit=False)
#     ani.save(filename=f"{exportpath}/mp4s/{var}sol_k{keigs}.mp4", writer="ffmpeg")
#     print(f'Saving mp4 reconstruction      ... {i+1}/4', end='\r', flush=True)
# print(f'Saving mp4 reconstruction      ... done     ', flush=True)
