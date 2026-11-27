#!/usr/bin/env python

## -POST FILE-
## 2024-06-18
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes export data and creates an animation that covers v-w mode 
## interaction.
##
## Inputs:
## exportpath - filepath where export data lives
## k          - #modes to plot for channel videos 
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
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
parser.add_argument("exportpath", help = "filepath for exported data", type = str, default = None)
parser.add_argument('-vm',  '--vmodes',
                    nargs   = '+',
                    type    = int,
                    help    = "v modes to use for reconstruction",
                    default = 1
                   )
parser.add_argument('-wm',  '--wmodes',
                    nargs   = '+',
                    type    = int,
                    help    = "w modes to use for reconstruction",
                    default = 1
                   )
parser.add_argument('-p',   '--filePrefix',
                    type    = str,
                    help    = "prefix letter for snapshots",
                    default = 'a'
                   )
parser.add_argument('-n',   '--nfiles',
                    type    = int,
                    help    = "number of files for animation",
                    default = -1
                   )
# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
exportpath = args.exportpath
vmodes     = args.vmodes
wmodes     = args.wmodes
filePrefix = args.filePrefix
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
vPsi     = psiFile(f'{exportpath}/modes/vmodes.q')
wPsi     = psiFile(f'{exportpath}/modes/wmodes.q')
print('done')

# Get coefficients
print('Reading mode coefficients      ... ', end='', flush=True)
vCoefs   = coefFile(f'{exportpath}/modes/vcoefs.dat')
wCoefs   = coefFile(f'{exportpath}/modes/wcoefs.dat')
print('done')

# Get postprocessing arrays
print('Reading decomposition arrays   ... ', end='', flush=True)
vArr     = np.load(f'{exportpath}/arrays/v_dpod.npz')
wArr     = np.load(f'{exportpath}/arrays/w_dpod.npz')
print('done')

#### ======================== ####
#### Postprocessing Animation ####
#### ======================== ####
## Streamline plot of v-w mode interaction
if nfiles == -1:
    nfiles = vCoefs.nsteps
print('Calculating vorticity min/max  ... ', end='\r', flush=True)
o_max    = -np.inf
o_min    = np.inf
vmArr    = [None]*len(vmodes)
wmArr    = [None]*len(wmodes)
dvmdzArr = [None]*len(vmodes)
dwmdyArr = [None]*len(wmodes)
# Store all gradients, for later use.
for i, vmode in enumerate(vmodes):
    vmArr[i]    = vPsi(vmode).reshape(kmax,jmax)
    dvmdzArr[i] = np.gradient(vmArr[i], z, axis=0, edge_order=2) 
for i, wmode in enumerate(wmodes):
    wmArr[i]    = wPsi(wmode).reshape(kmax,jmax)
    dwmdyArr[i] = np.gradient(wmArr[i], y, axis=1, edge_order=2)

for n in range(nfiles):
    t, avArr   = vCoefs.nextValue()
    _, awArr   = wCoefs.nextValue()
    # Calculate contribution of each mode to streamwise vorticity
    dvdz       = 0.
    dwdy       = 0.
    for i, vmode in enumerate(vmodes):
        av     = avArr[vmode]
        dvmdz  = dvmdzArr[i] 
        dvdz  += av*dvmdz
    for i, wmode in enumerate(wmodes):
        aw     = awArr[wmode]
        dwmdy  = dwmdyArr[i] 
        dwdy  += aw*dwmdy
    omega = dwdy - dvdz
    # Update min, max of vorticity by comparison to previous known min, max.
    o_max = max(o_max, omega.max())
    o_min = min(o_min, omega.min())
    print(f'Calculating vorticity min/max  ... {n+1}/{nfiles}', end='\r', flush=True)
vCoefs.reset()
wCoefs.reset()
print('Calculating vorticity min/max  ... done           \n', end='', flush=True)


print('Preparing streamplot routine   ... ', end='\r', flush=True)
# Non-uniform grid --> uniform grid : streamplots doesn't work on non-uniform grid
yi = np.linspace(y[0], y[-1], 4*jmax)
zi = np.linspace(z[0], z[-1], 4*kmax)
YYi, ZZi = np.meshgrid(yi,zi)
vmrArr = [None]*len(vmodes)
wmrArr = [None]*len(wmodes)
vmiArr = [None]*len(vmodes)
wmiArr = [None]*len(wmodes)
# Interpolate solution onto uniform grid, for each mode
print(f'Preparing streamplot routine   ... v - {0}/{len(vmodes)}    ', end='\r', flush=True)
for i in range(len(vmodes)):    
    vmrArr[i] = sp.interpolate.RegularGridInterpolator((z, y), vmArr[i], method="cubic")
    vmiArr[i] = vmrArr[i]((ZZi,YYi))
    print(f'Preparing streamplot routine   ... v - {i}/{len(vmodes)}    ', end='\r', flush=True)
print(f'Preparing streamplot routine   ... w - {0}/{len(wmodes)}    ', end='\r', flush=True)
for i in range(len(wmodes)):
    wmrArr[i] = sp.interpolate.RegularGridInterpolator((z, y), wmArr[i], method="cubic")
    wmiArr[i] = wmrArr[i]((ZZi,YYi))
    print(f'Preparing streamplot routine   ... w - {i}/{len(wmodes)}    ', end='\r', flush=True)
print(f'Preparing streamplot routine   ... done                       \n', end='\r', flush=True)

print('Preparing quiver routine       ... ', end='', flush=True)
# Set up arrow positions 
yq_lst         = np.linspace(y[0], y[-1], 15) # where in y
zq_lst         = np.asarray([0.5, 1.0, 1.5])  # where in z
yq_lst, zq_lst = np.meshgrid(yq_lst, zq_lst)
vmqArr = [None]*len(vmodes)
wmqArr = [None]*len(wmodes)
# Get mode values at each arrow position
for i in range(len(vmodes)): vmqArr[i] = vmrArr[i]((zq_lst, yq_lst)).flatten() 
for i in range(len(wmodes)): wmqArr[i] = wmrArr[i]((zq_lst, yq_lst)).flatten()
yq_lst, zq_lst = yq_lst.flatten(), zq_lst.flatten()
# Set up list where arrow objects are in
patches        = [None]*yq_lst.shape[0]
print('done')


print(f'Saving mp4 reconstruction      ... 0/{nfiles}', end='\r', flush=True)
fig, ax = plt.subplots(1,1, squeeze=False, figsize=(6.4*(y[-1]-y[0])/(z[-1]-z[0]),4.8))

# Colorbar
norm = mpl.colors.TwoSlopeNorm(vmin=o_min, vcenter=0, vmax=o_max)
tmp = np.linspace(o_min, o_max, kmax*jmax).reshape(kmax,jmax)
ref = ax[0,0].contourf(y, z, tmp, levels=10, norm=norm, cmap='RdBu_r')
levels = ref.levels
cb = fig.colorbar(ref, location='right', pad=0)
cb.ax.set_yscale('linear')
cb.ax.set_title(r"$\omega_x$ [$1/T$]", pad=10)

# Title string
titleString = rf''
# first part
if len(vmodes) > 1: 
    titleString += rf'$('
else: 
    titleString += rf'$'

titleString += rf'v_{{{vmodes[0]}}}'

if len(vmodes) > 1:
    titleString += rf','
if len(vmodes) > 2:
    titleString += rf'\cdots,'
if len(vmodes) > 1:
    titleString += rf'v_{{{vmodes[-1]}}}'

if len(vmodes) > 1: 
    titleString += rf')'
else:
    titleString += rf''

# second part
titleString += rf' \longleftrightarrow '

# third part
if len(wmodes) > 1:
    titleString += rf'('
else:
    titleString += rf''

titleString += rf'w_{{{wmodes[0]}}}'

if len(wmodes) > 1:
    titleString += rf','
if len(wmodes) > 2:
    titleString += rf'\cdots,'
if len(wmodes) > 1:
    titleString += rf'w_{{{wmodes[-1]}}}'

if len(wmodes) > 1:
    titleString += rf')$'
else:
    titleString += rf'$'

# Video
for n in range(nfiles): 
      
    # Clear visual
    for text in fig.texts:
        text.set_visible(False)
        del text
    for axe in ax.flatten():
        axe.clear()

    # Load in next time value 
    t, avArr = vCoefs.nextValue()
    _, awArr = wCoefs.nextValue()

    # Calculate contribution of each mode to streamwise vorticity
    dvdz, dwdy = 0., 0.
    for i, vmode in enumerate(vmodes):
        av     = avArr[vmode]
        dvmdz  = dvmdzArr[i]
        dvdz  += av*dvmdz
    for i, wmode in enumerate(wmodes):
        aw     = awArr[wmode]
        dwmdy  = dwmdyArr[i]
        dwdy  += aw*dwmdy
    omega = dwdy - dvdz

    # Get interpolated velocities on uniform grid 
    vi, wi = 0., 0.
    for i, vmode in enumerate(vmodes): vi += avArr[vmode] * vmiArr[i]
    for i, wmode in enumerate(wmodes): wi += awArr[wmode] * wmiArr[i]

    # Add text 
    ax[0,0].text(0.0, 1.025, rf'$t={t:.5f}$ [$T$]', fontsize=11,
                 horizontalalignment='left',
                 verticalalignment='bottom',
                 transform=ax[0,0].transAxes)
    ax[0,0].set_title(titleString, fontsize=12, pad=10)
    
    # Add vorticity contours
    ax[0,0].contourf(y, z, omega, levels=levels, norm=norm, cmap='RdBu_r')
    
    # Add streamlines
    sax = ax[0,0].streamplot(yi, zi, vi, wi, density=1.25, minlength=0.01, maxlength=10, linewidth=0.4, arrowstyle='-', arrowsize=1, color='black', broken_streamlines=False)
    
    """
    # Create arrows along z = 1
    # Get lines from linecollection
    # Each entry in the list is a flow line itself. First column represent y-position, second column is z-position.
    lines   = sax.lines.get_segments()
    patches = []
    for i, line in enumerate(lines):
        yl = line[:,0] 
        zl = line[:,1] 
    
        # get where line is closest to z = 1
        ones = np.ones(yl.shape)
        idxs = np.argwhere(np.diff(np.sign(zl - ones))).flatten()
      
        # get y-position of streamline intersecting z=1
        if idxs.shape[0] > 0:
            for idx in idxs:
                y0, z0 = yl[idx],   zl[idx]
                y1, z1 = yl[idx+1], zl[idx+1]
                
                # get valid intersects
                y_quiver = y0 + (1-z0)*(y1-y0)/(z1-z0)
                if (y_quiver > y[0]) & (y_quiver < y[-1]):
                    vq, wq = vr((1, y_quiver)), wr((1, y_quiver))
               
                    # create patch
                    arrow = mpl.patches.FancyArrowPatch((y_quiver,1), (y_quiver+vq*1e-6, 1+wq*1e-6),
                                                        arrowstyle='fancy', linestyle='none', mutation_scale=0.085,
                                                        edgecolor='none', facecolor='black') 

                    # append
                    patches.append(arrow)
    """
    # Create arrows
    for j in range(len(patches)):
        yq, zq = yq_lst[j], zq_lst[j]
        vq, wq = 0., 0. 
        for i, vmode in enumerate(vmodes): vq += avArr[vmode] * vmqArr[i][j]
        for i, wmode in enumerate(wmodes): wq += awArr[wmode] * wmqArr[i][j]

        # create patch
        arrow = mpl.patches.FancyArrowPatch((yq,zq), (yq+vq*1e-6, zq+wq*1e-6),
                                            arrowstyle='fancy', linestyle='none', mutation_scale=0.10,
                                            edgecolor='none', facecolor='black') 

        # append
        patches[j] = arrow
    p = mpl.collections.PatchCollection(patches, match_original=True) 
    ax[0,0].add_collection(p)    

    # More text
    ax[0,0].axis('scaled')
    ax[0,0].set_xlabel(r'$y/\delta$ [$-$]', fontsize=11)
    ax[0,0].set_ylabel(r'$z/\delta$ [$-$]', fontsize=11)
    ax[0,0].set_xlim(y[0],y[-1])
    ax[0,0].set_ylim(z[0],z[-1])
    mplutils.standardcontour.layout(ax)

    # Save figure
    fig.savefig(f"{exportpath}/mp4s/slices/{filePrefix}{n}.png", dpi=144, bbox_inches='tight')
    print(f'Saving mp4 reconstruction      ... {n+1}/{nfiles}', end='\r', flush=True)
print(f'Saving mp4 reconstruction      ... done                                   ', flush=True)
