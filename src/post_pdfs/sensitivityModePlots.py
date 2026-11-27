#!/usr/bin/env python

## -POST FILE-
## 2024-06-19
## Andrea Bettini
## ================================================================ 
## Direct POD
## Using exported data from sensitivity study, constructs plots of
## modes.
##
## Inputs:
## casepath   - filepath where processed data lives
## exportpath - filepath to where data is saved to
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
import os as os
import matplotlib as mpl
fileExtension = 'pgf' # pdf or pgf
if fileExtension == 'pgf':
    mpl.use('pgf')
import matplotlib.pyplot as plt
plt.style.use(f"{os.environ['LOCALLIBS']}/mplutils/andrea.style")
import mplutils.standardplot
import mplutils.standardcontour
import re
from utils.xyzMesh import xyzMesh
from utils.psiFile import psiFile

# https://jwalton.info/Matplotlib-latex-PGF/
## -------------- ##
## SCALE SETTINGS ##
## -------------- ##
LaTeXDocumentWidth = 435
plt.rcParams.update({  
    'font.size' :      10,  # Set font size to 11pt
    'axes.labelsize':  10,  # -> axis labels
    'legend.fontsize': 10,  # -> legends
    'text.usetex': True,
})

# https://jwalton.info/Matplotlib-latex-PGF/
def setSize(width_pt, fraction=1, subplots=(1, 1)):
    """Set figure dimensions to sit nicely in our document.

    Parameters
    ----------
    width_pt: float
            Document width in points
    fraction: float, optional
            Fraction of the width which you wish the figure to occupy
    subplots: array-like, optional
            The number of rows and columns of subplots.
    Returns
    -------
    fig_dim: tuple
            Dimensions of figure in inches
    """
    # Width of figure (in pts)
    fig_width_pt = width_pt * fraction
    # Convert from pt to inches
    inches_per_pt = 1 / 72.27

    # height ratio
    ratio = (4.8/6.4)

    # Figure width in inches
    fig_width_in  = fig_width_pt * inches_per_pt
    # Figure height in inches
    fig_height_in = fig_width_in * ratio * (subplots[0] / subplots[1])

    return (fig_width_in, fig_height_in)

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Postprocess sensitivity modes for mode shapes", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("casepath",   help = "filepath to where cases exist", type = str, default = None)
parser.add_argument("importpath", help = "filepath where data is imported from", type = str, default = None)
parser.add_argument("exportpath", help = "filepath to where files are exported to", type = str, default = None)
parser.add_argument('-m',   '--mode',
                    type    = int,
                    help    = "mode number to create videos of",
                    default = 1
                   )
parser.add_argument('-p',   '--filePrefix',
                    nargs   = '+',
                    type    = str,
                    help    = "prefix letters for snapshots",
                    default = ['d', 'e', 'f']
                   )
parser.add_argument('-c',   '--caseindices',
                    nargs   = '+',
                    type    = int,
                    help    = "case index for pdf plotting",
                    default = [24, 49, 74, 99, 149, 232]
                   )


# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
casepath    = args.casepath
importpath  = args.importpath
exportpath  = args.exportpath
mode        = args.mode
filePrefix  = args.filePrefix
caseindices = args.caseindices

cases = os.listdir(casepath);
refcase = [folder for folder in cases if "_ref" in folder][0]
cases   = [folder for folder in cases if "_n" in folder]
cases.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
cases   = [cases[i] for i in caseindices]
ndata   = [int(folder.split("_n")[1]) for folder in cases] # amount of data used for each case

#### ==================== ####
#### Read Reference Modes ####
#### ==================== ####
# Get Mesh
print('Reading reference mesh         ... ', end='', flush=True)
Mesh      = xyzMesh(f'{casepath}/{refcase}/modes/mesh.xyz')
y         = Mesh.get_y()
z         = Mesh.get_z()
YY        = Mesh.get_y(oneD=False) [:,:,0]
ZZ        = Mesh.get_y(oneD=False) [:,:,0]
kmax      = Mesh.kmax
jmax      = Mesh.jmax
print('done')

# Get reference modes
print('Reading reference mode files   ... ', end='', flush=True)
uPsiRef   = psiFile(f'{casepath}/{refcase}/modes/umodes.q')
vPsiRef   = psiFile(f'{casepath}/{refcase}/modes/vmodes.q')
wPsiRef   = psiFile(f'{casepath}/{refcase}/modes/wmodes.q')
print('done')

# Read Jaccard File Output
data = np.load(f"{importpath}/DataJaccard.npz")
fliparray = data['fliparray'] # contains 1 or -1, depending on whether mode is flipped relative to reference mode

#### ========================== ####
#### Post Process Visualisation ####
#### ========================== ####
## Modes 
casesDigits = len(str( len(cases) ))

#fig, ax = plt.subplots(1,2, squeeze=False, figsize=(12.8,4.8), sharey=True, sharex=True)
if fileExtension == 'pgf': fig, ax = plt.subplots(1,1, squeeze=False, figsize=setSize(LaTeXDocumentWidth, fraction=0.48))
else:                      fig, ax = plt.subplots(1,1, squeeze=False, figsize=(6.4,4.8))

#ax_c = fig.add_subplot(111, frameon=False)
#ax_c.clear()
#ax_c.tick_params(labelcolor='none', which='both', top=False, bottom=False, left=False, right=False)
#ax_c.set_xlabel(r'$y$ [$L$]', labelpad=5)
#ax_c.set_ylabel(r'$z$ [$L$]', labelpad=15)

levels=[None]*3
for var, PsiRef in enumerate([uPsiRef, vPsiRef, wPsiRef]):
    reference = PsiRef(mode).reshape(kmax,jmax)
    vmin      = reference.min()
    vmax      = reference.max()
    norm      = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)

    ref = ax[0,0].contourf(y, z, reference, levels=10, norm=norm, cmap='RdBu_r', extend='both')
    levels[var] = ref.levels

for ncase, folder in enumerate(cases):
    print(f'Saving mp4 reconstruction      ... {ncase+1: >{casesDigits}}/{len(cases)} - 0/3', end='\r', flush=True)
    ndata    = int( folder.split("_n")[1] )

    uPsi   = psiFile(f'{casepath}/{folder}/modes/umodes.q')
    vPsi   = psiFile(f'{casepath}/{folder}/modes/vmodes.q')
    wPsi   = psiFile(f'{casepath}/{folder}/modes/wmodes.q')
    
    # Clear visual
    for text in fig.texts:
        text.set_visible(False)
        del text
    for axe in ax.flatten():
        axe.clear()
    
    #fig.text(0.02,0.95, rf'$n={ndata}$', fontsize=11, horizontalalignment='left')
    for var, (varname, PsiRef, Psi) in enumerate(zip(['u',     'v',     'w'    ],
                                                     [uPsiRef, vPsiRef, wPsiRef],
                                                     [uPsi,    vPsi,    wPsi   ]) ):

        print(f'Saving mp4 reconstruction      ... {ncase+1: >{casesDigits}}/{len(cases)} - {var+1}/3', end='\r', flush=True)
    
        flip      = fliparray[var,mode,ncase]
        reference = PsiRef(mode).reshape(kmax,jmax)
        alternate = Psi(mode).reshape(kmax,jmax)
        vmin      = reference.min()
        vmax      = reference.max()
        norm      = mpl.colors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)        

        #ax[0,0].contourf(y, z, flip*alternate, levels=levels[var], norm=norm, cmap='RdBu_r', extend='both') # _r since RdBu gives red as negative 
        ax[0,0].contourf(y, z, alternate, levels=levels[var], norm=norm, cmap='RdBu_r', extend='both') # _r since RdBu gives red as negative 
        #ax[0,1].contourf(y, z,      reference, levels=levels[var], norm=norm, cmap='RdBu_r', extend='both')

        #ax[0,0].set_title(fr'${{{varname}}}_{{\mathrm{{modal}}}}$', pad=10)
        #ax[0,1].set_title(fr'${{{varname}}}_{{\mathrm{{ref}}}}$', pad=10)
        
        ax[0,0].set_xlabel(r'$y$ [$L$]', fontsize=16)
        ax[0,0].set_ylabel(r'$z$ [$L$]', fontsize=16)
        ax[0,0].tick_params(axis='both', which='major', labelsize=14)


        mplutils.standardcontour.layout(ax)
        fig.savefig(f'{exportpath}/pdfs/{filePrefix[var]}{ndata}.{fileExtension}', bbox_inches='tight')

plt.close(fig)
print('')
