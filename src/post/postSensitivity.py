#!/usr/bin/env python

## -POST FILE-
## 2024-06-18
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes the sensitivity analysis cases and constructs the Jaccard
## Index of the eigenmodes constructed from a reduced data set  
## against the case which uses all data.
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
import matplotlib.pyplot as plt
plt.style.use('/home/andreabettini/llibs/mpl_utils/andrea.style')
import mplutils.standardplot
import mplutils.standardcontour
import re
from utils.xyzMesh import xyzMesh
from utils.psiFile import psiFile
from utils.OverlapUnion import ipOverlap, ipUnion

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Postprocess sensitivity modes for Jaccard Index", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("casepath",   help = "filepath to where cases exist", type = str, default = None)
parser.add_argument("exportpath", help = "filepath to where files are exported to", type = str, default = None)
# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
casepath   = args.casepath
exportpath = args.exportpath

cases = os.listdir(casepath);
refcase = [folder for folder in cases if "_ref" in folder][0]
cases   = [folder for folder in cases if "_n" in folder]
cases.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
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

# Refine grid by adding halfway points
y2 = (y[1:] + y[:-1])/2; y2 = np.sort(np.hstack((y2,y)))
z2 = (z[1:] + z[:-1])/2; z2 = np.sort(np.hstack((z2,z)))
YY2, ZZ2 = np.meshgrid(y2, z2)

# Get reference modes
print('Reading reference mode files   ... ', end='', flush=True)
uPsiRef   = psiFile(f'{casepath}/{refcase}/modes/umodes.q')
vPsiRef   = psiFile(f'{casepath}/{refcase}/modes/vmodes.q')
wPsiRef   = psiFile(f'{casepath}/{refcase}/modes/wmodes.q')
print('done')

# Create Jaccard Index 2D Array, measuring similarity between reference test case and other cases
J       = np.zeros((3, uPsiRef.nmodes, len(cases)))
UnionArr1 = np.empty(YY2.shape)
InterArr1 = np.empty(YY2.shape)
tmpUnionArr1 = np.zeros(z2.shape)
tmpInterArr1 = np.zeros(z2.shape)

# Sometimes the modes are flipped for a test case relative to the reference test case,
# so we check whether the flipped mode is better or not. The max Jaccard index of the two 
# that are calculated is the correct version.
#
# We make a note of which case we flip and we do not in the flipvalue array.
fliparray    = np.zeros((3, uPsiRef.nmodes, len(cases)), dtype=np.int8)
UnionArr2    = np.empty(YY2.shape) 
InterArr2    = np.empty(YY2.shape) 
tmpUnionArr2 = np.zeros(z2.shape)
tmpInterArr2 = np.zeros(z2.shape)

# Loop through mode studies that are generated using less data
for ncase, folder in enumerate(cases):
    print(f'Processing alternative case    ... {ncase+1}/{len(cases)}', flush=True)
    print(f'Reading mode files             ... ', end='', flush=True)
    uPsi  = psiFile(f'{casepath}/{folder}/modes/umodes.q')
    vPsi  = psiFile(f'{casepath}/{folder}/modes/vmodes.q')
    wPsi  = psiFile(f'{casepath}/{folder}/modes/wmodes.q')
    print('done')

    for var, (varName, PsiRef, Psi) in enumerate( zip(['u',     'v',     'w'    ],
                                                      [uPsiRef, vPsiRef, wPsiRef],
                                                      [uPsi,    vPsi,    wPsi   ]) ):
       
        nmodesDigits = len(str(PsiRef.nmodes))
        for mode in range(PsiRef.nmodes):
            
            # Interpolators
            # mode 0 is the mean mode
            print(f'Processing {varName} mode {(mode): >{nmodesDigits}}/{PsiRef.nmodes-1}   ', end='\r', flush=True)
            reference = sp.interpolate.RegularGridInterpolator((z, y), PsiRef(mode).reshape(kmax,jmax)) 
            alternate = sp.interpolate.RegularGridInterpolator((z, y), Psi(mode).reshape(kmax,jmax))
           
            # Get union and intersect points on refined grid for 2D problems
            ipRef = reference((ZZ2, YY2))
            ipAlt = alternate((ZZ2, YY2))
            for k in range(UnionArr1.shape[0]):
                UnionArr1[k] = ipUnion  (ipRef[k],  ipAlt[k])
                InterArr1[k] = ipOverlap(ipRef[k],  ipAlt[k])
                UnionArr2[k] = ipUnion  (ipRef[k], -ipAlt[k])
                InterArr2[k] = ipOverlap(ipRef[k], -ipAlt[k])

            # Integrate to get Jaccard Index
            for k in range(UnionArr1.shape[0]):
                tmpUnionArr1[k] = sp.integrate.trapz(UnionArr1[k], x=y2)
                tmpInterArr1[k] = sp.integrate.trapz(InterArr1[k], x=y2)
                tmpUnionArr2[k] = sp.integrate.trapz(UnionArr2[k], x=y2)
                tmpInterArr2[k] = sp.integrate.trapz(InterArr2[k], x=y2)

            J1 = sp.integrate.trapz(tmpInterArr1, x=z2) / sp.integrate.trapz(tmpUnionArr1, x=z2)
            J2 = sp.integrate.trapz(tmpInterArr2, x=z2) / sp.integrate.trapz(tmpUnionArr2, x=z2)

            J[var,mode,ncase]         = max(J1, J2) 
            fliparray[var,mode,ncase] = 1 if J1 >= J2 else -1

        print('')

# Save Jaccard Index for additional postprocessing
np.savez(f'{exportpath}/DataJaccard.npz', J=J, fliparray=fliparray, n=ndata)

