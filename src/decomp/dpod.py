#!/usr/bin/env python

## -MAIN FILE-
## 2024-12-26
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes pdata made by filter file, turns it into modes, sorted by
## energy content. Initially based on the tutorial of Julien Weiss
## and then rewritten into the format given by S. Volkwein.
##
## References:
## A Tutorial on the Proper Orthogonal Decomposition - Julien Weiss
## Proper Orthogonal Decomposition: Theory and Reduced-Order
## Modelling - S. Volkwein
##
## Inputs:
## var        - POD variable to decompose into modes.
## procpath   - filepath to find processed data (pdata). 
## exportpath - filepath to where the modes is exported to.
##
## N.B.
## There have been some optimizations to handle infinitely large
## amounts of data.
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
import os as os
import re
from time import time

#### ====== ####
#### Parser ####
#### ====== ####
parser = argparse.ArgumentParser(description = "Calculate POD modes", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("var",        help = "POD Variable", type = str, default = None)
parser.add_argument("procpath",   help = "filepath to get processed data", type = str, default = None)
parser.add_argument("exportpath", help = "filepath for exported data", type = str, default = None)
parser.add_argument("--dataratio",help = "ratio of data to use for modes", type = int, default = -1)
parser.add_argument("--keigs",    help = "number of non-mean eigenmodes to find", type = int, default = 300)
parser.add_argument("--nfiles",   help = "number of files to use", type = int, default = -1)
parser.add_argument("--coeffs",   help = "find coefficients? (0 False, 1 True)", type = int, default = 1)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read data ####
#### ========= ####
## specifications
procpath   = args.procpath
dataratio  = args.dataratio
exportpath = args.exportpath
k_eigs     = args.keigs
nfiles     = args.nfiles
if args.var in ['u', 'v', 'w', 'p']:
    var      = args.var
else:
    raise Exception('Given variable not used')

modefile = f'{var}modes.q'
coeffile = f'{var}coefs.dat'
varfile  = f'{var}_dpod'

## sort files by name -> numerical value
print('Found                          ... ', end = '')
files = os.listdir(procpath);
files = [file for file in files if 'pdata' in file]
files.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
totfiles = len(files)
print(f'{len(files)} pdata files')
if nfiles != -1:
    files = files[:nfiles]
if dataratio != -1:
    files = files[::dataratio]
print(f'Using                          ... {(100*len(files)/totfiles):.2f}% of data')

#### ================================================= ####
#### Construct spatial average, get t, temporal matrix ####
#### ================================================= ####
print('Importing mesh                 ... ', end='', flush=True)
with np.load(f'{procpath}/meshdata.npz') as data:
    y = data['y']
    z = data['z']
kmax,jmax = y.shape
print('done')

print('Calculating spatial averages   ... ', end='', flush=True)
Y_avg = np.zeros((kmax,jmax))
t     = np.zeros(len(files))
## Calculate average using trapezoid rule (using n and n+1 files)
## Also calculating min/max
for n in range(len(files)-1):
    data0 = np.load(f'{procpath}/{files[n]}')
    data1 = np.load(f'{procpath}/{files[n+1]}')
    
    t[n]   = data0['t']
    t[n+1] = data1['t'] # gets overwritten quite often between the loop
    dt     = t[n+1]-t[n] 
    Y_avg += dt/2 * (data0[var]+data1[var])
Y_avg /= (t[-1]-t[0]) 
print('done')

## Temporal Weight Matrix : Quadrature weights
D = np.zeros(len(files))
for n in range(len(files)-1):
    dt      = t[n+1]-t[n]
    D[n]   += dt/2
    D[n+1] += dt/2

#### ============================== ####
#### Construct K = W^.5 Y D YT W^.5 ####
#### ============================== ####
print('Constructing covariance matrix ... ', end='\r', flush=True)
m = kmax*jmax
K = np.zeros((kmax*jmax, kmax*jmax)) 

## Spatial Weight Matrix : Quadrature weights
# 2D non-uniform rectangular mesh
W  = np.zeros((kmax,jmax))
# Calculate spacing between neighbouring nodes
hy = (y[:,1:]-y[:,:-1])
hz = (z[1:,:]-z[:-1,:])
# To calculate area of rectangular element, we only need two sides (so we can exclude most right value, and most top value) 
hy = hy[:-1,:]
hz = hz[:,:-1]
# Area
A  = hy*hz

# Add area weights to each respective node:
# Consider a simplified example: 2x2 element grid
#
#    f20 ----- f21 ----- f22
#     |         |         |
# hz1 |   el2   |   el3   |
#     |         |         |
#    f10 ----- f11 ----- f12
#     |         |         |
# hz0 |   el0   |   el1   |
#     |         |         |
#    f00 ----- f01 ----- f02
#         hy0       hy1
#
#  Calculate function contribution
#  (el0): int f dA = hy0*hz0/4 * (f00 + f01 + f10 + f11)
#  (el1): int f dA = hy1*hz0/4 * (f01 + f02 + f11 + f12)
#  (el2): int f dA = hy0*hz1/4 * (f10 + f11 + f20 + f21)
#  (el3): int f dA = hy1*hz1/4 * (f11 + f12 + f21 + f22)
#
# You can see that the internal node f11 appears 4x more than the corner nodes f00, f02, f20, f22.
# You can also see that edge nodes f01, f10, f12, f21 appears 2x more than the corner nodes.
# The weight array W simply contains the relevant weights for each internal, corner, and edge nodes
#
# In this case, we can construct this weight array by simply offsetting the area array
W[:-1,:-1] += A/4
W[1: ,1: ] += A/4
W[:-1,1: ] += A/4
W[1: ,:-1] += A/4

# System of equation requires the weight array to be flattened (since we solve a problem that is flattened)
W      = W.flatten()
Wp12   = W**(1/2)

## Construct W^1/2 Y D YT W^1/2 via memory efficient approach
## Turns out, the matrix can be built incrementally. Y YT is simply the sum of the outer product of the columns of Y
## with themselves. 
## If we consider W^1/2 Y D^1/2 == bY, then we have a problem of type(bY bYT) == type(Y YT), valid if W and D are
## diagonal matrices.
## This is quite nice because you can build a chunk of the sum at a time, which is what we do below. We construct
## chunks of the sum at a time. 
i        = 0
maxcount = min( len(files), 1000 )
bYT      = np.zeros((maxcount, kmax*jmax))
for n,file in enumerate(files):
    
    # Load data into temporary chunk array
    with np.load(f'{procpath}/{file}') as data:
        # Y:
        # rows - space
        # cols - time
        # YT:
        # rows - time
        # cols - space
        # As each file represents one time slice, we fill in one row per file
        ## The line below is equivalant to filling out (D^1/2 YT W^1/2 == bYT) row-by-row
        ## Easy to verify:
        ## - A snapshot is a column of Y, but we are looking at YT. So a snapshot is given by a row of YT.
        ## - W and D are diagonal matrices.
        ## - Do YT W^1/2 and see that each element of a snapshot is weighted separately by its corresponding
        ##   component of W^1/2
        ## - Do D^1/2 YT and see that each snapshot is weighted by its respective dt 
        bYT[i]  = D[n]**(1/2)*(data[var] - Y_avg).flatten()*Wp12 # m x maxcount matrix, #maxcount of snapshots 
    
    # Update
    if (i<maxcount-1) and (n != len(files)-1): # the matrix is filled up until all rows are non-zero 
        i += 1
    else: # when it is filled, update covariance instead of trying to fill next row 
        # Update the covariance matrix
        K    += bYT.transpose() @ bYT

        # Reset temporary variables
        bYT   = 0. * bYT
        i     = 0

        print(f'Constructing covariance matrix ... {n+1}/{len(files)}', end='\r', flush=True)

## Actual covariance construction
#K = Wp12 @ K @ Wp12
del bYT, Wp12
print(f'Constructing covariance matrix ... done                      ', flush=True)

#### ===================== ####
#### Calculate eigenvalues ####
#### ===================== ####
print('Calculating eigenvalues        ... ', end='', flush=True)
eigvals, bPsi = sp.sparse.linalg.eigs(K, k=min(k_eigs,len(files)-2 ))
eigvals = np.real(eigvals); bPsi = np.real(bPsi)
idxsort = np.argsort(eigvals)[::-1] # argsort returns smallest to biggest, we want other way around.
eigvals = eigvals[idxsort]; bPsi = bPsi[:,idxsort]
print('done')

print('Calculate psi from bPsi        ... ', end='', flush=True)
psi  = np.zeros((K.shape[0],bPsi.shape[1]))
Wm12 = W**(-1/2) # Precomputing this matrix 
# W    = np.diag(W) # Theres no need for this.
for i in range(bPsi.shape[1]):
    psi[:,i] = Wm12 * bPsi[:,i] # this is equal to (Wm12 @ bPsi[:,[i]]).flatten(), with Wm12 a diagonal matrix.
##coeffs = Y.T @ W @ psi TODO
del Wm12 # Remove temporary variable
del bPsi

if eigvals[-1] < 1e-10:
    eigvals = eigvals[:-1]
T_TKE   = np.sum(np.diag(K)) # != np.sum(eigvals)
P_TKE   = eigvals/T_TKE * 100
CS_TKE  = np.cumsum(P_TKE)
print('done')
del K

#print('Functional minimum             ... ', end='', flush=True) 
#err = Y - psi@coeffs.T
#err2 = err.T @ W @ err # Note that err.T @ W @ err gives you a covariance-like matrix. Main diagonal represents
                       # the inner product of err with itself, and the sum of the main diagonal represents the
                       # total error (compare err2 to K above). The actual functional minimum is the main 
                       # diagonal weighted by dt.
#print(f'{np.diag(D @ err2).sum():.2e}')

#### ====================== ####
#### Postprocessing routine ####
#### ====================== ####
## Save yz-mesh file in xyz format
print('Saving mesh file               ... ', end='', flush=True)
with open(f"{exportpath}/modes/mesh.xyz", "w") as file:
    file.write(f'1\n')
    file.write(f'1 {jmax} {kmax}\n')
    np.savetxt(file, np.zeros(jmax*kmax), newline=" ")
    file.write(f'\n')
    np.savetxt(file, y.flatten(), newline=" ")
    file.write(f'\n')
    np.savetxt(file, z.flatten(), newline=" ")
    file.write(f'\n')
    file.close()
print('done')

print('Saving mode file               ... ', end='', flush=True)
## Save spatial mode files in q format
## 0th mode is average solution.
with open(f"{exportpath}/modes/{modefile}", "w") as file:
    file.write(f'1\n')
    file.write(f'1 {jmax} {kmax}\n')
    file.write(f'{k_eigs+1} 0 0 0\n')
    np.savetxt(file, Y_avg.flatten(), newline=" ")
    file.write(f'\n')
    for k in range(min( k_eigs,len(files)-2 )):
        tmp = psi[:,k]
        np.savetxt(file, psi[:,k], newline=" ")
        file.write(f'\n')
print('done')

## Save coefficients
if args.coeffs:
    files = os.listdir(procpath);
    files = [file for file in files if 'pdata' in file]
    files.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
    
    print(f'Saving coefficients            ... {0}/{len(files)}', end='\r', flush=True)
    # maxcount = min( len(files), 80 ) 
    fileiter = 0
    filetot  = int( len(files)/maxcount )
    if len(files)%maxcount!=0: filetot += 1 
    YTW      = np.zeros((maxcount,kmax*jmax))
    Dtmp     = np.zeros((maxcount))
    i        = 0
    for n,file in enumerate(files):

        # Load data into temporary chunk array
        with np.load(f'{procpath}/{file}') as data:
            YTW[i]  = (data[var] - Y_avg).flatten()*W # equal to YT @ W, but done sequentially. 
            Dtmp[i] = data['t']

        # Update
        if (i<maxcount-1) and (n != len(files)-1):
            i += 1
        else:
            # Calculate coefficients 
            coeffs = YTW @ psi

            # Save temporal coefficients
            with open(f"{exportpath}/modes/{coeffile}", "a") as file:
                if fileiter == 0:
                    file.write(f'# coefficient file for {var}\n')
                    file.write(f'# first row:  nmodes ncoeffs\n')
                    file.write(f'# other rows: t m0a m1a m2a m3a ... (mNa -- mode N amplitude, m0a is mean mode amplitude = 1.)\n')
                    file.write(f'{k_eigs+1} {len(files)}\n')
                
                for k in range( coeffs.shape[0] ):
                    tmp = coeffs[k]
                    file.write(f'{Dtmp[k]} ')
                    file.write(f'1. ')
                    np.savetxt(file, tmp, newline=" ")
                    file.write(f'\n')
            
            # Update filenumber
            fileiter += 1
            
            # Reset temporary variables
            if fileiter==filetot-1: # Conditions for the last file
                maxcount = len(files)-fileiter*maxcount # update maxcount
                YTW      = np.zeros((maxcount,kmax*jmax))
                Dtmp     = np.zeros((maxcount))
                i        = 0
            else: # Conditions for the rest of files
                YTW      = 0. * YTW
                Dtmp     = 0. * Dtmp
                i        = 0

            print(f'Saving coefficients            ... {n+1}/{len(files)}', end='\r', flush=True)
    print(f'Saving coefficients            ... done                      ', flush=True)

## Save U_k_s_lst, U_k_d_lst, U, etc.
print('Saving mode properties         ... ', end='', flush=True)
np.savez(f"{exportpath}/arrays/{varfile}", eigvals = eigvals,
                                           T_TKE   = T_TKE,
                                           P_TKE   = P_TKE,
                                           CS_TKE  = CS_TKE,
                                           dataratio = dataratio,
                                           # psi     = psi,
                                           # coeffs  = coeffs,
                                           # Y       = Y,
                                           # Y_avg   = Y_avg,
                                           # y       = y, # Can calculate W with this
                                           # z       = z, # Can calculate W with this
                                           # t       = t, # Can calculate D with this
                                           )
print('done')
