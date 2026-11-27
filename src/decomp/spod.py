#!/usr/bin/env python

## -MAIN FILE-
## 2023-11-24
## Andrea Bettini
## ================================================================ 
## Snapshot POD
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
## filepath   - filepath to find processed data (pdata). 
## exportpath - filepath to where the modes is exported to. 
## numfiles   - the number of files to use for filtering, uses the
##              first {numfiles} in the directory (sorted by
##              number).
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
parser.add_argument("filepath",   help = "filepath to get processed data", type = str, default = None)
parser.add_argument("exportpath", help = "filepath for exported data", type = str, default = None)
parser.add_argument("nfiles",     help = "#files to process", type = int, default = None)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read data ####
#### ========= ####
## specifications
filepath   = args.filepath
exportpath = args.exportpath
nfiles     = args.nfiles
k_eigs     = 300
if args.var in ['u', 'v', 'w', 'p']:
    var      = args.var
else:
    raise Exception('Given variable not used')

modefile = f'{var}mode.q'
coeffile = f'{var}coef.q'
varfile  = f'{var}arr'

## sort files by name -> numerical value
print('Found                          ... ', end = '')
files = os.listdir(filepath);
files = [file for file in files if 'pdata' in file]
files.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])
files_total = len(files)
print(f'{files_total} pdata files')
files = files[:nfiles] # Use only specified amount of files 
print(f'Using                          ... {(nfiles/files_total * 100):.1f}% of #pdata') 

#### =================================== ####
#### Construct spatial average and get t ####
#### =================================== ####
print('Importing mesh                 ... ', end='', flush=True)
with np.load(f'{filepath}/meshdata.npz') as data:
    y = data['y']
    z = data['z']
kmax,jmax = y.shape
print('done')

print('Calculating spatial averages   ... ', end='', flush=True)
Y_avg = np.zeros((kmax,jmax))
t     = np.zeros(len(files))

## Calculate average using trapezoid rule (using n and n+1 files)
for n in range(len(files)-1):
    data0 = np.load(f'{filepath}/{files[n]}')
    data1 = np.load(f'{filepath}/{files[n+1]}')
    
    t[n]   = data0['t']
    t[n+1] = data1['t'] # gets overwritten quite often between the loop
    dt     = t[n+1]-t[n] 
    Y_avg += dt/2 * (data0[var]+data1[var])
Y_avg /= (t[-1]-t[0]) 
print('done')

#### ============================== ####
#### Construct K = D^.5 YT W Y D^.5 ####
#### ============================== ####
print('Constructing covariance matrix ... ', end='', flush=True)
m = kmax*jmax
n = len(files)
Y = np.zeros((m,n))

## Import data
for i,file in enumerate(files):
    with np.load(f'{filepath}/{file}') as data:
        # rows - space
        # cols - time
        # As each file represents one time slice, we fill in one row per file
        Y[:,i] = (data[var] - Y_avg).flatten() # m x n matrix, n snapshots

## Spatial Weight Matrix : Quadrature weights
## 2D trapezoid // TODO generalize W construction
W = np.zeros((kmax,jmax))
hxhy = 4/127 * 2/127
W[:,:] = 4*hxhy/4
W[0,:] = W[:,0]  = W[-1,:] = W[:,-1]  = 2*hxhy/4 
W[0,0] = W[0,-1] = W[-1,0] = W[-1,-1] = 1*hxhy/4
W      = W.flatten()
W      = np.diag(W) # TODO Convert to sparse

## Temporal Weight Matrix : Quadrature weights
D = np.zeros(len(files))
for n in range(len(files)-1):
    dt      = t[n+1]-t[n]
    D[n]   += dt/2
    D[n+1] += dt/2
D = np.diag(D) # TODO Convert to sparse

## Actual covariance construction
K = D**(1/2) @ Y.T @ W @ Y @ D**(1/2)
#K = Y.T @ W @ Y
print('done')

#### ===================== ####
#### Calculate eigenvalues ####
#### ===================== ####
print('Calculating eigenvalues        ... ', end='', flush=True)
eigvals, bPhi = sp.sparse.linalg.eigs(K, k=min(k_eigs,len(files)-2 ))
eigvals = np.real(eigvals); bPhi = np.real(bPhi)
idxsort = np.argsort(eigvals)[::-1] # argsort returns smallest to biggest, we want other way around.
eigvals = eigvals[idxsort]; bPhi = bPhi[:,idxsort]
print('done')

print('Using SVD to determine psi     ... ', end='', flush=True)
psi = np.zeros((Y.shape[0],bPhi.shape[1]))
YD12 = Y @ D**(1/2) # Precomputing this seems to save a lot of time. 
                    # Sadly requires a lot of memory if we use a lot of data.
                    # Based on tests with nft=0.4 with tau180, we save half the time.
for i in range(bPhi.shape[1]):
    psi[:,i] = (YD12 @ bPhi[:,[i]]).flatten() / np.sqrt(eigvals[i])
    #psi[:,i] = (Y @ bPhi[:,[i]]).flatten() / np.sqrt(eigvals[i])
coeffs = Y.T @ W @ psi
del YD12 # Remove temporary variable
del bPhi

if eigvals[-1] < 1e-10:
    eigvals = eigvals[:-1]
T_TKE   = np.sum(np.diag(K)) # != np.sum(eigvals)
P_TKE   = eigvals/T_TKE * 100
CS_TKE  = np.cumsum(P_TKE)
print('done')
del K

print('Functional minimum             ... ', end='', flush=True) 
err = Y - psi@coeffs.T
err2 = err.T @ W @ err # Note that err.T @ W @ err gives you a covariance-like matrix. Main diagonal represents
                       # the inner product of err with itself, and the sum of the main diagonal represents the
                       # total error (compare err2 to K above). The actual functional minimum is the main 
                       # diagonal weighted by dt.
print(f'{np.diag(D @ err2).sum():.2e}')

#### ====================== ####
#### Postprocessing routine ####
#### ====================== ####
## TODO REDO SAVE PROCEDURE, CHECK DPOD.py

print('Processing and saving files    ... ', end='', flush=True)
## Save yz-mesh file in xyz format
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

## Save mode-t-mesh in xyz format
mode_nums = np.asarray([i for i in range(k_eigs+1)])
with open(f"{exportpath}/modes/time_mesh.xyz", "w") as file:
    file.write(f'1\n')
    file.write(f'1 {k_eigs+1} {t.shape[0]}\n')
    np.savetxt(file, np.zeros((k_eigs+1, t.shape[0])), newline=" ")
    file.write(f'\n')
    M, T = np.meshgrid(mode_nums, t)
    np.savetxt(file, M.flatten(), newline=" ")
    file.write(f'\n')
    np.savetxt(file, T.flatten(), newline=" ")
    file.write(f'\n')
    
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

## Save temporal coefficient file in q format (temporal coefficient unique to u-v-w mode)
## 0th set of coefficients are just 1s.
with open(f"{exportpath}/modes/{coeffile}", "w") as file:
    file.write(f'1\n')
    file.write(f'1 {k_eigs+1} {t.shape[0]}\n')
    file.write(f'0 0 0 0\n')
    np.savetxt(file, np.ones(len(files)), newline=" ")
    file.write(f'\n')
    for k in range(min( k_eigs,len(files)-2 )):
        tmp = coeffs[:,k] 
        np.savetxt(file, tmp, newline=" ")
        file.write(f'\n')

## Save U_k_s_lst, U_k_d_lst, U, etc.
np.savez(f"{exportpath}/arrays/{varfile}", eigvals = eigvals,
                                           T_TKE   = T_TKE,
                                           P_TKE   = P_TKE,
                                           CS_TKE  = CS_TKE,
                                           psi     = psi,
                                           coeffs  = coeffs,
                                           # Y       = Y,
                                           Y_avg   = Y_avg,
                                           y       = y, # Can calculate W with this
                                           z       = z, # Can calculate W with this
                                           t       = t, # Can calculate D with this
                                           )
print('done')

