#!/usr/bin/env python

## -NEKCHECK FILE-
## 2024-02-08
## Andrea Bettini
## ================================================================ 
## Double checks if the total interpolation from our NekRS 
## implementation matches what is given in the POD decomposition.
## ================================================================

import argparse
import numpy as np
import scipy as sp
from itertools import product
from utils.xyzMesh import xyzMesh 
from utils.psiFile import psiFile 
from utils.coefFile import coefFile 

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "compare POD amplitudes for Nek", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("var",        help = "POD Variable", type = str,   default = None)
parser.add_argument("exportpath", help = "POD Variable", type = str,   default = None)
parser.add_argument("m",          help = "POD Variable", type = int,   default = None)
parser.add_argument("t",          help = "POD Variable", type = float, default = None)
parser.add_argument("y",          help = "POD Variable", type = float, default = None)
parser.add_argument("z",          help = "POD Variable", type = float, default = None)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
exportpath = args.exportpath
eps        = 1e-10
m          = args.m
t          = args.t
y          = args.y
z          = args.z

if args.var in ['u', 'v', 'w', 'p']:
    var      = args.var
else:
    raise Exception('m : Given variable not used')

# Get Mesh
Mesh     = xyzMesh(f'{exportpath}/modes/mesh.xyz') 
y_ref    = Mesh.get_y()
z_ref    = Mesh.get_z()
YY       = Mesh.get_y(oneD=False) [:,:,0]
ZZ       = Mesh.get_y(oneD=False) [:,:,0]
kmax     = Mesh.kmax
jmax     = Mesh.jmax

# Get mode
Psi     = psiFile(f'{exportpath}/modes/{var}modes.q') 

# Get coefficients
Coefs   = coefFile(f'{exportpath}/modes/{var}coefs.dat')

#### ========================= ####
#### Get temporal coefficients #### 
#### ========================= ####
# Setup incrementer
t0, c0      = Coefs.nextValue(); tl_idx  = 0
t1, c1      = Coefs.nextValue()
toffset = 1.*t0
t       = t
t0      = t0 - toffset # Zeros the coefficients around the first set of values
t1      = t1 - toffset

# Get correct values
while t1 <= t:
    t0, c0 = 1.*t1, 1.*c1; tl_idx += 1
    t1, c1 = Coefs.nextValue()
    t1     = t1 - toffset

## Calculate td fraction
td = (t-t0) / (t1-t0 + eps)

#### ====================== ####
#### Get spatial conditions ####
#### ====================== ####
# Calculate shift
y_shift = abs( y_ref - y )
z_shift = abs( z_ref - z )
# find closest value
y_idx   = np.argmin( y_shift )
z_idx   = np.argmin( z_shift )

# Get idx 
if y_ref[y_idx] - y <= 0:
    yl_idx = y_idx
    # yh_idx = y_idx + 1
else:
    yl_idx = y_idx - 1
    # yh_idx = y_idx
if z_ref[z_idx] - z <= 0:
    zl_idx = z_idx
    # zh_idx = z_idx + 1
else:
    zl_idx = z_idx - 1
    # zh_idx = z_idx

yh_idx = min(yl_idx + 1, y_ref.shape[0] - 1)
zh_idx = min(zl_idx + 1, z_ref.shape[0] - 1)

# Calculate yd zd fraction
y0 = y_ref[yl_idx]
y1 = y_ref[yh_idx]

z0 = z_ref[zl_idx]
z1 = z_ref[zh_idx]

yd = (y-y0) / (y1-y0 + eps)
zd = (z-z0) / (z1-z0 + eps)

#### ============= ####
#### Interpolation #### 
#### ============= ####
interp = 0
for i in range(m):
    # spatial interpolation
    mode = Psi(i).reshape((kmax,jmax))

    f00 = mode[zl_idx, yl_idx] # f[z0,y0]
    f01 = mode[zl_idx, yh_idx] # f[z0,y1]
    f10 = mode[zh_idx, yl_idx] # f[z1,y0]
    f11 = mode[zh_idx, yh_idx] # f[z1,y1]

    f0  = f00 * (1-zd) + f10 * zd
    f1  = f01 * (1-zd) + f11 * zd

    f   = f0  * (1-yd) + f1  * yd
    
    # temporal interpolation
    amp  = c0[i] * (1-td) + c1[i] * td

    # net interpolation
    interp += amp*f

print(f'{var}(t,y,z) = {interp: .5f}', end='')
print(f' || tl_idx={tl_idx} yl_idx={yl_idx} zl_idx={zl_idx}', end='')
print(f' || td={td:.5f} yd={yd:.5f} zd={zd:.5f}') 


