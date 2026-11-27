#!/usr/bin/env python

## -NEKCHECK FILE-
## 2024-02-07
## Andrea Bettini
## ================================================================ 
## Double checks if the temporal interpolation from our NekRS 
## implementation matches what is given in the POD amplitudes.
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
from utils.xyzMesh import xyzMesh 
#from utils.psiFile import psiFile 
from utils.coefFile import coefFile 

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "compare POD amplitudes for Nek", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("var",        help = "POD Variable", type = str  , default = None)
parser.add_argument("exportpath", help = "POD Variable", type = str  , default = None)
parser.add_argument("m",          help = "POD Variable", type = int  , default = None)
parser.add_argument("t",          help = "POD Variable", type = float, default = None)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
exportpath = args.exportpath
eps        = 1e-10
m          = args.m
t          = args.t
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

# Get coefficients
Coefs   = coefFile(f'{exportpath}/modes/{var}coefs.dat')

# Setup incrementer
t0, c0      = Coefs.nextValue(); tlidx  = 0
t1, c1      = Coefs.nextValue()
toffset = 1.*t0
t       = t
t0      = t0 - toffset # Zeros the coefficients around the first set of values
t1      = t1 - toffset

#### ==== ####
#### Main ####
#### ==== ####
while t1 <= t:
    t0, c0 = 1.*t1, 1.*c1; tlidx += 1
    t1, c1 = Coefs.nextValue()
    t1     = t1 - toffset

## Calculate td fraction
td = (t-t0) / (t1-t0 + eps)

## Calculate mode amplitude
amp0 = c0[m]
amp1 = c1[m]

amp  = amp0 * (1-td) + amp1 * td

## Print amplitude
print(f'{var}coef({m},{args.t:.5f}) : {amp: .5f} || tsim={t:.5f} tl_idx={tlidx} td={td:.5f} AL={(c0[m]): .5f} AH={(c1[m]): .5f}')

##print(f'{var}coef({m},{tl_idx}) : {(df.iloc[m,tl_idx]): .5f}', end='')
##print(f' || ', end='')
##print(f'{var}coef({m},{th_idx}) : {(df.iloc[m,th_idx]): .5f}')

