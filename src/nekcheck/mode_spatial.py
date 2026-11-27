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
import pandas as pd
from time import time
from utils.xyzMesh import xyzMesh 
from utils.psiFile import psiFile 
#from utils.coefFile import coefFile 

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "compare POD amplitudes for Nek", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("var",        help = "POD Variable", type = str, default = None)
parser.add_argument("exportpath", help = "POD Variable", type = str, default = None)
parser.add_argument("m",          help = "POD Variable", type = int, default = None)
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
mode    = Psi(m).reshape((kmax,jmax))

#### ==== ####
#### Main ####
#### ==== ####
## Calculate shift
y_shift = abs( y_ref - y )
z_shift = abs( z_ref - z )
## find closest value
y_idx   = np.argmin( y_shift )
z_idx   = np.argmin( z_shift )

## Get idx 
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

yh_idx = yl_idx + 1
zh_idx = zl_idx + 1

## Calculate yd zd fraction
y0 = y_ref[yl_idx]
y1 = y_ref[yh_idx]

z0 = z_ref[zl_idx]
z1 = z_ref[zh_idx]

yd = (y-y0) / (y1-y0 + eps)
zd = (z-z0) / (z1-z0 + eps)

## Calculate mode amplitude
f00 = mode[zl_idx, yl_idx] # f[z0,y0]
f01 = mode[zl_idx, yh_idx] # f[z0,y1]
f10 = mode[zh_idx, yl_idx] # f[z1,y0]
f11 = mode[zh_idx, yh_idx] # f[z1,y1]

f0  = f00 * (1-zd) + f10 * zd
f1  = f01 * (1-zd) + f11 * zd

f   = f0  * (1-yd) + f1  * yd

## Print mode value
print(f'{var}mode({m},{y: .3f},{z: .3f}) : {f: .5f}')


##print(f'{var}mode({m}) : ')
##print(f'f00 = {(mode[zl_idx,yl_idx]): .5f} || f01 = {(mode[zl_idx,yh_idx]): .5f}')
##print(f'f10 = {(mode[zh_idx,yl_idx]): .5f} || f11 = {(mode[zh_idx,yh_idx]): .5f}')




## Print amplitude
#print(f'{var}coef({m},{tl_idx}) : {(df.iloc[m,tl_idx]): .5f}', end='')
#print(f' || ', end='')
#print(f'{var}coef({m},{th_idx}) : {(df.iloc[m,th_idx]): .5f}')

