#!/usr/bin/env python

## -PRE RUN FILE-
## 2024-02-20
## Andrea Bettini
## ================================================================ 
## Based on the number of flowthroughs, figure out the number of
## files required to get there. Used to establish number of files
## for the decomposition process, as long as it is not the online
## version of POD.
##
## Inputs:
## filepath      - Filepath to procdata
## nflowthroughs - Number of flowthrough required 
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
import os as os
import matplotlib.pyplot as plt
from matplotlib import ticker
import matplotlib.animation as animation
plt.style.use('/home/andreabettini/llibs/mpl_utils/andrea.style')
import mplutils.standardplot
import mplutils.standardcontour
import re

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Calculates number of flowthroughs of data in folder", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("filepath",      help = "path of file to calculate flowthroughs", type = str, default = None)
parser.add_argument("nflowthroughs", help = "number of flowthroughs", type = float, default = None)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read data ####
#### ========= ####
## specifications
filepath = args.filepath
nft      = args.nflowthroughs
kmax     = 128
jmax     = 128
dim      = (6,4,2)

## sort files by name -> numerical value
files = os.listdir(filepath);
files = [file for file in files if 'pdata' in file]
files.sort(key=lambda var:[int(x) if x.isdigit() else x for x in re.findall(r'[^0-9]|[0-9]+', var)])

#### =================================== ####
#### Construct spatial average and get t ####
#### =================================== ####
## Calculate number of files needed for flowthrough using trapezoid rule (using n and n+1 files)
x_avg  = 0
tbegin = 0

## Get dimensions
with np.load(f'{filepath}/meshdata.npz') as data:
    ## Get dimensions
    y      = data['y'][0,:]
    z      = data['z'][:,0]

## Get data
for n in range(len(files)-1):
    ## Load data in
    data0 = np.load(f'{filepath}/{files[n]}')
    data1 = np.load(f'{filepath}/{files[n+1]}')

    ## Calculate bulk velocity
    ubulk0 = data0['u']
    ubulk1 = data1['u']
    # y
    ubulk0 = np.trapz(ubulk0, x=y, axis=1) / (y[-1] - y[0])
    ubulk1 = np.trapz(ubulk1, x=y, axis=1) / (y[-1] - y[0])
    # z
    ubulk0 = np.trapz(ubulk0, x=z, axis=0) / (z[-1] - z[0])
    ubulk1 = np.trapz(ubulk1, x=z, axis=0) / (z[-1] - z[0])

    ## Get dt
    t0     = data0['t']
    t1     = data1['t']
    dt     = t1-t0
    if n==0: tbegin = 1*t0 # for terminal output

    ## Add to average distance
    x_avg += dt/2 * (ubulk0+ubulk1)

    ## Check if we traveled beyond #nft
    if x_avg/dim[0] > nft: break
tfinal = 1*t1 # for terminal output

print(f"nfiles     : {n}")
print(f"delta time : {(tfinal-tbegin):.3f}")
