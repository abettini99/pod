#!/usr/bin/env python

## -POST FILE-
## 2024-06-18
## Andrea Bettini
## ================================================================ 
## Direct POD
## Using exported data from dataSensitivity.py, constructs plots
## that uses the Jaccard Index
##
## Inputs:
## importpath - filepath where data is imported from
## exportpath - filepath to where new data is exported to
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
import os as os
import matplotlib.pyplot as plt
plt.style.use('/home/andreabettini/llibs/mplutils/andrea.style')
import mplutils.standardplot
import mplutils.standardcontour
import re

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Postprocess POD modes", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("importpath", help = "filepath where data is imported from", type = str, default = None)
parser.add_argument("exportpath", help = "filepath to where files are saved to", type = str, default = None)
# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read Data ####
#### ========= ####
importpath = args.importpath
exportpath = args.exportpath

data = np.load(f"{importpath}/DataJaccard.npz")
J      = data['J']
nmodes = J.shape[1]
n      = data['n']

#### ========================== ####
#### Post Process Visualisation ####
#### ========================== ####
## Jaccard Index
nmodesDigits = len(str(nmodes))
filePrefix = ['a','b','c']
for var, varname in enumerate(['u', 'v', 'w']):
    fig, ax = plt.subplots(1,2, squeeze=False, figsize=(12.8,4.8))
    for mode in range(nmodes):
        # mode 0 is the mean mode
        print(f'Saving mp4 reconstruction      ... {var+1}/3 - {mode: >{nmodesDigits}}/{nmodes-1}', end='\r', flush=True)

        # clear
        for text in fig.texts:
            text.set_visible(False)
            del text
        for axe in ax.flatten():
            axe.clear()
        ax[0,0].plot(n, J[var,mode])

        ax[0,0].set_title(rf'$\mathrm{{J}}\Big({{{varname}}}_n, {{{varname}}}_{{\mathrm{{ref}}}}\Big)$', pad=10)
        ax[0,0].set_xlim(n[0],n[-1])
        ax[0,0].set_ylim(0,1)
        ax[0,0].text(n[-3],0.03, rf'$n={mode}$', fontsize=11, horizontalalignment='right')
        
        ax[0,1].set_title(rf'Data Requirement', pad=10)
        ax[0,1].set_xlim(0,nmodes-1)

        mplutils.standardplot.layout(ax)
        fig.savefig(f'{exportpath}/slices/{filePrefix[var]}{mode}.png')

    plt.close(fig)
print('')
