#!/usr/bin/env python

## -FILTER FILE-
## 2023-11-24
## Andrea Bettini
## ================================================================ 
## CHA Filter File
## Takes the generated dt files and filters it into a data format
## that is easier to handle in python. Nothing too extraordinary.
## ================================================================ 

## Library imports
import numpy as np
import scipy as sp
import pandas as pd
import os
import argparse

#### ====== ####
#### Parser ####
#### ====== ####
parser     = argparse.ArgumentParser(description = "Process raw data from TCF simulation into usable data", epilog = "Made by Andrea Bettini")

# Adding the arguments to the parser
parser.add_argument("filepath", help = "path of file to filter (file in pathfile inclusive)", type = str, default = None)

# Parse arguments
args = parser.parse_args()

#### ========= ####
#### Read data ####
#### ========= ####
## specifications
## TODO fix this
k_max = 128
j_max = 128

## read file into pandas dataframe
df          = pd.read_csv(f"{args.filepath}", 
                          header=None, 
                          names=['y','z','u','v','w'], # disable if using nekRS module
                          sep=r'\s+')

## Get filtered data
t = df['y'][0]
x = np.zeros((k_max,j_max))
y = df['y'].iloc[1:].to_numpy().reshape(k_max,j_max).astype('float64') # either a NaN or a #
z = df['z'].iloc[1:].to_numpy().reshape(k_max,j_max).astype('float64')
u = df['u'].iloc[1:].to_numpy().reshape(k_max,j_max).astype('float64')
v = df['v'].iloc[1:].to_numpy().reshape(k_max,j_max).astype('float64')
w = df['w'].iloc[1:].to_numpy().reshape(k_max,j_max).astype('float64')

## Get file name
names      = args.filepath.split("/")
Retau      = [name.split("tau")[1] for name in names if "tau" in name][0]
filenumber = [name.split("dt")[1] for name in names if "dt" in name][0] 
filenumber = int(filenumber) - 1
filenumber = f"{filenumber:>07}" # necessary as we remove the very first file: contains only comments
                                 # therefore, we correct things here. // TODO clean this up, maybe do
                                 # this step in the bash file?

#### ================ ####
#### Saving procedure ####
#### ================ ####
## Folder exists because it is made in the bash script.
np.savez(f"./procdata/tau{Retau}/pdata{filenumber}", u=u, v=v, w=w, t=t) # disable if using nekRS module
if not os.path.exists(f"./procdata/tau{Retau}/meshdata.npz"):
    np.savez(f"./procdata/tau{Retau}/meshdata",      x=x, y=y, z=z)
    print(f"Finished saving ./procdata/tau{Retau}/meshdata.npz")

print(f"Finished saving ./procdata/tau{Retau}/pdata{filenumber}.npz")
