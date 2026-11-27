#!/usr/bin/env python


## -UTIL FILE-
## 2024-03-01
## Andrea Bettini
## ================================================================
## Utility File for .q mode files
## Read in q files and create internal object.
## 
## Inputs:
## filepath - filepath of the .q mode file
## ================================================================

## Library imports
import numpy as np

## Class
class psiFile():

    def __init__(self, filepath, skiprows=1):
   
        ## Read file
        with open(f"{filepath}", "r") as file:
            # Skip initial rows
            for i in range(skiprows):
                _ = file.readline()
            
            # Get array dimensions
            data = file.readline()
            data = data.split(" ")

            self.imax = int(data[0])
            self.jmax = int(data[1])
            self.kmax = int(data[2])

            # Get number of modes
            data = file.readline()
            data = data.split(" ")
            self.nmodes = int(data[0])

            # Get modes
            self.modes = [None]*self.nmodes
            for i in range(self.nmodes):
                data = file.readline()
                data = data.split(" ")[:-1] # Last element is a newline (\n)
                self.modes[i] = np.asarray(data, dtype=float)
            
    def __call__(self, i):
        return self.modes[i]

## Test environment
if __name__ == "__main__": 

    filepath = "/home/andreabettini/documents/decomposition/exports/tau180/modes/umode.q"

    upsi = read_modeFile(filepath)
    
    print( upsi(0).shape )
