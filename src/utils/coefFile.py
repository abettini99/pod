#!/usr/bin/env python

## -UTIL FILE-
## 2024-03-04
## Andrea Bettini
## ================================================================
## Utility File for .dat coefficient files
## Read dat files and create internal object. Steps through the
## file and does NOT make an internal object with all the values it
## reads through
## 
## Inputs:
## filepath - filepath of the .dat coefficient file
## ================================================================

## Library imports
import numpy as np

## Class
class coefFile():

    def __init__(self, filepath, skiprows=3):
   
        # Read file
        self.filepath = filepath
        self.file     = open(f"{self.filepath}", "r")
        self.skiprows = skiprows

        # Skip initial rows
        for i in range(self.skiprows):
            _ = self.file.readline()
        
        # Get array dimensions
        data = self.file.readline()
        data = data.split(" ")

        self.nmodes = int(data[0])
        self.nsteps = int(data[1])

        # Setup object variables for nextValue() call
        self.coefs   = None
        self.t       = None
        self.counter = 0
            
    def __del__(self):
        self.file.close()

    def reset(self):
        self.file.close()
        self.file     = open(f"{self.filepath}", "r")
        
        # Skip initial rows + dimension row
        for i in range(self.skiprows + 1):
            _ = self.file.readline()

    def nextValue(self):

        # increment call counter
        self.counter += 1

        # Give a line if theres data to read
        if self.counter <= self.nsteps:
            data = self.file.readline()
            data = data.split(" ")[:-1] # Last element is a newline (\n)

            self.t     = float(data[0])
            self.coefs = np.asarray(data[1:], dtype=float)

            return self.t, self.coefs
        else:
            raise EOFError("Coefficient file reached last line")

## Test environment
if __name__ == "__main__": 

    filepath = "/home/andreabettini/documents/decomposition/exports/tau180/modes/ucoef.dat"

    ucoef = read_coefFile(filepath)
   
    for i in range(ucoef.nsteps):
        t, ucoefs = ucoef.nextValue()
        if i == ucoef.nsteps-1:
            print(f'last t = {t}')
