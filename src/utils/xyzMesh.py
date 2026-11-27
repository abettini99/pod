#!/usr/bin/env python


## -UTIL FILE-
## 2024-03-01
## Andrea Bettini
## ================================================================
## Utility File for .xyz files
## Read in xyz files and create internal object.
## 
## Inputs:
## filepath - filepath of the .xyz file
## ================================================================

## Library imports
import numpy as np

## Class
class xyzMesh():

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

            # Store x
            self.x = file.readline()
            self.x = self.x.split(" ")[:-1] # Last element is a newline (\n)
            self.x = np.asarray(self.x, dtype=float)
            self.x = self.x.reshape(self.kmax,self.jmax,self.imax)

            # Store y
            self.y = file.readline()
            self.y = self.y.split(" ")[:-1]
            self.y = np.asarray(self.y, dtype=float)
            self.y = self.y.reshape(self.kmax,self.jmax,self.imax)

            # Store z
            self.z = file.readline()
            self.z = self.z.split(" ")[:-1]
            self.z = np.asarray(self.z, dtype=float)
            self.z = self.z.reshape(self.kmax,self.jmax,self.imax)

    def get_x(self, oneD=True):
        ## oneD - whether the 3D array is read in or not (default true)

        ## Returns x
        if oneD:
            return self.x[0,0,:]
        else:
            return self.x
    
    def get_y(self, oneD=True):
        ## oneD - whether the 3D array is read in or not (default true)
        
        ## Returns y
        if oneD:
            return self.y[0,:,0]
        else:
            return self.y

    def get_z(self, oneD=True):
        ## oneD - whether the 3D array is read in or not (default true)
        
        ## Returns z
        if oneD:
            return self.z[:,0,0]
        else:
            return self.z

## Test environment
if __name__ == "__main__": 

    filepath = "/home/andreabettini/documents/decomposition/exports/tau180/modes/mesh.xyz"

    mesh = read_xyzMesh(filepath)

    x = mesh.get_x()
    y = mesh.get_y()
    z = mesh.get_z()

    print(x)
    print(y)
    print(z)
