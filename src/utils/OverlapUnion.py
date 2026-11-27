#!/usr/bin/env python

## -UTIL FILE-
## 2024-06-19
## Andrea Bettini
## ================================================================
## Utility File for Overlap and Union functions 
## Given two functions, calculates the overlap points or the union
## points between two functions. 
## ================================================================

## Library imports
import numpy as np

## Functions
def ipOverlap(a,b):
    # inputs:       a (1d array)
    #               b (1d array)
    # outputs:      c (1d array)
    # requirements: a.shape = b.shape
    #
    # returns the integration points for the overlap area of two arrays. In this case,
    # for two arrays with positive and negative values, here is what it returns:
    # a - positive, b - positive :  min(a,b)   for all (a,b)
    # a - negative, b - positive :  0          for all (a,b)
    # a - positive, b - negative :  0          for all (a,b)
    # a - negative, b - negative : -max(a,b)   for all (a,b)

    if a.shape != b.shape:

        raise Exception(f'a.shape must match b.shape : a.shape={a.shape}, b.shape={b.shape}')

    else:

        # Setup parameters
        c      = np.zeros(a.shape)
        zeros  = 1.*c

        # Get overlap
        c[(a>0)  &  (b>0)] +=   np.minimum( np.maximum(a,zeros), np.maximum(b,zeros) ) [(a>0)  &  (b>0)]
        c[(a<=0) & (b>=0)] +=   0
        c[(a>=0) & (b<=0)] +=   0
        c[(a<0)  &  (b<0)] += - np.maximum( np.minimum(a,zeros), np.minimum(b,zeros) ) [(a<0)  &  (b<0)]

        # end
        return c

def ipUnion(a,b):
    # inputs:       a (1d array)
    #               b (1d array)
    # outputs:      c (1d array)
    # requirements: a.shape = b.shape
    # 
    # returns the integration points for the union area of two arrays. In this case,
    # for two arrays with positive and negative values, here is what it returns:
    # a - positive, b - positive :  max(a,b)  for all (a,b)
    # a - negative, b - positive :  b - a     for all (a,b)
    # a - positive, b - negative :  a - b     for all (a,b)
    # a - negative, b - negative : -min(a,b)  for all (a,b)

    if a.shape != b.shape:

        raise Exception(f'a.shape must match b.shape : a.shape={a.shape}, b.shape={b.shape}')

    else:

        # Setup parameters
        c      = np.zeros(a.shape)
        zeros  = 1.*c

        # Get union
        c[(a>0)  &  (b>0)] +=   np.maximum( np.maximum(a,zeros), np.maximum(b,zeros) ) [(a>0)  &  (b>0)]
        c[(a<=0) & (b>=0)] += ( np.maximum(b,zeros) - np.minimum(a,zeros) )            [(a<=0) & (b>=0)]
        c[(a>=0) & (b<=0)] += ( np.maximum(a,zeros) - np.minimum(b,zeros) )            [(a>=0) & (b<=0)]
        c[(a<0)  &  (b<0)] += - np.minimum( np.minimum(a,zeros), np.minimum(b,zeros) ) [(a<0)  &  (b<0)]

        # end
        return c

