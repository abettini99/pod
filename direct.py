#!/usr/bin/env python

## -MAIN FILE-
## 2026-12-09
## Andrea Bettini
## ================================================================ 
## Direct POD
## Takes raw data made by solver, turns it into modes, sorted by
## energy content. Initially based on the tutorial of Julien Weiss
## and then rewritten into the format given by S. Volkwein.
##
## References:
## A Tutorial on the Proper Orthogonal Decomposition - Julien Weiss
## Proper Orthogonal Decomposition: Theory and Reduced-Order
## Modelling - S. Volkwein
##
## Inputs:
## casepath   - filepath to find case data. 
## exportpath - filepath to where the modes is exported to.
##
## ================================================================

## Library imports
import argparse
import numpy as np
import scipy as sp
import os as os
import time

import src.readers.nekRS as reader
import src.readers.podio as output

## ------ ##
## PARSER ##
## ------ ##
parser = argparse.ArgumentParser(description = "Calculate POD modes", epilog = "Made by Andrea Bettini")

parser.add_argument("casepath",   help = "filepath for case data", type = str)
parser.add_argument("exportpath", help = "filepath for exported data", type = str)
parser.add_argument("--every",    help = "ratio of data to use for modes", type = int, default = 1)
parser.add_argument("--keigs",    help = "number of non-mean eigenmodes to find", type = int, default = 1000)
parser.add_argument("--tmax",     help = "last time to include", type = float, default = np.inf)

args = parser.parse_args()

## ---------------- ##
## HARDCODED VALUES ## 
## ---------------- ##
deltaT     = 10
eps        = 1e-10
tol        = 1e-10
records_per_file = 2**20

## ------------------------ ##
## GET DATA SET INFORMATION ##
## ------------------------ ##
tmin, tmax, _ = reader.time_range(args.casepath, every=args.every)
tmax       = min(tmax, args.tmax)
nintervals = int( np.ceil((tmax - tmin)/deltaT) )

## ------------ ##
## GET GEOMETRY ##
## ------------ ##
data = reader.read(args.casepath, tmin=tmin-eps, tmax=tmin+eps, view="structured", workers=1)
y  = data["y"]
z  = data["z"]
W  = data["W"]
ny = data["u"].shape[1]
nz = data["u"].shape[2]

## -------------- ##
## CALCULATE MEAN ##
## -------------- ##
Ym = np.zeros((3, ny, nz))
t_last  = None
t_first = None
for n in range(nintervals):

	t0 =     tmin +  n   *deltaT - eps              if t_last is None else t_last - eps
	t1 = min(tmin + (n+1)*deltaT + eps, tmax + eps)

	# --------- #
	# Read Data # 
	# --------- #
	TIME0 = time.perf_counter()
	data   = reader.read(args.casepath, tmin=t0, tmax=t1, view="structured", every=args.every, workers=1)
	t_last = data["t"][-1]
	if n==0: t_first = data["t"][0]
	TIME1 = time.perf_counter()

	# -------------- #
	# Calculate Mean #
	# -------------- #
	# data["u"] -> shape( nTimeSteps, ny, nz )
	TIME2 = time.perf_counter()
	Ym[0] += np.trapezoid(data["u"], data["t"], axis=0)
	Ym[1] += np.trapezoid(data["v"], data["t"], axis=0)
	Ym[2] += np.trapezoid(data["w"], data["t"], axis=0)
	TIME3 = time.perf_counter()

	nbytes = sum(data[c].nbytes for c in "uvw")
	print(f'[MEAN ]: T = [{t0:.5f}, {t_last:.5f}], nSnapshots = {data["t"].shape[0]}')
	print(f'[MEAN ]:     read: {TIME1-TIME0:.1f} s, {nbytes / (TIME1-TIME0) / 1e9:.2f} GB/s')
	print(f'[MEAN ]:     mean: {TIME3-TIME2:.1f} s')
Ym /= t_last-t_first
Ym = Ym.ravel()

## ------------------------------ ##
## CONSTRUCT K = W^.5 Y D YT W^.5 ##
## ------------------------------ ##
# Construct W^1/2 Y D YT W^1/2 via memory efficient approach
# Turns out, the matrix can be built incrementally. Y YT is simply the sum of the outer product of the columns of Y
# with themselves. 
# If we consider W^1/2 Y D^1/2 == bY, then we have a problem of type(bY bYT) == type(Y YT), valid if W and D are
# diagonal matrices.
# This is quite nice because you can build a chunk of the sum at a time, which is what we do below. We construct
# chunks of the sum at a time. 
W12 = np.stack([W**0.5]*3).ravel()
K   = np.zeros((3*ny*nz, 3*ny*nz), order="F")
t_last = None
for n in range(nintervals):

	t0 =     tmin +  n   *deltaT - eps              if t_last is None else t_last - eps
	t1 = min(tmin + (n+1)*deltaT + eps, tmax + eps)

	# --------- #
	# Read Data # 
	# --------- #
	TIME0 = time.perf_counter()
	data   = reader.read(args.casepath, tmin=t0, tmax=t1, view="structured", every=args.every, workers=1)
	t_last = data["t"][-1]
	TIME1 = time.perf_counter()

	# Trapezoidal rule for time integration
	TIME2 = time.perf_counter()
	t       = data["t"]
	dt      = np.diff(t)
	D       = np.zeros(t.shape)
	D[1:]  += dt/2
	D[:-1] += dt/2
	TIME3 = time.perf_counter()

	# ---------- #
	# Generate K #
	# ---------- #
	# Y:
	# rows - space
	# cols - time
	# YT:
	# rows - time
	# cols - space
	# what you see below is: bYT = np.sqrt(D)[:,None] * (Y-Ym) * W12[None,:]
	TIME4 = time.perf_counter()
	bYT  = np.stack([data["u"], data["v"], data["w"]], axis=1, dtype=np.float64).reshape(len(data["t"]),-1)   # (N, 3*ny*nz)
	bYT -= Ym
	bYT *= W12[None,:]
	bYT *= np.sqrt(D)[:,None]

	K = sp.linalg.blas.dsyrk(1.0, bYT.T, beta=1.0, c=K, trans=0, lower=0, overwrite_c=1) # K += bY @ bYT
	
	TIME5 = time.perf_counter()
	
	nbytes = sum(data[c].nbytes for c in "uvw")
	print(f'[COVAR]: T = [{t0:.5f}, {t_last:.5f}], nSnapshots = {t.shape[0]}')
	print(f'[COVAR]:     read:   {TIME1-TIME0:.1f} s, {nbytes / (TIME1-TIME0) / 1e9:.2f} GB/s')
	print(f'[COVAR]:     time:   {TIME3-TIME2:.1f} s')
	print(f'[COVAR]:     matrix: {TIME5-TIME4:.1f} s')
K /= t_last-t_first

## --------------- ##
## GET EIGENVALUES ##
## --------------- ##
n = K.shape[0]; r = args.keigs
count = 0
t_start = time.perf_counter()
print(f"[EIGS ]: matvecs |  elapsed  | ratio        ")
print(f"[EIGS ]: ------- | --------- | -------------")
def matvec(x):
	global count
	count += 1
	el = time.perf_counter() - t_start
	print(f"[EIGS ]: {count:7d} | {el:7.1f} s | {el/count:.2f} s/matvec", flush=True)
	return sp.linalg.blas.dsymv(1.0, K, np.ravel(x), lower=0) # K @ x 

Kop       = sp.sparse.linalg.LinearOperator((n, n), matvec=matvec, dtype=K.dtype)
lam, bPsi = sp.sparse.linalg.eigsh(Kop, k=r, which="LA", tol=tol)
idx       = np.argsort(lam)[::-1]                      # largest first
lam, bPsi = lam[idx], bPsi[:, idx]
psi       = bPsi / W12[:, None]                        # physical modes (guard W12==0)
psi       = psi.reshape(3, ny, nz, r)                  # u,v,w mode shapes

## ----------------------- ##
## POST-PROCESSING ROUTINE ##
## ----------------------- ##
d = args.exportpath
os.makedirs(d, exist_ok=True)
output.write_pod_grid (os.path.join(d, "pod.grid"),  y, z, W)
output.write_pod_modes(os.path.join(d, "pod.modes"), lam, Ym, np.moveaxis(psi, -1, 0))
output.write_pod_info (os.path.join(d, "pod.json"),  
                       casepath=os.path.abspath(args.casepath),
                       t_first=t_first, 
                       t_last=t_last, 
                       every=args.every, 
                       deltaT=deltaT,
                       energy=np.trace(K), 
                       r=r, 
                       tol=tol,
                       matvecs=count)

# Write coefficients
with output.PodCoeffWriter(d, "pod.coeffs", r, records_per_file) as cw:
	t_last = None
	for n in range(nintervals):

		t0 =     tmin                - eps              if t_last is None else t_last + eps # Skip boundary using +eps after first interval
		t1 = min(tmin + (n+1)*deltaT + eps, tmax + eps)

		# --------- #
		# Read Data # 
		# --------- #
		TIME0 = time.perf_counter()
		data   = reader.read(args.casepath, tmin=t0, tmax=t1, view="structured", every=args.every, workers=1)
		if len(data["t"]) == 0: continue
		t_last = data["t"][-1]
		TIME1 = time.perf_counter()

		# -------------------- #
		# Compute Coefficients #
		# -------------------- #
		TIME2 = time.perf_counter()
		tYT  = np.stack([data["u"], data["v"], data["w"]], axis=1, dtype=np.float64).reshape(len(data["t"]),-1)   # (N, 3*ny*nz)
		tYT -= Ym
		tYT *= W12[None,:]

		coeffs = tYT @ bPsi # (Y-Ym)T W psi = (Y-Ym)T W^1/2  W^1/2 psi = tYT bPsi
		TIME3 = time.perf_counter()
	
		# ------------- #
		# Write to file #
		# ------------- #
		TIME4 = time.perf_counter()
		cw.write(data["t"], data["step"], coeffs.astype(np.float32))
		TIME5 = time.perf_counter()
		
		nbytes = sum(data[c].nbytes for c in "uvw")
		print(f'[WRITE]: T = [{t0:.5f}, {t_last:.5f}], nSnapshots = {data["t"].shape[0]}')
		print(f'[WRITE]:     read:   {TIME1-TIME0:.1f} s, {nbytes / (TIME1-TIME0) / 1e9:.2f} GB/s')
		print(f'[WRITE]:     coeffs: {TIME3-TIME2:.1f} s')
		print(f'[WRITE]:     write:  {TIME5-TIME4:.1f} s')

