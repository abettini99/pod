#!/usr/bin/env python3
"""
nekRSreader.py - reader for the binary plane output of planeBin.udf

File format: planes_format.pdf (version 1). Files in a run directory:
  planes.grid        grid: element numbers, node coordinates y, z, weights w
  planes_NNNN.bin    data: records t, step, u, v, w at the plane nodes

Usage as a module:

  import nekRS as reader
  g = reader.read_grid("run")                        # dict: gid, y, z, w (nElem, nq, nq), ...
  d = reader.read("run", tmin=100, tmax=110, every=5)
  d["t"], d["u"], d["W"]                             # u: (nt, nElem, nq, nq), weights W, element-wise
  s = reader.read("run", every=5, view="structured") # u: (nt, ny, nz), weights s["W"]

  for t, step, vel in reader.iter_records("run", chunk=2000):   # vel: (n, 3, nElem, nq, nq)
	  ...                                                       # memory-friendly passes

Element-wise view: as stored, nodes on element edges appear once per element
(identical values); each copy carries its element's weight, so a plane
integral is the plain sum  sum(w * f)  over all stored nodes.

Structured view: the unique tensor grid (ny = nElemY*N + 1 in y, nz = nElemZ*N
in z, periodic in z). Weights of shared nodes are summed (W), so again
integral = sum(W * f). (In both views the weights are "W", the
spanwise velocity is "w".)

Records are taken in file-index order. A record whose time is not larger
than the last accepted one (overlap after a restart) is dropped, as is an
incomplete record at the end of a file.

Command line:  python3 nekRS.py [run_dir]   prints a summary and checks
"""
import glob
import os
import sys

import numpy as np
import scipy as sp

from bisect import bisect_left, bisect_right
from concurrent.futures import ThreadPoolExecutor
import matplotlib.pyplot as plt
import functools

# ---------------------------------------------------------------- file layout

# binary headers at the start of planes.grid and of each planes_NNNN.bin
GRID_HDR = np.dtype([("magic", "S8"), ("version", "<i4"), ("nPlanes", "<i4"), ("nElem", "<i4"),
					 ("nq", "<i4"), ("nNode", "<i4"), ("reserved", "<i4")])
DATA_HDR = np.dtype([("magic", "S8"), ("version", "<i4"), ("nPlanes", "<i4"), ("nElem", "<i4"),
					 ("nq", "<i4"), ("nField", "<i4"), ("bytesPerValue", "<i4"),
					 ("recordBytes", "<i8"), ("fileIndex", "<i8"), ("reserved", "<i8", (2,))])
# position of each velocity component along the nField axis of a record
FIELDS = {"u": 0, "v": 1, "w": 2}

# ---------------------------------------------------------------- grid

def read_grid(path="."):
	"""planes.grid -> dict(xPlane, gid, y, z, w) with y, z, w of shape (nElem, nq, nq) ([k][j])"""
	fn = os.path.join(path, "planes.grid")

	with open(fn, "rb") as f:
		# header: check it is a grid file of a supported version
		h = np.fromfile(f, GRID_HDR, 1)[0]
		if h["magic"] != b"TCFGRID":
			raise ValueError(f"{fn}: not a planes.grid file")
		if h["version"] != 1:
			raise ValueError(f"{fn}: version {h['version']} not supported")

		# element entries
		# one entry per element: global id, then y, z, weights on its nq x nq nodes
		nq, nE, nP = int(h["nq"]), int(h["nElem"]), int(h["nPlanes"])
		xp = np.fromfile(f, "<f8", nP)
		el = np.dtype([("gid", "<i8"), ("y", "<f8", (nq, nq)), ("z", "<f8", (nq, nq)), ("w", "<f8", (nq, nq))])
		e = np.fromfile(f, el, nP * nE)

	if len(e) != nP * nE:
		raise ValueError(f"{fn}: truncated")

	return dict(nPlanes=nP, nElem=nE, nq=nq, xPlane=xp, gid=e["gid"], y=e["y"], z=e["z"], w=e["w"])

def plot_grid(path=".", structured=False, show_nodes=True, ax=None):
	grid = read_grid(path)
	y, z = grid["y"], grid["z"]                     # (nElem, nq, nq)
	if ax is None:
		_, ax = plt.subplots(figsize=(6, 6))

	# element edges: walk each element's outer ring of nodes
	for e in range(y.shape[0]):
		ring_y = np.concatenate([y[e, 0, :], y[e, :, -1], y[e, -1, ::-1], y[e, ::-1, 0]])
		ring_z = np.concatenate([z[e, 0, :], z[e, :, -1], z[e, -1, ::-1], z[e, ::-1, 0]])
		ax.plot(ring_z, ring_y, "k-", lw=0.8)

	# GLL nodes as stored (shared edge nodes plotted once per element)
	if show_nodes:
		ax.plot(z.ravel(), y.ravel(), ".", ms=2, color="tab:blue")

	# lines of the unique tensor grid; should pass through every node
	if structured:
		_, _, yl, zl, _ = structured_map(grid)
		Y, Z = np.meshgrid(yl, zl, indexing="ij")
		ax.plot(Z, Y, color="tab:red", lw=0.3, alpha=0.5)
		ax.plot(Z.T, Y.T, color="tab:red", lw=0.3, alpha=0.5)

	ax.set_aspect("equal")
	ax.set_xlabel("z")
	ax.set_ylabel("y")
	ax.set_title(f'{y.shape[0]} elements, nq = {y.shape[1]}')
	return ax

# ---------------------------------------------------------------- data files

def _files(path):
	# data files in file-index order (zero-padded names sort correctly)
	files = sorted(glob.glob(os.path.join(path, "planes_*.bin")))
	if not files:
		raise FileNotFoundError(f"no planes_*.bin in {path}")

	return files

def _open(fn, g):
	"""memmap of the complete records of one data file"""
	# header: check type, consistency with the grid, and float32 storage
	h = np.fromfile(fn, DATA_HDR, 1)[0]
	if h["magic"] != b"TCFPLANE":
		raise ValueError(f"{fn}: not a planes data file")
	if (h["version"], h["nPlanes"], h["nElem"], h["nq"]) != (1, g["nPlanes"], g["nElem"], g["nq"]):
		raise ValueError(f"{fn}: header does not match planes.grid")
	if h["bytesPerValue"] != 4:
		raise ValueError(f"{fn}: only float32 data supported")
	
	# one record: time, step, velocity (nPlanes, nField, nElem, nq, nq)
	rec = np.dtype([("t", "<f8"), ("step", "<i8"),
					("vel", "<f4", (int(h["nPlanes"]), int(h["nField"]), g["nElem"], g["nq"], g["nq"]))])
	if rec.itemsize != h["recordBytes"]:
		raise ValueError(f"{fn}: record size {h['recordBytes']} != {rec.itemsize}")
	# number of complete records; a partly written last record is ignored
	n = (os.path.getsize(fn) - DATA_HDR.itemsize) // rec.itemsize
	if n <= 0:
		return None
	
	return np.memmap(fn, rec, "r", offset=DATA_HDR.itemsize, shape=(n,))

def index(path=".", tmin=-np.inf, tmax=np.inf, every=1):
	"""list of (memmap, record indices) of the accepted records, in time order"""
	g = read_grid(path)
	# tlast: last accepted time so far; k: position in the every-th count across files
	out, tlast, k = [], -np.inf, 0

	for fn in _files(path):
		m = _open(fn, g)
		if m is None:
			continue
		t = m["t"]                                   # lazy view, nothing read yet
		n = len(t)
		if n == 0:
			continue

		# times increase within a file, so the kept records form one block [lo, hi)
		lo = max(bisect_right(t, tlast), bisect_left(t, tmin))
		hi = bisect_right(t, tmax)
		sel = np.arange(lo, max(lo, hi))

		# every-th accepted record, continuing the count from the previous file
		take = sel[(np.arange(len(sel)) + k) % every == 0]
		k = (k + len(sel)) % every
		if len(take):
			out.append((m, take))

		# records of later files at or before this time are restart overlap
		tlast = max(tlast, float(t[n - 1]))

	return g, out

def time_range(path=".", tmin=-np.inf, tmax=np.inf, every=1):
	"""(t_first, t_last, n) of the accepted records, without reading velocity data"""
	_, idx = index(path, tmin, tmax, every)
	if not idx:
		raise ValueError(f"no records in [{tmin}, {tmax}] in {path}")
	t_first = float(idx[0][0]["t"][idx[0][1][0]])
	t_last  = float(idx[-1][0]["t"][idx[-1][1][-1]])
	return t_first, t_last, sum(len(k) for _, k in idx)

def iter_records(path=".", tmin=-np.inf, tmax=np.inf, every=1, chunk=1000):
	"""yields (t, step, vel) in chunks; vel: (n, nField, nElem, nq, nq) for plane 0, float32"""
	_, idx = index(path, tmin, tmax, every)
	for m, take in idx:
		# read at most `chunk` records at a time to bound memory use
		for i in range(0, len(take), chunk):
			r = m[take[i:i + chunk]]
			yield np.asarray(r["t"]), np.asarray(r["step"]), np.asarray(r["vel"][:, 0])

# ---------------------------------------------------------------- structured view

def structured_map(g):
	"""(iy, iz) of every stored node (nElem, nq, nq) on the unique tensor grid, the unique
	coordinates y (ny), z (nz) and the assembled weights W (ny, nz)."""
	y, z, w = g["y"], g["z"], g["w"]

	# domain size: height from the coordinates, span from total area / height
	Ly = y.max() - y.min()
	Lz = w.sum() / Ly                                   # plane area / height

	def levels(c, L):
		# unique coordinate values, merging ones closer than a relative tolerance
		u = np.unique(np.round(c.ravel() / L, 9)) * L
		keepu = np.r_[True, np.diff(u) > 1e-7 * L]
		return u[keepu]

	yl, zl = levels(y, Ly), levels(z, Lz)

	# grid index of each node: nearest level
	iy = np.abs(y[..., None] - yl).argmin(-1)
	iz = np.abs(z[..., None] - zl).argmin(-1)

	# assembled weights: shared nodes get the sum of their elements' weights
	W = np.zeros((len(yl), len(zl)))
	np.add.at(W, (iy, iz), w)
	return iy, iz, yl, zl, W

def build_scatter(iy, iz, ny, nz):
	# sparse (ny*nz, nElem*nq*nq) matrix: grid node = mean of the stored nodes mapped to it
	# float32 weights so float32 data stays float32 through the matmul
	flat = (iy * nz + iz).ravel()
	M, N = flat.size, ny * nz
	cnt = np.bincount(flat, minlength=N)
	P = sp.sparse.csr_matrix((1.0 / cnt[flat], (flat, np.arange(M))), shape=(N, M), dtype=np.float32)

	return P

def to_structured(a, P, ny, nz):
	# element-wise (..., nElem, nq, nq) -> structured (..., ny, nz) with one sparse matmul
	lead = a.shape[:-3]
	A = a.reshape(-1, P.shape[1])          # (L, M)
	s = (P @ A.T).T                        # (L, N)

	return s.reshape(lead + (ny, nz))

@functools.lru_cache(maxsize=None)
def _structured_setup(path):
	# grid -> structured map and scatter matrix; computed once per run directory
	g = read_grid(path)
	iy, iz, yl, zl, W = structured_map(g)
	P = build_scatter(iy, iz, len(yl), len(zl))
	return yl, zl, W, P

# ---------------------------------------------------------------- loading

def read(path=".", tmin=-np.inf, tmax=np.inf, every=1, fields="uvw", view="element", workers=1, chunk=64):
	"""load the selected records into memory.
	view="element":    u, v, w (nt, nElem, nq, nq), y, z, weights W (nElem, nq, nq)
	view="structured": u, v, w (nt, ny, nz), y (ny), z (nz), W (ny, nz)"""
	g, idx = index(path, tmin, tmax, every)

	# allocate outputs; file j fills rows starts[j]:starts[j+1]
	starts = np.concatenate(([0], np.cumsum([len(t) for _, t in idx]))).astype(int)
	nt = int(starts[-1])
	shape = (nt, g["nElem"], g["nq"], g["nq"])
	out = dict(t=np.empty(nt), step=np.empty(nt, np.int64), grid=g)
	arrs = {c: np.empty(shape, np.float32) for c in fields}

	# split every file into chunks of records so all workers stay busy
	tasks = [(j, a, min(a + chunk, len(take)))
			 for j, (_, take) in enumerate(idx)
			 for a in range(0, len(take), chunk)]

	def load(task):
		# copy records a:b of file j's selection into their rows (plane 0 only)
		j, a, b = task
		m, take = idx[j]
		i0, i1 = starts[j] + a, starts[j] + b
		# take is start, start+every, ...: a slice gives a lazy view, read on assignment
		sl = slice(take[a], take[b - 1] + 1, every)
		out["t"][i0:i1] = m["t"][sl]
		out["step"][i0:i1] = m["step"][sl]
		vel = m["vel"]
		for c in fields:
			# reads only this component, straight into the output
			arrs[c][i0:i1] = vel[sl, 0, FIELDS[c]]

	# chunks write disjoint rows, so they can be read in parallel threads
	with ThreadPoolExecutor(workers) as ex:
		list(ex.map(load, tasks))

	if view == "element":
		# as stored: duplicated edge nodes, element weights
		out.update(arrs)
		out.update(y=g["y"], z=g["z"], W=g["w"])
	elif view == "structured":
		# map onto the unique tensor grid, averaging duplicated nodes
		yl, zl, W, P = _structured_setup(os.path.abspath(path))
		for c in fields:
			out[c] = to_structured(arrs[c], P, len(yl), len(zl))
			del arrs[c]                                 # free the element-wise copy early
		out.update(y=yl, z=zl, W=W)
	else:
		raise ValueError("view must be 'element' or 'structured'")

	return out

# ---------------------------------------------------------------- command line

def _summary(path):
	# grid size and total plane area
	g = read_grid(path)
	print(f"grid: plane x = {g['xPlane']}, {g['nElem']} elements x {g['nq']}x{g['nq']} nodes, "
		  f"sum(w) = {g['w'].sum():.10g}")

	# record count and time range of each file
	for fn in _files(path):
		m = _open(fn, g)
		n = 0 if m is None else len(m)
		tr = "" if m is None else f", t = [{m['t'][0]:.6g}, {m['t'][-1]:.6g}]"
		print(f"  {os.path.basename(fn)}: {n} records{tr}")

	# records left after dropping restart overlap
	g, idx = index(path)
	t = np.concatenate([np.asarray(m["t"][k]) for m, k in idx])
	print(f"accepted: {len(t)} records, t = [{t[0]:.6g}, {t[-1]:.6g}], "
		  f"dt mean {np.diff(t).mean() if len(t) > 1 else 0:.4g}")

	# checks on the last record: duplicates equal, plane-mean u
	m, k = idx[-1]
	vel = np.asarray(m["vel"][k[-1], 0])
	iy, iz, yl, zl, W = structured_map(g)
	flat = (iy * len(zl) + iz).ravel()
	for c, q in FIELDS.items():
		# spread between copies of the same grid node; should be ~0
		a = vel[q].ravel()
		mx = np.zeros(len(yl) * len(zl)) - np.inf
		mn = np.zeros(len(yl) * len(zl)) + np.inf
		np.maximum.at(mx, flat, a)
		np.minimum.at(mn, flat, a)
		print(f"  {c}: plane mean {np.sum(g['w'] * vel[q]) / g['w'].sum():.6g}, "
			  f"max difference between duplicates {np.max(mx - mn):.3g}")

	print(f"structured grid: {len(yl)} x {len(zl)}, sum(W) = {W.sum():.10g}")

if __name__ == "__main__":
	_summary(sys.argv[1] if len(sys.argv) > 1 else ".")
