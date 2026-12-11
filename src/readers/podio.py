import numpy as np
import json
import datetime
import subprocess
import os
import glob

POD_GRID_HDR = np.dtype([("magic", "S8"), ("version", "<i4"), ("ny", "<i4"), ("nz", "<i4"),
                         ("reserved", "<i4"), ("Ly", "<f8"), ("Lz", "<f8")])   # 40 bytes

POD_MODES_HDR = np.dtype([("magic", "S8"), ("version", "<i4"), ("ny", "<i4"), ("nz", "<i4"), ("r", "<i4")])  # 24 bytes

POD_COEF_HDR = np.dtype([("magic", "S8"), ("version", "<i4"), ("r", "<i4"),
                         ("fileIndex", "<i8"), ("recordsPerFile", "<i8")])          # 32 bytes

def write_pod_grid(fn, y, z, W):
	Ly = y.max() - y.min()
	h = np.zeros(1, POD_GRID_HDR)
	h[0] = (b"PODGRID", 1, len(y), len(z), 0, Ly, W.sum() / Ly)
	with open(fn, "wb") as f:
		h.tofile(f)
		np.asarray(y, "<f8").tofile(f)
		np.asarray(z, "<f8").tofile(f)
		np.asarray(W, "<f8").tofile(f)                  # (ny, nz), C order: z fastest

def read_pod_grid(fn):
	with open(fn, "rb") as f:
		h = np.fromfile(f, POD_GRID_HDR, 1)[0]
		if h["magic"] != b"PODGRID" or h["version"] != 1:
			raise ValueError(f"{fn}: not a v1 pod grid file")
		ny, nz = int(h["ny"]), int(h["nz"])
		y = np.fromfile(f, "<f8", ny); z = np.fromfile(f, "<f8", nz)
		W = np.fromfile(f, "<f8", ny*nz).reshape(ny, nz)
	if W.size != ny*nz:
		raise ValueError(f"{fn}: truncated")
	return dict(ny=ny, nz=nz, Ly=float(h["Ly"]), Lz=float(h["Lz"]), y=y, z=z, W=W)

def write_pod_modes(fn, lam, Ym, psi):
	"""lam (r), Ym (3,ny,nz), psi (r,3,ny,nz)"""
	r, _, ny, nz = psi.shape
	h = np.zeros(1, POD_MODES_HDR); h[0] = (b"PODMODES", 1, ny, nz, r)
	with open(fn, "wb") as f:
		h.tofile(f)
		np.asarray(lam, "<f8").tofile(f)
		np.ascontiguousarray(Ym.reshape(3, ny, nz), "<f8").tofile(f)
		np.ascontiguousarray(psi, "<f8").tofile(f)

def read_pod_modes(fn, mmap=True):
	h = np.fromfile(fn, POD_MODES_HDR, 1)[0]
	if h["magic"] != b"PODMODES" or h["version"] != 1:
		raise ValueError(f"{fn}: not a v1 pod modes file")
	ny, nz, r = int(h["ny"]), int(h["nz"]), int(h["r"])
	o   = POD_MODES_HDR.itemsize
	lam = np.fromfile(fn, "<f8", r, offset=o);                          o += 8*r
	Ym  = np.fromfile(fn, "<f8", 3*ny*nz, offset=o).reshape(3, ny, nz); o += 8*3*ny*nz
	psi = (np.memmap(fn, "<f8", "r", offset=o, shape=(r, 3, ny, nz)) if mmap
	       else np.fromfile(fn, "<f8", r*3*ny*nz, offset=o).reshape(r, 3, ny, nz))
	return dict(ny=ny, nz=nz, r=r, lam=lam, mean=Ym, psi=psi)

def write_pod_info(fn, **info):
	try:    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
	except Exception: sha = None
	info.update(date=datetime.datetime.now().isoformat(timespec="seconds"), git=sha, format_version=1)
	with open(fn, "w") as f:
		json.dump({k: (v.item() if hasattr(v, "item") else v) for k, v in info.items()}, f, indent=2)

def _coef_rec(r):
	return np.dtype([("t", "<f8"), ("step", "<i8"), ("a", "<f4", (r,))])

class PodCoeffWriter:
	"""append (t, step, a) records; starts {prefix}_NNNN.bin every records_per_file records"""
	def __init__(self, path, prefix, r, records_per_file=2**20):
		self.path, self.prefix, self.r, self.rpf = path, prefix, r, records_per_file
		self.rec, self.k, self.n, self.f = _coef_rec(r), -1, records_per_file, None
	def _next(self):
		if self.f: self.f.close()
		self.k += 1; self.n = 0
		self.f = open(os.path.join(self.path, f"{self.prefix}_{self.k:04d}.bin"), "wb")
		h = np.zeros(1, POD_COEF_HDR); h[0] = (b"PODCOEF", 1, self.r, self.k, self.rpf)
		h.tofile(self.f)
	def write(self, t, step, a):
		recs = np.empty(len(t), self.rec)
		recs["t"], recs["step"], recs["a"] = t, step, a
		i = 0
		while i < len(recs):
			if self.n == self.rpf: self._next()
			m = min(self.rpf - self.n, len(recs) - i)
			recs[i:i+m].tofile(self.f); self.n += m; i += m
	def close(self):
		if self.f: self.f.close(); self.f = None
	def __enter__(self): return self
	def __exit__(self, *e): self.close()

def read_pod_coeffs(path, prefix, tmin=-np.inf, tmax=np.inf):
	"""(t, step, a) of all records in [tmin, tmax]; a is (nt, r) float32"""
	ts, ss, As = [], [], []
	for fn in sorted(glob.glob(os.path.join(path, f"{prefix}_*.bin"))):
		h = np.fromfile(fn, POD_COEF_HDR, 1)[0]
		if h["magic"] != b"PODCOEF" or h["version"] != 1:
			raise ValueError(f"{fn}: not a v1 pod coeffs file")
		rec = _coef_rec(int(h["r"]))
		n = (os.path.getsize(fn) - POD_COEF_HDR.itemsize) // rec.itemsize
		if n == 0: continue
		m = np.memmap(fn, rec, "r", offset=POD_COEF_HDR.itemsize, shape=(n,))
		lo = np.searchsorted(m["t"], tmin, side="left")
		hi = np.searchsorted(m["t"], tmax, side="right")
		if hi > lo:
			ts.append(m["t"][lo:hi]); ss.append(m["step"][lo:hi]); As.append(m["a"][lo:hi])
	if not ts:
		raise ValueError(f"no records in [{tmin}, {tmax}] for {os.path.join(path, prefix)}_*.bin")
	return np.concatenate(ts), np.concatenate(ss), np.concatenate(As)
