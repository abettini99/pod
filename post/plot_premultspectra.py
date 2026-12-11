import numpy as np
import matplotlib.pyplot as plt

import src.readers.podio as output

casepath = "export"
Re_tau   = 180
K        = 300
nlev     = 10  # colour levels per panel

## --------- ##
## MODE DATA ##
## --------- ##
grid    = output.read_pod_grid (f"{casepath}/pod.grid")
modes   = output.read_pod_modes(f"{casepath}/pod.modes")
t, _, a = output.read_pod_coeffs(casepath, "pod.coeffs") # {dt, nStep, a}
y, z, W = grid["y"], grid["z"], grid["W"]

K   = min(K, modes["r"])
psi = modes["psi"][:K].astype(np.float64) # (K, 3, ny, nz)
a   = a[:, :K].astype(np.float64)         # (nt, K)

## ------------------------------ ##
## TIME-AVERAGED COEFF COVARIANCE ##
## ------------------------------ ##
dt = np.diff(t)
Dt = np.zeros_like(t)
Dt[1:]  += dt / 2
Dt[:-1] += dt / 2
T  = Dt.sum()

a -= (Dt[:, None] * a).sum(0) / T			# fluctuations only
C  = (a * Dt[:, None]).T @ a / T			# (K, K)

## ---------------------------------- ##
## SPANWISE DFT OF MODES (QUADRATURE) ##
## ---------------------------------- ##
ny   = len(y)
assert np.allclose(y, -y[::-1]), "y levels not symmetric about 0"
low  = np.where((y <= 1e-10) & (1 + y > 1e-12))[0]	# lower half, wall row excluded
mir  = ny - 1 - low					# mirrored partner in the upper half
yp   = Re_tau * (1 + y[low])
wz   = W / W.sum(1, keepdims=True)			# (ny, nz), rows sum to 1
Lz   = z[-1] - z[0]
kz   = 2 * np.pi * np.arange(1, len(z) // 2) / Lz	# kz > 0 only
Ez   = np.exp(-1j * np.outer(z, kz))			# (nz, nk)
psih = np.einsum("mcyz,yz,zk->mcyk", psi, wz, Ez, optimize=True)	# (K, 3, ny, nk)

## --------------------------------------------------- ##
## SPECTRA: E_ij(y, kz) = 2 sum_mn C_mn psih_i psih*_j ##
## --------------------------------------------------- ##
Q   = np.einsum("mn,ncyk->mcyk", C, psih.conj(), optimize=True)
sgn = np.array([[ 1, -1,  1],
		[-1,  1, -1],
		[ 1, -1,  1]])				# v-odd terms flip under y -> -y
def E(i, j):
	Ef = 2 * np.einsum("myk,myk->yk", psih[:, i], Q[:, j]).real	# (ny, nk), 2: fold +-kz
	return 0.5 * (Ef[low] + sgn[i, j] * Ef[mir])	# average the two walls

## ---- ##
## PLOT ##
## ---- ##
lz = Re_tau * 2 * np.pi / kz				# lambda_z^+
labels = ["u", "v", "w"]
show = {(0, 0): 1, (1, 1): 1, (2, 2): 1, (0, 1): -1}	# sign: plot -uv
levels = np.linspace(0, 1, nlev + 1)			# fixed fractional levels

fig, axs = plt.subplots(3, 3, figsize=(13, 11), sharex=True, sharey=True, constrained_layout=True)
for i in range(3):
	for j in range(3):
		ax = axs[i, j]
		if (i, j) not in show:
			ax.axis("off")
			continue
		s = show[(i, j)]
		A = s * kz[None, :] * E(i, j)
		A = A / A.max()					# normalise to peak
		ax.contourf(lz, yp, A, levels=levels, cmap="viridis", extend="min")
		ax.contour (lz, yp, A, levels=levels, colors="k", linewidths=0.3)
		ax.axvline(100, color="w", ls=":", lw=0.8)	# near-wall streak spacing
		ax.set_xscale("log"); ax.set_yscale("log")
		ax.set_xlabel(r"$\lambda_z^+$"); ax.set_ylabel(r"$y^+$")
		ax.xaxis.set_tick_params(labelbottom=True)	# keep ticks despite sharex/sharey
		ax.yaxis.set_tick_params(labelleft=True)
		pre = "-" if s < 0 else ""
		ax.set_title(rf"$k_z E_{{{pre}{labels[i]}{labels[j]}}}$")
plt.show()
