import numpy as np
import matplotlib.pyplot as plt 

import src.readers.podio as output

casepath = "export"
refpath  = "reference"
K        = 40

## -------------- ##
## REFERENCE DATA ##
## -------------- ##
fn = "LM_Channel_0180_vel_fluc_prof.dat"
names = ["y", "yp", "uu", "vv", "ww", "uv", "uw", "vw", "k"]

d = np.loadtxt(refpath+"/"+fn, comments="%")
UU_ref = {n: d[:, i] for i, n in enumerate(names)}

## --------- ##
## MODE DATA ##
## --------- ##
grid    = output.read_pod_grid (f"{casepath}/pod.grid")
modes   = output.read_pod_modes(f"{casepath}/pod.modes")
t, _, a = output.read_pod_coeffs(casepath, "pod.coeffs") # {dt, nStep, a}
y       = grid["y"]
z       = grid["z"]
psi     = modes["psi"] # [mode, {u,v,w}, ny, nz]
ny, nz  = modes["ny"], modes["nz"]

dt       = np.diff(t)
Dt       = np.zeros(t.shape)
Dt[1:]  += dt/2
Dt[:-1] += dt/2
T        = np.sum(Dt)

W        = grid["W"]
Wz       = W / W.sum(1, keepdims=True)

## -------------------- ##
## CALCULATE STATISTICS ##
## -------------------- ##
# u'u'         = sum_m sum_n (a_m psi_m) (a_n psi_n)
# <bar(u' u')> = sum_m sum_n <a_m a_n> bar(psi_m psi_n)
#              = sum_m sum_n C_mn bar(psi_m psi_n) 
C   = (a*Dt[:, None]).T @ a / T
K   = min(K,modes["r"])          # or fewer for a truncation study
P   = psi[:K].astype(np.float64) # (K, 3, ny, nz)
CK  = C[:K, :K]

S = np.einsum("mn,miyz,njyz,yz->ijy", CK, P, P, Wz, optimize=True) # (3, 3, ny)

# mirror: reversing the y axis maps y -> -y, so index k pairs with ny-1-k
sgn = np.array([[ 1, -1,  1],
                [-1,  1, -1],
                [ 1, -1,  1]])[:, :, None] # v-odd terms flip sign
S = 0.5 * (S + sgn*S[:,:,::-1])[:, :, y<1e-10]

UU_pod = {
    "y":  1 + y[y<1e-10],               # y/delta from the wall
    "yp": 180 * (1 + y[y<1e-10]),       # y+ (Re_tau = 180)
    "uu": S[0,0], "vv": S[1,1], "ww": S[2,2],
    "uv": S[0,1], "uw": S[0,2], "vw": S[1,2],
    "k":  0.5 * (S[0,0] + S[1,1] + S[2,2]),
}

## ---- ##
## PLOT ##
## ---- ##
labels = ["u", "v", "w"]
show = {(0, 0): "uu", (1, 1): "vv", (2, 2): "ww", (0, 1): "uv"}

fig, axs = plt.subplots(3, 3, figsize=(12, 10), sharex=True, constrained_layout=True)
for i in range(3):
	for j in range(3):
		ax = axs[i, j]
		key = show.get((i, j))
		if key is None:
			ax.axis("off")
			continue
		ax.semilogx(UU_ref["yp"], UU_ref[key], "k-",  label="LM")
		ax.semilogx(UU_pod["yp"], UU_pod[key], "r--", label=f"POD, K={K}")
		ax.set_xlim(1e-1, 180)
		ax.set_title(rf"$\langle {labels[i]}'{labels[j]}' \rangle^+$")
		ax.set_xlabel(r"$y^+$")
		ax.xaxis.set_tick_params(labelbottom=True)	# show ticks despite sharex
		ax.grid(True, which="both", lw=0.3)

axs[0, 0].legend()
plt.show()
