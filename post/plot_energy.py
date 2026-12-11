import numpy as np
import matplotlib.pyplot as plt 
import json

import src.readers.podio as output

casepath = "export"

## --------- ##
## MODE DATA ##
## --------- ##
modes = output.read_pod_modes(f"{casepath}/pod.modes")
with open(f"{casepath}/pod.json") as f:
	meta = json.load(f)

energy = meta["energy"]
frac   = np.cumsum(modes["lam"]) / energy # captured fraction vs K
k      = np.arange(1, len(frac)+1)

## ---- ##
## PLOT ##
## ---- ##
fig, ax = plt.subplots(1, 1, figsize=(6.4, 4.8), constrained_layout=True)
ax.semilogx(k, frac, "k-")
for lvl in (0.5, 0.8, 0.95):
	if frac[-1] >= lvl:
		kl = np.searchsorted(frac, lvl) + 1
		ax.axhline(lvl, color="r", ls=":", lw=0.8)
		ax.annotate(f"{int(lvl*100)}% @ K={kl}", (kl, lvl), xytext=(5, -12),
		    textcoords="offset points", color="r")
ax.set_xlabel("K")
ax.set_ylabel(r"$\sum_{k\leq K} \lambda_k \;/\; E$")
ax.set_title("cumulative energy")
ax.set_ylim(0, 1)
ax.grid(True, which="both", lw=0.3)
plt.show()
