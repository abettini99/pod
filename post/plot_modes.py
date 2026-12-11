import numpy as np
import matplotlib.pyplot as plt 
from scipy.interpolate import RectBivariateSpline
from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm
from matplotlib.ticker import MultipleLocator, FuncFormatter
from matplotlib.widgets import TextBox
from fractions import Fraction

import src.readers.podio as output

casepath = "export"

## --------- ##
## MODE DATA ##
## --------- ##
grid  = output.read_pod_grid (f"{casepath}/pod.grid")
modes = output.read_pod_modes(f"{casepath}/pod.modes")
y     = grid["y"]
z     = grid["z"]
psi   = modes["psi"]

## ----------------------- ##
## DISPLAY PRECALCULATIONS ## 
## ----------------------- ##
yf = np.linspace(y[0], y[-1], 400)
zf = np.linspace(z[0], z[-1], 400)

YY, ZZ = np.meshgrid(y, z)

## ---- ##
## PLOT ##
## ---- ##
# free the arrow keys from matplotlib's default back/forward bindings
for k in ("keymap.back", "keymap.forward"):
	plt.rcParams[k] = [b for b in plt.rcParams[k] if b not in ("left", "right")]

# figure size from the domain aspect ratio: 3 panels wide, height to match
Lz_, Ly_ = zf[-1] - zf[0], yf[-1] - yf[0]
W = 18
H = W / 3 * Ly_ / Lz_ + 1.0			# +1 inch for titles and tick labels

fig, axs = plt.subplots(1, 3, sharey=True, figsize=(W, H), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.02, h_pad=0.02, wspace=0.01, hspace=0)

# 20 discrete colour levels on [-1, 1]
nlev = 20
cmap = plt.get_cmap("RdBu_r", nlev)
norm = BoundaryNorm(np.linspace(-1, 1, nlev + 1), nlev)

_cache = {}
def mode_fields(n):
	# cubic resample of u, v, w of mode n, each scaled to [-1, 1] by its own max |value|; cached
	if n not in _cache:
		F = [RectBivariateSpline(y, z, psi[n][i], kx=3, ky=3)(yf, zf) for i in range(3)]
		_cache[n] = [f / np.abs(f).max() for f in F]
	return _cache[n]

def pi_fmt(x, pos):
	f = Fraction(x / np.pi).limit_denominator(8)
	if f == 0:
		return "0"
	n, d = f.numerator, f.denominator
	num = {1: "", -1: "-"}.get(n, str(n))
	return rf"${num}\pi$" if d == 1 else rf"${num}\pi/{d}$"

ims = []
for ax, F, name in zip(axs, mode_fields(0), ["u", "v", "w"]):
	im = ax.imshow(F, origin="lower", aspect="equal", cmap=cmap, norm=norm,
		extent=[zf[0], zf[-1], yf[0], yf[-1]], interpolation="bicubic")
	ax.set_xlim(ZZ.min(), ZZ.max())
	ax.set_ylim(YY.min(), YY.max())
	ax.set_title(name)
	ax.set_xlabel("z")
	ax.xaxis.set_major_locator(MultipleLocator(np.pi / 4))
	ax.xaxis.set_major_formatter(FuncFormatter(pi_fmt))
	ims.append(im)
axs[0].set_ylabel("y")

state = {"n": 0}
def set_mode(n):
	for im, F in zip(ims, mode_fields(n)):
		im.set_data(F)
	title.set_text(f"mode {n+1}   (←/→ to change)")
	fig.canvas.draw_idle()

def on_key(event):
	if event.key in ("right", "up"):
		n = min(state["n"] + 1, len(psi) - 1)
	elif event.key in ("left", "down"):
		n = max(state["n"] - 1, 0)
	else:
		return
	if n != state["n"]:
		state["n"] = n
		set_mode(n)

title = fig.suptitle("")
fig.canvas.mpl_connect("key_press_event", on_key)
set_mode(0)

# fix the layout once, then stop recomputing it on every redraw
fig.canvas.draw()
fig.set_layout_engine("none")
plt.show()
