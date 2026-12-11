import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline
from scipy.signal import welch

import src.readers.podio as output

casepath = "export"
nbins    = 1000  # log-f bins for smoothing

## --------- ##
## MODE DATA ##
## --------- ##
t, _, a = output.read_pod_coeffs(casepath, "pod.coeffs") # {dt, nStep, a}
a = a.astype(np.float64)
r = a.shape[1]

## ----------------------- ##
## DISPLAY PRECALCULATIONS ## 
## ----------------------- ##
dt = np.diff(t)
tu = np.linspace(t[0],t[-1],len(t))
dtu = tu[1]-tu[0]
f_nyquist = 1/(2*dt.max())

nper = len(tu) // 4					# Welch segment length

def logbin(f, S, nbins):
	# average S into bins equally spaced in log f; empty bins are dropped
	edges = np.geomspace(f[0], f[-1] * (1 + 1e-12), nbins + 1)
	idx   = np.digitize(f, edges) - 1
	cnt   = np.bincount(idx, minlength=nbins)
	keep  = cnt > 0
	fb = np.bincount(idx, f, nbins)[keep] / cnt[keep]
	Sb = np.bincount(idx, S, nbins)[keep] / cnt[keep]
	return fb, Sb

_cache = {}
def mode_data(n):
	# resampled signal and log-binned Welch PSD of mode n, computed on first use
	if n not in _cache:
		an = a[:, n].astype(np.float64)
		an = CubicSpline(t, an)(tu)
		fn, Sn = welch(an, fs=1 / dtu, window="hann", nperseg=nper)
		_cache[n] = (an, *logbin(fn[1:], Sn[1:], nbins))	# drop f = 0
	return _cache[n]

## ---- ##
## PLOT ##
## ---- ##
# free the arrow keys from matplotlib's default back/forward bindings
for k in ("keymap.back", "keymap.forward"):
	plt.rcParams[k] = [b for b in plt.rcParams[k] if b not in ("left", "right")]

an, f, Sn = mode_data(0)

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)

l1, = ax1.plot(tu, an, "k-", lw=0.8)
ax1.set_xlabel("t")
ax1.set_ylabel(r"$a_n(t)$")
ax1.set_xlim(tu[0], tu[-1])
ax1.grid(True, lw=0.3)

l2, = ax2.loglog(f, Sn, "k.-", ms=3)
ax2.set_ylabel(r"$\Phi_{a_n}(f)$")

l3, = ax3.semilogx(f, f * Sn, "k.-", ms=3)
ax3.set_ylabel(r"$f\,\Phi_{a_n}(f)$")
pk = ax3.axvline(f[0], color="b", ls=":", lw=0.8, label="peak")

for ax in (ax2, ax3):
	ax.axvline(f_nyquist, color="r", ls="--", lw=1, label=r"$f_\mathrm{Nyquist}$")
	ax.set_xlabel("f")
	ax.set_xlim(f[0], f[-1])
	ax.grid(True, which="both", lw=0.3)
ax2.legend(loc="lower left")
ax3.legend(loc="upper left")

title = fig.suptitle("")

state = {"n": 0}
def set_mode(n):
	an, f, Sn = mode_data(n)
	l1.set_ydata(an)
	ax1.relim(); ax1.autoscale_view(scalex=False)
	l2.set_data(f, Sn)
	ax2.relim(); ax2.autoscale_view(scalex=False)
	pm = f * Sn
	l3.set_data(f, pm)
	ax3.relim(); ax3.autoscale_view(scalex=False)
	fp = f[np.argmax(pm)]
	pk.set_xdata([fp, fp])
	title.set_text(f"mode {n}   peak f = {fp:.3g}  (T = {1/fp:.3g})   (←/→ to change)")
	fig.canvas.draw_idle()

def on_key(event):
	if event.key in ("right", "up"):
		n = min(state["n"] + 1, r - 1)
	elif event.key in ("left", "down"):
		n = max(state["n"] - 1, 0)
	else:
		return
	if n != state["n"]:
		state["n"] = n
		set_mode(n)

fig.canvas.mpl_connect("key_press_event", on_key)
set_mode(0)

# fix the layout once, then stop recomputing it on every redraw
fig.canvas.draw()
fig.set_layout_engine("none")
plt.show()
