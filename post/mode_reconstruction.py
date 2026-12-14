import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline

import src.readers.podio as output

casepath = "export"
K0       = 16    # initial number of retained frequencies
t_win    = 0.1   # fraction of the record shown in the time plot

## --------- ##
## MODE DATA ##
## --------- ##
t, _, a = output.read_pod_coeffs(casepath, "pod.coeffs")
a = a.astype(np.float64)
r = a.shape[1]

## ----------------------- ##
## DISPLAY PRECALCULATIONS ##
## ----------------------- ##
dt  = np.diff(t)
tu  = np.linspace(t[0], t[-1], len(t))
dtu = tu[1] - tu[0]
N   = len(tu)
f_nyquist = 1/(2*dt.max())
f   = np.fft.rfftfreq(N, dtu)

_cache = {}
def mode_data(n):
	# resampled signal, its one-block rFFT and raw one-sided periodogram
	if n not in _cache:
		an = CubicSpline(t, a[:, n])(tu)
		A  = np.fft.rfft(an)
		S  = np.abs(A)**2 * 2*dtu/N         # one-sided PSD
		S[0] /= 2
		if N % 2 == 0: S[-1] /= 2
		_cache[n] = (an, A, S)
	return _cache[n]

def reconstruct(A, K):
	# keep the K largest-|A| non-zero frequencies (+ mean), zero the rest
	idx  = np.argsort(np.abs(A[1:]))[::-1][:K] + 1
	keep = np.zeros(A.size, bool); keep[0] = True; keep[idx] = True
	return np.fft.irfft(np.where(keep, A, 0), n=N), idx

## ---- ##
## PLOT ##
## ---- ##
for k in ("keymap.back", "keymap.forward"):
	plt.rcParams[k] = [b for b in plt.rcParams[k] if b not in ("left", "right")]
for k in plt.rcParams:   # free up/down too
	if k.startswith("keymap.") and isinstance(plt.rcParams[k], list):
		plt.rcParams[k] = [b for b in plt.rcParams[k] if b not in ("up", "down")]

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)
fs, Ss = f[1:], np.ones(N//2)   # placeholders (f = 0 dropped on log axes)

l1,  = ax1.plot(tu, np.zeros(N), "k-", lw=0.8, label="signal")
l1r, = ax1.plot(tu, np.zeros(N), "r-", lw=1.0, label="reconstruction")
ax1.set_xlabel("t"); ax1.set_ylabel(r"$a_n(t)$")
ax1.set_xlim(tu[0], tu[0] + t_win*(tu[-1] - tu[0]))
ax1.grid(True, lw=0.3);
ax1.legend(loc="upper right")

l2,  = ax2.loglog(fs, Ss, "k-", lw=0.5)
k2,  = ax2.loglog([], [], "ro", ms=4, mfc="none", label="kept")
ax2.set_ylabel(r"$\Phi_{a_n}(f)$")

l3,  = ax3.semilogx(fs, Ss, "k-", lw=0.5)
k3,  = ax3.semilogx([], [], "ro", ms=4, mfc="none")
ax3.set_ylabel(r"$f\,\Phi_{a_n}(f)$")

for ax in (ax2, ax3):
	ax.axvline(f_nyquist, color="b", ls="--", lw=1, label=r"$f_\mathrm{Nyquist}$")
	ax.set_xlabel("f"); ax.set_xlim(fs[0], fs[-1])
	ax.grid(True, which="both", lw=0.3)
ax2.legend(loc="lower left")

title = fig.suptitle("")
state = {"n": 0, "K": K0}

def update():
	n, K = state["n"], state["K"]
	an, A, S = mode_data(n)
	ar, idx  = reconstruct(A, K)
	err = np.linalg.norm(an - ar) / np.linalg.norm(an - an.mean())
	l1.set_ydata(an); l1r.set_ydata(ar)
	x0, x1 = ax1.get_xlim()
	m = (tu >= x0) & (tu <= x1)
	lo, hi = min(an[m].min(), ar[m].min()), max(an[m].max(), ar[m].max())
	pad = 0.05*(hi - lo)
	ax1.set_ylim(lo - pad, hi + pad)	
	l2.set_data(f[1:], S[1:]); k2.set_data(f[idx], S[idx])
	ax2.relim(); ax2.autoscale_view(scalex=False)
	l3.set_data(f[1:], f[1:]*S[1:]); k3.set_data(f[idx], f[idx]*S[idx])
	ax3.relim(); ax3.autoscale_view(scalex=False)
	fp = f[idx[0]]
	title.set_text(f"mode {n}   K = {K}   rel. err = {err:.3g}   "
	               f"peak f = {fp:.3g} (T = {1/fp:.3g})   (←/→ mode, ↑/↓ K)")
	fig.canvas.draw_idle()

def on_key(event):
	if   event.key == "right": state["n"] = min(state["n"] + 1, r - 1)
	elif event.key == "left":  state["n"] = max(state["n"] - 1, 0)
	elif event.key == "up":    state["K"] = min(state["K"] * 2, len(f) - 1)
	elif event.key == "down":  state["K"] = max(state["K"] // 2, 1)
	else: return
	update()

fig.canvas.mpl_connect("key_press_event", on_key)
update()
fig.canvas.draw()
fig.set_layout_engine("none")
plt.show()
