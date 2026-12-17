"""Boundary version of the window-length example (Figure 1c): same design as run_example71.py, candidate
increment multiplied by the constant that makes the realised systematic gain zero at each window."""
import sys, os, math, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fredmd_illustration as fi, mc_paper1 as mc
from scipy.optimize import brentq
def Psi_cf(c, z):
    u = 1 + c + z; return 0.5 * (math.sqrt(u * u / (u * u - 4 * c)) - 1)
z = brentq(lambda zz: Psi_cf(0.5, zz) - 0.5, 1e-6, 10)
P, rho, r2 = 6, 0.3, 0.2
rng = np.random.default_rng(20261212)
m_all = 2 * 60 + 1 + 600
X = np.empty((m_all + 200, P)); X[0] = rng.standard_normal(P)
e = rng.standard_normal((m_all + 200, P)) * math.sqrt(1 - rho ** 2)
for t in range(1, m_all + 200): X[t] = rho * X[t - 1] + e[t]
X = X[200:]; th = np.ones(P)
orig = mc.ridge_rows
def scale_for(T):
    n = X.shape[0] - 2 * T - 1
    f = X @ th; f = f / f.std() * math.sqrt(r2); Xa = X[:-1]; F = f[:-1]; m = Xa.shape[0]; t0 = 2 * T
    W = orig(Xa, t0, T, n, z); ts = np.arange(t0, t0 + n)
    Bw = np.zeros((n, m))
    for i, t in enumerate(ts): Bw[i, t - T:t] = 1.0 / T
    W = W - W.sum(1, keepdims=True) * (Bw > 0) / T
    g = W @ F; fbar = F[ts] - Bw @ F
    return 2 * np.mean(fbar * g) / np.mean(g * g)
out = dict(z=z, design='run_example71 design, candidate increment rescaled so that the realised systematic gain is zero', cells=[])
rng2 = np.random.default_rng(20261214)
for T in [12, 18, 24, 30, 36, 48, 60]:
    c = scale_for(T)
    mc.ridge_rows = lambda *a, _c=c, **k: _c * orig(*a, **k)
    r = fi.one(rng2, X, th, T, r2, 'normal', z=z, reps=1000)
    mc.ridge_rows = orig
    r['scale'] = c; out['cells'].append(r)
    print(T, 'scale', round(c, 3), 'mubar', round(r['mubar'], 5), 'mspe', round(r['mspe'], 3), {k: round(r[k]['rej5'], 3) for k in ['DM', 'CW', 'CC', 'XF']}, flush=True)
json.dump(out, open('results/fredmd/example71_boundary.json', 'w'), indent=1)
