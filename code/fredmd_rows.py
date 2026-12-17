"""Data for Figure 2: squared norms of the standardised FRED-MD predictor rows, and the noise load
||a_t||^2 of the ridge forecasts (T = 120, z = 1, increments demeaned within the window, as in
fredmd_illustration.one). Usage: python fredmd_rows.py <fredmd csv> <out json>"""
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fredmd_illustration as fi
import mc_paper1 as mc

csv, outp = sys.argv[1], sys.argv[2]
X, th, names, dates = fi.build(csv)
T, z = 120, 1.0
Xa = X[:-1]; m = Xa.shape[0]; n = X.shape[0] - 2 * T - 1; t0 = 2 * T
W = mc.ridge_rows(Xa, t0, T, n, z)
ts = np.arange(t0, t0 + n)
Bw = np.zeros((n, m))
for i, t in enumerate(ts):
    Bw[i, t - T:t] = 1.0 / T
W = W - W.sum(1, keepdims=True) * (Bw > 0) / T
out = dict(dates=[str(d) for d in dates], rownorm2=(X ** 2).sum(1).tolist(),
           psi_T120=dict(origin_dates=[str(dates[t]) for t in ts], psi=(W ** 2).sum(1).tolist()))
json.dump(out, open(outp, 'w'))
