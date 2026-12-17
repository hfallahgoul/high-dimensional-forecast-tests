"""Section 7.1: how much history a signal needs. Six AR(1) predictors (rho = 0.3, unit variance),
signal y_{t+1} = theta' x_t + eps, Var(signal) = R2 = 0.2, sigma^2 = 1; rolling-mean benchmark; ridge on the six
predictors demeaned in the window, penalty z chosen so that the closed-form noise load Psi(0.5, z) = 0.5.
One predictor path (fixed design), 1,000 innovation draws per window length."""
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fredmd_illustration as fi
from scipy.optimize import brentq
def Psi(c, z):
    u = 1 + c + z; return 0.5 * (math.sqrt(u * u / (u * u - 4 * c)) - 1)
z = brentq(lambda zz: Psi(0.5, zz) - 0.5, 1e-6, 10)
P, rho, r2 = 6, 0.3, 0.2
rng = np.random.default_rng(20261212)
m_all = 2 * 60 + 1 + 600
X = np.empty((m_all + 200, P)); X[0] = rng.standard_normal(P)
e = rng.standard_normal((m_all + 200, P)) * math.sqrt(1 - rho ** 2)
for t in range(1, m_all + 200): X[t] = rho * X[t - 1] + e[t]
X = X[200:]; th = np.ones(P)
out = dict(z=z, P=P, rho=rho, r2=r2, cells=[])
rng2 = np.random.default_rng(20261213)
for T in [12, 18, 24, 30, 36, 48, 60]:
    r = fi.one(rng2, X, th, T, r2, 'normal', z=z, reps=1000)
    out['cells'].append(r)
    print(T, 'n', r['n'], 'mubar', round(r['mubar'], 3), 'Psi', round(r['Psi'], 3), 'mspe', round(r['mspe'], 3),
          {k: round(r[k]['rej5'], 3) for k in ['DM', 'CW', 'CC', 'XF']}, flush=True)
c12 = out['cells'][0]; mu12 = c12['mubar']
Tstar = brentq(lambda T: Psi(P / T, z) - mu12, 6.5, 5000)
out['Tstar_closed_form'] = Tstar; out['Kstar'] = c12['Psi'] / mu12
print('z', round(z, 4), 'T* (closed form, mu at T=12)', round(Tstar, 1), 'K*', round(out['Kstar'], 2))
json.dump(out, open('results/fredmd/example71.json', 'w'), indent=1)
