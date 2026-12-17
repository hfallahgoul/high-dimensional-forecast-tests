"""Calibration error of the 40-path pilot scale used for Table 3 (boundary of the composite null).
For each boundary design: E[fg] and E[g^2] from 1,000 paths; 2,000 resampled pilots of 40 paths give the
distribution of the pilot scale; the population centre 2 s E[fg] - s^2 E[g^2] at that scale is expressed in
standard deviations of sqrt(n) times the NC statistic (sigma = 1, Gaussian, from 100 paths).
Usage: python boundary_calibration.py <out json>"""
import sys, os, math, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_paper1 as mc
out = []
for feat in ['gauss', 'ar9']:
    for c in [0.5, 1.0]:
        for kap in [0.1, 0.5]:
            T = 40; n = int(round(T / kap)); P = int(c * T); r2 = 0.1; z = 0.5
            rng = np.random.default_rng(123 + len(out))
            A = []; G = []; Vs = []; Fs = []
            for i in range(1000):
                m = n + 2 * T
                X = mc.features(rng, m, P, feat); F = X @ (np.ones(P) * math.sqrt(r2 / P))
                W = mc.ridge_rows(X, 2 * T, T, n, z); g = W @ F; f = F[2 * T:2 * T + n]
                A.append(np.mean(f * g)); G.append(np.mean(g * g))
                if i < 100: Fs.append((X, F, W))
            A = np.array(A); G = np.array(G); a, gg = A.mean(), G.mean(); s0 = 2 * a / gg
            sq = math.sqrt(n); ts = np.arange(2 * T, 2 * T + n)
            for X, F, W in Fs:
                m = n + 2 * T; Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0
                B0 = mc.lq_matrix(Em, s0 * W, n); l = 2 * B0 @ F
                Vs.append(2 * (B0 ** 2).sum() + l @ l)
            omega = math.sqrt(np.mean(Vs))
            shat = np.array([2 * A[idx].mean() / G[idx].mean() for idx in (rng.integers(0, 1000, 40) for _ in range(2000))])
            tshift = sq * (2 * shat * a - shat ** 2 * gg) / omega
            out.append(dict(feat=feat, c=c, kappa=kap, n=n, scale=float(s0), sd_scale_rel=float(shat.std() / s0),
                            shift_mean=float(tshift.mean()), shift_q=[float(np.quantile(tshift, q)) for q in (0.05, 0.5, 0.95)]))
json.dump(out, open(sys.argv[1], 'w'), indent=1)
