"""Section 6 / 7 table for Theorem xfhet: cross-fitted heteroskedasticity-robust test off the sharp null.
Synthetic Gaussian rows (P = T/2) and FRED-MD rows (sample to 2019-12), fixed spanned signal with a mean,
innovation variance tied to the first predictor (synthetic) or the first principal component (FRED-MD).
Reports E[Vhat]/V, the share of the linear (signal) part in V, and one-sided 5% rejection of the statistic
centred at the realised estimand, studentised by Vhat and by the sharp-null robust variance 2 sum A_rs^2 y_r^2 y_s^2."""
import sys, os, json, math, time, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_paper1 as mc, het_xfold as hx, fredmd_illustration as fi

def build_R(X, T, n, z):
    m = X.shape[0]; t0 = m - n
    W = mc.ridge_rows(X, t0, T, n, z); ts = np.arange(t0, t0 + n)
    Bw = np.zeros((n, m))
    for i, t in enumerate(ts): Bw[i, t - T:t] = 1.0 / T
    W = W - W.sum(1, keepdims=True) * (Bw > 0) / T
    Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0; C = Em - Bw
    Mx = C.T @ W
    return Mx + Mx.T - W.T @ W

def cell(label, X, T, n, z, gam, hetvar, r2, innov, reps, seed):
    rng = np.random.default_rng(seed); m = n + T; X = X[-m:]
    R = build_R(X, T, n, z)
    Z = np.column_stack([np.ones(m), X]); fold = np.arange(m) % 4
    Hs = hx.folds_setup(Z, fold); A = hx.corrected_matrix(R, fold, Hs)
    theta = rng.standard_normal(X.shape[1]); F = X @ theta; F = F / F.std() * math.sqrt(r2) + 0.3
    h = hetvar[-m:]; s2 = np.exp(gam * (h - h.mean()) / h.std()); s2 /= s2.mean()
    mu = F @ A @ F; V = hx.true_var(A, F, s2); Ltrue = 4 * np.sum(s2 * (A @ F) ** 2)
    rho = float(np.abs(np.linalg.eigvalsh(A)).max() / np.linalg.norm(A))
    A2 = A ** 2
    t1 = np.empty(reps); t0_ = np.empty(reps); Vh = np.empty(reps)
    for i in range(reps):
        e = rng.standard_normal(m) if innov == 'normal' else rng.standard_t(5, m) / math.sqrt(5 / 3)
        Y = F + e * np.sqrt(s2)
        S, L, Q = hx.stat_parts(Y, A, fold, Hs); Vh[i] = L + Q
        y2 = Y ** 2; V0 = 2 * (y2 @ A2 @ y2)
        t1[i] = (S - mu) / math.sqrt(Vh[i]) if Vh[i] > 0 else -np.inf
        t0_[i] = (S - mu) / math.sqrt(V0)
    return dict(design=label, T=T, n=n, kappa=T / n, P=X.shape[1], gam=gam, innov=innov, reps=reps, rho=rho,
                Lshare=float(Ltrue / V), EVhat=float(Vh.mean() / V), sdVhat=float(Vh.std() / V), negV=float(np.mean(Vh <= 0)),
                rej=float(np.mean(t1 > 1.645)), rej_low=float(np.mean(t1 < -1.645)), rej_sharpV=float(np.mean(t0_ > 1.645)),
                rej_sharpV_low=float(np.mean(t0_ < -1.645)))

if __name__ == '__main__':
    csv = sys.argv[1]
    out = []; os.makedirs('results/het', exist_ok=True)
    rng0 = np.random.default_rng(5)
    designs = []
    for (T, n) in [(40, 200), (40, 800), (160, 320)]:
        Xg = rng0.standard_normal((n + T, T // 2)); designs.append((f'Gaussian rows', Xg, T, n, 0.5, Xg[:, 0]))
    Xf, thf, names, dates = fi.build(csv, end='2019-12')
    pc1 = Xf @ np.linalg.svd(Xf, full_matrices=False)[2][0]
    designs.append(('FRED-MD to 2019:12', Xf, 120, Xf.shape[0] - 120, 1.0, pc1))
    for (label, X, T, n, z, hv) in designs:
        for gam in [0.0, 1.5]:
            for innov in ['normal', 't5']:
                t0 = time.time()
                key = f'{label}|{T}|{n}|{gam}|{innov}'
                r = cell(label, X, T, n, z, gam, hv, 0.2 if label.startswith('Gauss') else 0.1, innov, 1000, zlib.crc32(key.encode()))
                out.append(r)
                print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f'{time.time()-t0:.0f}s', flush=True)
                json.dump(out, open('results/het/het_grid.json', 'w'), indent=1)
    print('done')
