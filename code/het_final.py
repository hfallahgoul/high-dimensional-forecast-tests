"""Paper 1, Section 4.6 (Theorem loohet): LOO-centred zero-diagonal statistic off the sharp null.
S = Y'AY, A = R + sym(diag(w/M_ss) M), M = I - Z(Z'Z)^{-1}Z'. Two variance estimators:
  D    = 4 sum_s y_s^2 (AY)_s^2 - 2 sum_{r!=s} A_rs^2 y_r^2 y_s^2   (fold-free; E D = V + beta)
  Vxf  = Lhat + Qhat from four folds (exactly unbiased; het_xfold.stat_parts)
and the sharp-null robust variance V0 = 2 sum A_rs^2 y_r^2 y_s^2. Statistic centred at the realised estimand F'AF."""
import sys, os, json, math, time, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import het_xfold as hx, het_grid as hg, fredmd_illustration as fi

def loo_matrix(R, Z):
    m = R.shape[0]; w = -np.diag(R).copy()
    M = np.eye(m) - Z @ np.linalg.solve(Z.T @ Z, Z.T)
    Cm = (w / np.diag(M))[:, None] * M
    return R + 0.5 * (Cm + Cm.T)

def cell(label, X, T, n, z, gam, hv, r2, innov, reps, seed):
    rng = np.random.default_rng(seed); m = n + T; X = X[-m:]
    R = hg.build_R(X, T, n, z); Z = np.column_stack([np.ones(m), X]); A = loo_matrix(R, Z)
    fold = np.arange(m) % 4; Hs = hx.folds_setup(Z, fold)
    theta = rng.standard_normal(X.shape[1])
    if r2 > 0:
        F = X @ theta; F = F / F.std() * math.sqrt(r2) + 0.3
    else:
        F = np.zeros(m)                     # sharp null, targets mean zero
    h = hv[-m:]; s2 = np.exp(gam * (h - h.mean()) / h.std()); s2 /= s2.mean()
    A2 = A ** 2; mu = F @ A @ F; V = hx.true_var(A, F, s2); L = 4 * np.sum(s2 * (A @ F) ** 2)
    beta = 4 * np.sum(F ** 2 * (A @ F) ** 2) - 2 * ((F ** 2) @ A2 @ (F ** 2))
    S = np.empty(reps); D = np.empty(reps); Vx = np.empty(reps); V0 = np.empty(reps)
    for i in range(reps):
        e = rng.standard_normal(m) if innov == 'normal' else rng.standard_t(5, m) / math.sqrt(5 / 3)
        Y = F + e * np.sqrt(s2); y2 = Y ** 2; AY = A @ Y
        S[i], Lh, Qh = hx.stat_parts(Y, A, fold, Hs); Vx[i] = Lh + Qh
        V0[i] = 2 * (y2 @ A2 @ y2); D[i] = 4 * np.sum(y2 * AY ** 2) - V0[i]
    def rej(v): return float(np.mean(np.where(v > 0, (S - mu) / np.sqrt(np.abs(v)), -np.inf) > 1.645))
    return dict(design=label, T=T, n=n, P=X.shape[1], gam=gam, innov=innov, r2=r2, reps=reps,
                rho=float(np.abs(np.linalg.eigvalsh(A)).max() / np.linalg.norm(A)), Lshare=float(L / V),
                Rbar=float(np.max(F ** 2 / s2)), centre_sd=float((S.mean() - mu) / math.sqrt(V)), varS=float(S.var() / V),
                ED=float(D.mean() / V), ED_formula=float(1 + beta / V), negD=float(np.mean(D <= 0)), rejD=rej(D),
                EVx=float(Vx.mean() / V), negVx=float(np.mean(Vx <= 0)), rejVx=rej(Vx), rejV0=rej(V0))

if __name__ == '__main__':
    csv = sys.argv[1]; out_p = 'results/het/het_final.json'; os.makedirs('results/het', exist_ok=True)
    out = json.load(open(out_p)) if os.path.exists(out_p) else []; done = {(r['design'], r['T'], r['n'], r['gam'], r['innov'], r['r2']) for r in out}
    rng0 = np.random.default_rng(5); designs = []
    for (T, n) in [(40, 200), (40, 800), (160, 320)]:
        Xg = rng0.standard_normal((n + T, T // 2)); designs.append(('Gaussian rows', Xg, T, n, 0.5, Xg[:, 0], 0.2))
    Xf, thf, names, dates = fi.build(csv, end='2019-12'); pc1 = Xf @ np.linalg.svd(Xf, full_matrices=False)[2][0]
    designs.append(('FRED-MD to 2019:12', Xf, 120, Xf.shape[0] - 120, 1.0, pc1, 0.1))
    for (label, X, T, n, z, hv, r2s) in designs:
        for r2 in [0.0, r2s]:
            for gam in [0.0, 1.5]:
                for innov in ['normal', 't5']:
                    if (label, T, n, gam, innov, r2) in done: continue
                    t0 = time.time(); key = f'final|{label}|{T}|{n}|{gam}|{innov}|{r2}'
                    r = cell(label, X, T, n, z, gam, hv, r2, innov, 1000, zlib.crc32(key.encode())); out.append(r)
                    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, f'{time.time()-t0:.0f}s', flush=True)
                    json.dump(out, open(out_p, 'w'), indent=1)
    print('done')
