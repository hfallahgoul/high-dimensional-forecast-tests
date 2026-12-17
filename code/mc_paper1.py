"""Monte Carlo for Paper 1 (noise-corrected tests, linear forecasts).

One replication draws feature rows, innovations and (optionally) a signal, builds rolling ridge forecasts
on windows of length T for n origins, and computes:
  DM   : mean of e1^2 - e2^2, Bartlett HAC (b = T)
  CW   : mean of 2 e1 Delta, sample variance (martingale difference under the CW null)
  CCp  : corrected statistic, bandwidth-free plug-in variance (Theorems 2 and 3)
  CCh  : corrected statistic, Bartlett HAC of the influence-augmented score (b = T)
  XFp  : cross-fitted differential d_inf = Delta2 (2 e1 - Delta1), plug-in variance
  XFh  : cross-fitted differential, Bartlett HAC (b = 2T)
The plug-in variances use the exact linear-quadratic representation of the statistic given the design.

Usage: python mc_paper1.py BLOCK [reps] [cell_from cell_to]   (writes results/mc/mc_BLOCK_<cell>.json; run from the repository root)
"""
import sys, os, json, time, zlib, math
import numpy as np

ZA = 1.6448536269514722
OUT = os.environ.get('MC_OUT', 'results/mc')


# ------------------------------------------------------------------ data
def features(rng, m, P, kind):
    if kind == 'gauss':
        return rng.standard_normal((m, P))
    if kind == 'ar9':
        X = np.empty((m + 100, P)); X[0] = rng.standard_normal(P)
        e = rng.standard_normal((m + 100, P)) * math.sqrt(1 - 0.81)
        for t in range(1, m + 100):
            X[t] = 0.9 * X[t - 1] + e[t]
        return X[100:]
    if kind == 't5':
        return rng.standard_t(5, (m, P)) / math.sqrt(5 / 3)
    if kind == 'rff':   # random Fourier features of 3 persistent raw predictors (not centred)
        R = features(rng, m, 3, 'ar9')
        Om = rng.standard_normal((3, P // 2))
        A = R @ Om
        return np.hstack([np.cos(A), np.sin(A)]) * math.sqrt(2.0)
    raise ValueError(kind)


def innovations(rng, m, kind):
    if kind == 'normal':
        return rng.standard_normal(m)
    if kind == 't5':
        return rng.standard_t(5, m) / math.sqrt(5 / 3)
    if kind == 'skew':
        return rng.exponential(1.0, m) - 1.0
    raise ValueError(kind)


# ------------------------------------------------------------------ residual diagnostic
def lb_stats(R, L):
    """Ljung-Box statistics on L autocorrelations for each column of R (residual vectors)."""
    R = R - R.mean(0)
    m = R.shape[0]; den = (R * R).sum(0)
    out = 0.0
    for k in range(1, L + 1):
        a = (R[k:] * R[:-k]).sum(0) / den
        out = out + a * a / (m - k)
    return m * (m + 2) * out


def lb_mc(rres, Mz, L, B=499, seed=None):
    """Monte Carlo Ljung-Box test conditional on the design: the null draws are M E* with E* i.i.d. N(0, I),
    so the p-value (1 + #{LB* >= LB}) / (B + 1) is exact for Gaussian innovations (Dufour, 2006).
    Uses its own random stream so that the main simulation stream is untouched."""
    rng = np.random.default_rng(seed)
    L0 = float(lb_stats(rres[:, None], L)[0])
    Ls = lb_stats(Mz @ rng.standard_normal((Mz.shape[0], B)), L)
    return L0, float((1 + np.sum(Ls >= L0)) / (B + 1))


# ------------------------------------------------------------------ weights
def ridge_rows(X, t0, T, n, z, lag=0):
    """Weights a_t (rows) for origins t = t0..t0+n-1, window [t-lag-T, t-lag-1], fresh feature X[t]."""
    m, P = X.shape
    W = np.zeros((n, m))
    for i in range(n):
        t = t0 + i; lo = t - lag - T; Xw = X[lo:lo + T]; s = X[t]
        if P <= T:
            w = Xw @ np.linalg.solve(Xw.T @ Xw / T + z * np.eye(P), s) / T
        else:
            w = np.linalg.solve(Xw @ Xw.T / T + z * np.eye(T), Xw @ s) / T
        W[i, lo:lo + T] = w
    return W


def gcv_z(Xw, Yw, grid):
    """Penalty minimising generalised cross-validation on one window."""
    T, P = Xw.shape
    best, zb = np.inf, grid[0]
    G = Xw @ Xw.T / T
    lam, U = np.linalg.eigh(G)
    uy = U.T @ Yw
    for z in grid:
        h = lam / (lam + z)
        res = uy * (1 - h)
        rss = res @ res + (Yw @ Yw - uy @ uy)
        gcv = rss / T / (1 - h.sum() / T) ** 2
        if gcv < best:
            best, zb = gcv, z
    return zb


def ridge_rows_tuned(X, Y, t0, T, n, grid, scheme):
    m, P = X.shape
    W = np.zeros((n, m)); zs = np.zeros(n)
    for i in range(n):
        t = t0 + i; lo = t - T; Xw = X[lo:t]
        if scheme == 'inwindow':
            z = gcv_z(Xw, Y[lo:t], grid)
        else:
            z = gcv_z(X[lo - T:lo], Y[lo - T:lo], grid)
        s = X[t]
        w = np.linalg.solve(Xw @ Xw.T / T + z * np.eye(T), Xw @ s) / T
        W[i, lo:t] = w; zs[i] = z
    return W, zs


# ------------------------------------------------------------------ statistics
def bartlett(x, b):
    x = x - x.mean(); n = len(x); v = x @ x / n
    for l in range(1, b + 1):
        v += 2 * (1 - l / (b + 1)) * (x[l:] @ x[:-l]) / n
    return v


def pukelsheim(r, M):
    q = np.trace(M); S2 = (np.diag(M) ** 2).sum(); S3 = (M ** 3).sum(); S4 = (M ** 4).sum()
    s4, k4 = np.linalg.solve(np.array([[3 * S2, S4], [q * q + 2 * q, S2]]),
                             np.array([(r ** 4).sum(), (r @ r) ** 2]))
    return s4, k4, (r ** 3).sum() / S3


def lq_matrix(C, A, n):
    """n^{-1/2} sum_t (c_t a_t' + a_t c_t' - a_t a_t'), rows of C are c_t, rows of A are a_t."""
    M = C.T @ A
    return (M + M.T - A.T @ A) / math.sqrt(n)


def one_rep(rng, cfg):
    T, n, P, z = cfg['T'], cfg['n'], cfg['P'], cfg['z']
    lag2 = 2 * T                          # presample for the cross-fitted second window
    m = n + lag2
    t0 = lag2
    X = features(rng, m, P, cfg['feat'])
    eps = innovations(rng, m, cfg['innov'])
    sig = np.ones(m)
    if cfg.get('het', 0.0):               # innovation variance tied to the first feature, unit mean
        v = np.exp(cfg['het'] * X[:, 0]); sig = np.sqrt(v / v.mean())
    eps = eps * sig
    F = np.zeros(m)
    if cfg.get('r2', 0.0) > 0:
        theta = np.ones(P) * math.sqrt(cfg['r2'] / P)
        F = X @ theta
    if cfg.get('omit_var', 0.0) > 0:      # omitted AR(1) predictor u
        rho = cfg['omit_rho']; u = np.zeros(m + 200); e = rng.standard_normal(m + 200)
        for t in range(1, m + 200):
            u[t] = rho * u[t - 1] + math.sqrt(1 - rho ** 2) * e[t]
        F = F + math.sqrt(cfg['omit_var']) * u[200:]
    # y_t = f_{t-1} + eps_t: the feature row X[t] is the one available at t-1 for target t
    Y = F + eps
    ts = np.arange(t0, t0 + n)
    scale = cfg.get('scale', 1.0)
    if cfg.get('tune'):
        W, zs = ridge_rows_tuned(X, Y, t0, T, n, cfg['grid'], cfg['tune'])
        W2 = None
    else:
        W = ridge_rows(X, t0, T, n, z)
        W2 = ridge_rows(X, t0, T, n, z, lag=T) if cfg.get('xfit', True) else None
    W = scale * W
    Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0
    bench = cfg.get('bench', 'zero')
    if bench == 'mean':
        Bw = np.zeros((n, m))
        for i, t in enumerate(ts):
            Bw[i, t - T:t] = 1.0 / T
        Mw = W - (W.sum(1, keepdims=True)) * (Bw > 0) / T      # residualise on the rolling mean
        W = Mw
    else:
        Bw = np.zeros((n, m))
    yhat1 = Bw @ Y
    e1 = Y[ts] - yhat1
    D = W @ Y
    e2 = e1 - D
    Psi = (W ** 2).sum(1)
    # variance estimators
    if cfg.get('sig', 'naive') == 'naive':
        if bench == 'mean':
            Q = (np.eye(m) - np.ones((m, m)) / m) / (m - 1)
        else:
            Q = np.eye(m) / m
        s2 = Y @ Q @ Y
        r = Y - (Y.mean() if bench == 'mean' else 0.0)
        k4 = np.mean(r ** 4) - 3 * s2 ** 2; k3 = np.mean(r ** 3)
        Hz = None
    else:                                  # regression on the features (spanning) with an intercept
        Z = np.column_stack([np.ones(m), X]) if cfg.get('intercept', True) else X
        Hz = Z @ np.linalg.solve(Z.T @ Z, Z.T); Mz = np.eye(m) - Hz
        rres = Mz @ Y; q = m - Z.shape[1]
        s2 = rres @ rres / q; Q = Mz / q
        _, k4, k3 = pukelsheim(rres, Mz)
    dDM = e1 ** 2 - e2 ** 2
    dCW = 2 * e1 * D
    dCC = dDM + s2 * Psi
    out = {}
    sq = math.sqrt(n)
    out['DM'] = sq * dDM.mean() / math.sqrt(max(bartlett(dDM, T), 1e-12))
    out['CW'] = sq * dCW.mean() / dCW.std()
    # plug-in (Theorem 2 / 3)
    C = Em - Bw
    B0 = lq_matrix(C, W, n)
    B = B0 + Psi.sum() * Q / sq
    Bss = np.diag(B)
    Vq = 2 * s2 ** 2 * (B ** 2).sum() + k4 * (Bss ** 2).sum()
    lin = 0.0
    if Hz is not None and bench == 'zero':
        Fh = Hz @ Y; B0F = B0 @ Fh
        lin = 4 * s2 * (B0F @ B0F - s2 * ((B0 @ Hz) ** 2).sum()) + 4 * k3 * (B0F @ Bss)
    g = W @ F; f = F[ts] - (Bw @ F)
    mubar = np.mean(2 * f * g - g ** 2)
    Vfull = max(Vq + lin, 1e-12)
    out['CCp'] = sq * dCC.mean() / math.sqrt(Vfull)                 # population centring at 0
    out['CCp_real'] = sq * (dCC.mean() - mubar) / math.sqrt(Vfull)  # realised-estimand centring
    # HAC with influence function of s2
    if Hz is None:
        h = (r[ts] ** 2 - s2) if bench == 'zero' else ((Y[ts] - Y.mean()) ** 2 - s2)
    else:
        h = rres[ts] ** 2 * (m - 0) / q - s2
    score = dCC - dCC.mean() + Psi.mean() * h
    out['CCh'] = sq * dCC.mean() / math.sqrt(max(bartlett(score, T), 1e-12))
    # cross-fitted
    if W2 is not None:
        W2s = scale * W2
        if bench == 'mean':
            W2s = W2s - (W2s.sum(1, keepdims=True)) * (np.roll(Bw, -T, axis=1) > 0) / T
        D2 = W2s @ Y
        dXF = D2 * (2 * e1 - D)
        # linear-quadratic matrix: sym( a2 (2 c - a1)' )
        Mx = W2s.T @ (2 * C - W)
        BX = (Mx + Mx.T) / (2 * sq)
        VX = 2 * s2 ** 2 * (BX ** 2).sum() + k4 * (np.diag(BX) ** 2).sum()
        g2 = W2s @ F
        if np.any(F):
            # linear part: 2 Re sum_t [g2 (c_t - a1_t) ... ] -- use the oracle linear part for the size cells only
            lX = (W2s.T @ (2 * f - g) + (2 * C - W).T @ g2) / sq
            VX = VX + s2 * (lX @ lX)
        out['XFp'] = sq * dXF.mean() / math.sqrt(max(VX, 1e-12))
        out['XFh'] = sq * dXF.mean() / math.sqrt(max(bartlett(dXF, 2 * T), 1e-12))
        out['muinf_bar'] = float(np.mean(2 * f * g2 - g * g2))
    if 'het' in cfg:                      # weighted correction (sharp null: y_s^2 is unbiased for sigma_s^2)
        Psi_w = (W ** 2) @ (Y ** 2)
        dW = dDM + Psi_w
        hw = dW - dW.mean()
        out['CCw'] = sq * dW.mean() / math.sqrt(max(bartlett(hw, T), 1e-12))
    out['mubar'] = float(mubar)
    out['mspe_gap'] = float(dDM.mean())
    out['Psi'] = float(Psi.mean())
    out['BF2'] = float((B ** 2).sum())
    out['ratio'] = float((D ** 2).sum() / max((s2 * Psi).sum(), 1e-12))
    if cfg.get('lb'):
        if Hz is not None:
            rr = rres - rres.mean(); ac = [(rr[k:] @ rr[:-k]) / (rr @ rr) for k in range(1, 11)]
            out['LB'] = float(m * (m + 2) * sum(a * a / (m - k) for k, a in enumerate(ac, 1)))
            _, out['LBp'] = lb_mc(rres, Mz, 10, B=499, seed=zlib.crc32(rres.tobytes()))
    if cfg.get('tune'):
        out['z_mean'] = float(zs.mean())
    return out


# ------------------------------------------------------------------ grids
def block_S():
    cells = []
    for feat in ['gauss', 'ar9', 't5', 'rff']:
        for innov in ['normal', 't5', 'skew']:
            for c in [0.5, 1.0, 2.0]:
                for kap in [0.1, 0.5, 1.0]:
                    T = 40; n = int(round(T / kap))
                    cells.append(dict(block='S', feat=feat, innov=innov, c=c, kappa=kap, T=T, n=n,
                                      P=int(c * T), z=0.5, sig='naive'))
    return cells


def block_P():
    cells = []
    for feat in ['gauss', 'ar9']:
        for innov in ['normal', 't5']:
            for c in [0.5, 1.0]:
                for kap in [0.1, 0.5]:
                    T = 40; n = int(round(T / kap))
                    base = dict(block='P', feat=feat, innov=innov, c=c, kappa=kap, T=T, n=n, P=int(c * T),
                                z=0.5, sig='reg')
                    for r2 in [0.02, 0.05, 0.1, 0.2]:
                        cells.append(dict(base, r2=r2, kind='alt'))
                    cells.append(dict(base, r2=0.1, kind='boundary'))
    return cells


def block_V():
    cells = []
    for rho in [0.0, 0.5, 0.9]:
        cells.append(dict(block='V', feat='gauss', innov='normal', c=0.5, kappa=0.1, T=40, n=400, P=20, z=0.5,
                          sig='reg', r2=0.1, omit_var=0.2, omit_rho=rho, kind='boundary', lb=True))
    return cells


def block_T():
    cells = []
    grid = list(np.exp(np.linspace(np.log(0.05), np.log(50), 15)))
    for T in [20, 40, 80]:
        for c in [0.5, 1.5]:
            for scheme in ['lagged', 'inwindow']:
                cells.append(dict(block='T', feat='gauss', innov='normal', c=c, kappa=0.25, T=T, n=4 * T,
                                  P=int(c * T), z=None, sig='naive', tune=scheme, grid=grid, xfit=False))
    return cells


def block_H():
    cells = []
    for het in [0.0, 0.5, 1.0]:
        cells.append(dict(block='H', feat='gauss', innov='normal', c=0.5, kappa=0.1, T=40, n=400, P=20, z=0.5,
                          sig='naive', het=het))
    return cells


def block_R():
    cells = []
    for feat in ['gauss', 'ar9']:
        for c in [0.5, 2.0]:
            for kap in [0.1, 0.5, 1.0]:
                T = 40; n = int(round(T / kap))
                cells.append(dict(block='R', feat=feat, innov='normal', c=c, kappa=kap, T=T, n=n, P=int(c * T),
                                  z=0.5, sig='naive', bench='mean'))
    return cells


BLOCKS = dict(S=block_S, P=block_P, V=block_V, T=block_T, H=block_H, R=block_R)


def pilot_scale(cfg, rng, npilot=40):
    """Rescale the forecast so that mu_CC = 0 at the population boundary (zero benchmark)."""
    fg = gg = 0.0
    T, n, P = cfg['T'], cfg['n'], cfg['P']
    for _ in range(npilot):
        m = n + 2 * T
        X = features(rng, m, P, cfg['feat'])
        F = X @ (np.ones(P) * math.sqrt(cfg['r2'] / P))
        if cfg.get('omit_var', 0.0) > 0:
            rho = cfg['omit_rho']; u = np.zeros(m + 200); e = rng.standard_normal(m + 200)
            for t in range(1, m + 200):
                u[t] = rho * u[t - 1] + math.sqrt(1 - rho ** 2) * e[t]
            # observables convention: only the spanned part is signal when rho = 0
            if rho > 0:
                F = F + math.sqrt(cfg['omit_var']) * u[200:]
        W = ridge_rows(X, 2 * T, T, n, cfg['z'])
        g = W @ F; f = F[2 * T:2 * T + n]
        fg += np.mean(f * g); gg += np.mean(g * g)
    return 2 * fg / gg


def run_cell(cfg, reps):
    key = json.dumps({k: v for k, v in cfg.items() if k != 'grid'}, sort_keys=True)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    if cfg.get('kind') == 'boundary':
        cfg = dict(cfg, scale=pilot_scale(cfg, rng))
    rows = [one_rep(rng, cfg) for _ in range(reps)]
    res = {}
    for k in rows[0]:
        v = np.array([r[k] for r in rows if k in r], dtype=float)
        if k in ('DM', 'CW', 'CCp', 'CCp_real', 'CCh', 'XFp', 'XFh', 'CCw'):
            res[k] = dict(rej5=float(np.mean(v > ZA)), rej10=float(np.mean(v > 1.2815515655446004)),
                          mean=float(v.mean()), sd=float(v.std()))
        elif k == 'LB':
            res[k] = dict(rej5=float(np.mean(v > 18.307)), mean=float(v.mean()))
        elif k == 'LBp':
            res[k] = dict(rej5=float(np.mean(v <= 0.05)), mean=float(v.mean()))
        else:
            res[k] = float(v.mean())
    return dict(cfg={k: v for k, v in cfg.items() if k != 'grid'}, reps=reps, res=res)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    blk = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    cells = BLOCKS[blk]()
    a = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    b = int(sys.argv[4]) if len(sys.argv) > 4 else len(cells)
    os.makedirs(OUT, exist_ok=True)
    for i in range(a, min(b, len(cells))):
        t0 = time.time()
        r = run_cell(cells[i], reps if cells[i].get('kind') != 'alt' else max(reps // 2, 1))
        json.dump(r, open(f'{OUT}/mc_{blk}_{i:03d}.json', 'w'))
        print(blk, i, f'{time.time() - t0:.0f}s', {k: v['rej5'] for k, v in r['res'].items() if isinstance(v, dict)}, flush=True)
