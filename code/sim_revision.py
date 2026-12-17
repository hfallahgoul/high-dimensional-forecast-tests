"""Simulations added in response to the critical review (Paper 1).

Blocks (python sim_revision.py BLOCK [reps]); each cell is written to results/revision/rev_<BLOCK>_<i>.json:
  G  fixed kappa, growing (T, n): sharp null, Gaussian rows, P/T = 0.5, z = 0.5, zero benchmark, N(0,1) innovations.
     NC with estimated sigma^2 (plug-in, Bartlett HAC b = T with normal and fixed-b critical values)
     and NC with known sigma^2 = 1 (plug-in, HAC). Reports spectral ratio, mean of Vhat / Var, non-positive V share.
  O  operator norm of the ridge weight matrix W: mean and quantiles over many replications (Table 10).
  J  omitted AR(1) predictor (Table 5 design): joint frequencies of NC rejection and Ljung-Box flag.
  U  power with fixed, oracle (z* = c / R^2) and feasible (GCV on the block before the window) penalties.
"""
import sys, os, json, math, time, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_paper1 as mc

ZA = mc.ZA
OUT = os.environ.get('MC_OUT', 'results/revision')


def fixed_b_cv(b, n=2000, reps=20000, seed=11):
    """5% one-sided critical value of the Bartlett-studentised mean of i.i.d. N(0,1) data with bandwidth b*n:
    a finite-n approximation to the fixed-b limit of Kiefer and Vogelsang (2005)."""
    rng = np.random.default_rng(seed); M = max(int(round(b * n)), 1)
    k = np.arange(1, M + 1); w = 1 - k / (M + 1)
    t = np.empty(reps)
    for r in range(reps):
        x = rng.standard_normal(n); xc = x - x.mean()
        f = np.fft.rfft(xc, 2 * n); ac = np.fft.irfft(f * np.conj(f))[:M + 1] / n
        v = ac[0] + 2 * (w * ac[1:]).sum()
        t[r] = math.sqrt(n) * x.mean() / math.sqrt(max(v, 1e-12))
    return float(np.quantile(t, 0.95))


# ------------------------------------------------------------------ block G
def cells_G():
    return [dict(block='G', T=T, kappa=kap, n=int(round(T / kap)), P=T // 2, z=0.5)
            for kap in [0.5, 1.0] for T in [20, 40, 80, 160]]


def run_G(cfg, reps):
    T, n, P, z = cfg['T'], cfg['n'], cfg['P'], cfg['z']
    rng = np.random.default_rng(zlib.crc32(json.dumps(cfg, sort_keys=True).encode()))
    cvb = fixed_b_cv(T / n)
    m = n + T; t0 = T; ts = np.arange(t0, t0 + n); sq = math.sqrt(n)
    Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0
    out = {k: [] for k in ['nc', 'nc_hac', 'nck', 'nck_hac', 'Vr', 'npos', 'rho', 'dcc']}
    for _ in range(reps):
        X = rng.standard_normal((m, P)); E = rng.standard_normal(m)
        W = mc.ridge_rows(X, t0, T, n, z); Psi = (W ** 2).sum(1)
        B0 = mc.lq_matrix(Em, W, n)
        e1 = E[ts]; D = W @ E; dDM = e1 ** 2 - (e1 - D) ** 2
        Q = np.eye(m) / m; s2 = E @ E / m
        k4 = np.mean(E ** 4) - 3 * s2 ** 2
        B = B0 + Psi.sum() * Q / sq; Bss = np.diag(B)
        V = 2 * s2 ** 2 * (B ** 2).sum() + k4 * (Bss ** 2).sum()
        dCC = dDM + s2 * Psi
        h = E[ts] ** 2 - s2
        score = dCC - dCC.mean() + Psi.mean() * h
        out['nc'].append(sq * dCC.mean() / math.sqrt(V) if V > 0 else -np.inf); out['npos'].append(V <= 0)
        out['nc_hac'].append(sq * dCC.mean() / math.sqrt(max(mc.bartlett(score, T), 1e-12)))
        # known sigma^2 = 1, known fourth moment (Gaussian)
        dK = dDM + Psi; VK = 2 * (B0 ** 2).sum()
        out['nck'].append(sq * dK.mean() / math.sqrt(VK))
        out['nck_hac'].append(sq * dK.mean() / math.sqrt(max(mc.bartlett(dK - dK.mean(), T), 1e-12)))
        out['Vr'].append(V); out['dcc'].append(sq * dCC.mean())
        ev = np.linalg.eigvalsh(B); out['rho'].append(np.abs(ev).max() / math.sqrt((B ** 2).sum()))
    a = {k: np.array(v, float) for k, v in out.items()}
    rej = lambda t, cv=ZA: float(np.mean(t > cv))
    return dict(cfg=cfg, reps=reps, fixed_b_cv=cvb,
                rej=dict(nc=rej(a['nc']), nc_hac=rej(a['nc_hac']), nc_hac_fixedb=rej(a['nc_hac'], cvb),
                         nck=rej(a['nck']), nck_hac=rej(a['nck_hac']), nck_hac_fixedb=rej(a['nck_hac'], cvb)),
                V_ratio=float(a['Vr'].mean() / a['dcc'].var()), nonpos=float(a['npos'].mean()),
                rho_mean=float(a['rho'].mean()), rho_q=[float(np.quantile(a['rho'], q)) for q in (0.1, 0.9)])


# ------------------------------------------------------------------ block O
def cells_O():
    return [dict(block='O', feat=f, T=T, P=T // 2, z=0.5, n=(max(4 * T, 200) if T <= 160 else 2 * T))
            for f in ['gauss', 'mean1', 't3'] for T in [20, 40, 80, 160, 320]]


def run_O(cfg, reps):
    T, n, P, z = cfg['T'], cfg['n'], cfg['P'], cfg['z']
    rng = np.random.default_rng(zlib.crc32(json.dumps(cfg, sort_keys=True).encode()))
    m = n + T; t0 = T
    op, ratio, psi = [], [], []
    for _ in range(reps):
        if cfg['feat'] == 'gauss': X = rng.standard_normal((m, P))
        elif cfg['feat'] == 'mean1': X = 1 + rng.standard_normal((m, P))
        else: X = rng.standard_t(3, (m, P)) / math.sqrt(3)
        W = mc.ridge_rows(X, t0, T, n, z)
        o = np.linalg.norm(W, 2) ** 2
        blocks = [W[i:i + T] for i in range(0, n, T)]
        mb = max(np.linalg.norm(b, 2) ** 2 for b in blocks)
        op.append(o); ratio.append(o / mb); psi.append((W ** 2).sum(1).mean())
    op = np.array(op)
    return dict(cfg=cfg, reps=reps, op_mean=float(op.mean()), op_q=[float(np.quantile(op, q)) for q in (0.1, 0.5, 0.9)],
                op_max=float(op.max()), block_ratio=[float(min(ratio)), float(max(ratio))],
                op_over_psi=float(np.mean(op / np.array(psi))))


# ------------------------------------------------------------------ block J
def cells_J():
    return [dict(block='V', feat='gauss', innov='normal', c=0.5, kappa=0.1, T=40, n=400, P=20, z=0.5,
                 sig='reg', r2=0.1, omit_var=0.2, omit_rho=rho, kind='boundary', lb=True, xfit=False) for rho in [0.0, 0.5, 0.9]]


def run_J(cfg, reps):
    key = json.dumps(cfg, sort_keys=True)
    rng = np.random.default_rng(zlib.crc32(key.encode()) + 1)
    cfg = dict(cfg, scale=mc.pilot_scale(cfg, rng))
    rows = [mc.one_rep(rng, cfg) for _ in range(reps)]
    rej = np.array([r['CCp'] > ZA for r in rows]); flag = np.array([r['LBp'] <= 0.05 for r in rows])
    return dict(cfg={k: v for k, v in cfg.items()}, reps=reps,
                p_rej=float(rej.mean()), p_flag=float(flag.mean()),
                p_rej_and_flag=float((rej & flag).mean()), p_rej_and_pass=float((rej & ~flag).mean()),
                p_rej_given_pass=float(rej[~flag].mean()) if (~flag).any() else None)


# ------------------------------------------------------------------ block U
def cells_U():
    cells = []
    grid = list(np.exp(np.linspace(np.log(0.05), np.log(50), 15)))
    for c in [0.5, 1.0]:
        for r2 in [0.05, 0.1, 0.2]:
            for pen in ['fixed', 'oracle', 'gcv']:
                cells.append(dict(block='U', feat='gauss', innov='normal', c=c, kappa=0.1, T=40, n=400, P=int(c * 40),
                                  r2=r2, pen=pen, sig='reg', grid=grid))
    return cells


def run_U(cfg, reps):
    key = json.dumps({k: v for k, v in cfg.items() if k != 'grid'}, sort_keys=True)
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    c2 = dict(cfg, xfit=False)
    if cfg['pen'] == 'fixed': c2['z'] = 0.5
    elif cfg['pen'] == 'oracle': c2['z'] = cfg['c'] / cfg['r2']
    else: c2['z'] = None; c2['tune'] = 'lagged'
    rows = [mc.one_rep(rng, c2) for _ in range(reps)]
    g = lambda k: np.array([r[k] for r in rows], float)
    out = dict(cfg={k: v for k, v in cfg.items() if k != 'grid'}, reps=reps,
               rej=dict(DM=float(np.mean(g('DM') > ZA)), CW=float(np.mean(g('CW') > ZA)), NC=float(np.mean(g('CCp') > ZA))),
               mubar=float(g('mubar').mean()), mspe_gap=float(g('mspe_gap').mean()), Psi=float(g('Psi').mean()))
    if cfg['pen'] == 'gcv': out['z_mean'] = float(g('z_mean').mean())
    else: out['z'] = c2['z']
    return out


BLOCKS = dict(G=(cells_G, run_G), O=(cells_O, run_O), J=(cells_J, run_J), U=(cells_U, run_U))

if __name__ == '__main__':
    blk = sys.argv[1]; reps = int(sys.argv[2])
    cells, run = BLOCKS[blk]
    os.makedirs(OUT, exist_ok=True)
    for i, cfg in enumerate(cells()):
        p = f'{OUT}/rev_{blk}_{i:03d}.json'
        if os.path.exists(p): continue
        t0 = time.time(); r = run(cfg, reps)
        json.dump(r, open(p, 'w'), indent=1)
        print(blk, i, f'{time.time() - t0:.0f}s', {k: v for k, v in r.items() if k not in ('cfg',)}, flush=True)
    print('done')
