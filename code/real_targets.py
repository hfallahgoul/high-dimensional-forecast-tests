"""Section 5.2: the tests on observed FRED-MD targets.

Targets (one month ahead, FRED-MD transformation codes): CPIAUCSL (change in inflation), INDPRO (growth),
UNRATE (change), PAYEMS (growth). Predictors: the lagged FRED-MD panel without the target's own
McCracken-Ng (2016) group, standardised over the sample. Benchmark: rolling mean over the window;
candidate: rolling mean plus ridge (z = 1) on the predictors demeaned within the window.
Statistics as in fredmd_illustration.one, computed once on the observed targets, with Monte Carlo
p-values from 999 Gaussian draws given the design.

Usage: python real_targets.py <fredmd csv> <out json> [end=2025-09] [windows=60,120,240] [seed offset]
"""
import sys, os, json, math, zlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fredmd_illustration as fi
import mc_paper1 as mc

GROUPS = {
    'output': ['RPI', 'W875RX1', 'INDPRO', 'IPFPNSS', 'IPFINAL', 'IPCONGD', 'IPDCONGD', 'IPNCONGD', 'IPBUSEQ', 'IPMAT',
               'IPDMAT', 'IPNMAT', 'IPMANSICS', 'IPB51222S', 'IPFUELS', 'CUMFNS'],
    'labor': ['HWI', 'HWIURATIO', 'CLF16OV', 'CE16OV', 'UNRATE', 'UEMPMEAN', 'UEMPLT5', 'UEMP5TO14', 'UEMP15OV',
              'UEMP15T26', 'UEMP27OV', 'CLAIMSx', 'PAYEMS', 'USGOOD', 'CES1021000001', 'USCONS', 'MANEMP', 'DMANEMP',
              'NDMANEMP', 'SRVPRD', 'USTPU', 'USWTRADE', 'USTRADE', 'USFIRE', 'USGOVT', 'CES0600000007', 'AWOTMAN',
              'AWHMAN', 'CES0600000008', 'CES2000000008', 'CES3000000008'],
    'prices': ['WPSFD49207', 'WPSFD49502', 'WPSID61', 'WPSID62', 'OILPRICEx', 'PPICMM', 'CPIAUCSL', 'CPIAPPSL',
               'CPITRNSL', 'CPIMEDSL', 'CUSR0000SAC', 'CUSR0000SAD', 'CUSR0000SAS', 'CPIULFSL', 'CUSR0000SA0L2',
               'CUSR0000SA0L5', 'PCEPI', 'DDURRG3M086SBEA', 'DNDGRG3M086SBEA', 'DSERRG3M086SBEA'],
}
TARGETS = [('CPIAUCSL', 'prices', 'Change in CPI inflation'), ('INDPRO', 'output', 'Industrial production growth'),
           ('UNRATE', 'labor', 'Change in unemployment rate'), ('PAYEMS', 'labor', 'Payroll employment growth')]


def cell(Xs, y, T, z, seed, nmc=999):
    """All statistics for one target and window. Xs: standardised predictors (rows = dates); y: target, same dates.
    Row s of the design forecasts y[s+1] from Xs[s]."""
    Xa = Xs[:-1]; Y = y[1:].copy(); m, P = Xa.shape
    n = m - 2 * T; t0 = 2 * T
    W = mc.ridge_rows(Xa, t0, T, n, z); W2 = mc.ridge_rows(Xa, t0, T, n, z, lag=T)
    ts = np.arange(t0, t0 + n)
    Bw = np.zeros((n, m))
    for i, t in enumerate(ts): Bw[i, t - T:t] = 1.0 / T
    W = W - W.sum(1, keepdims=True) * (Bw > 0) / T
    shiftB = np.roll(Bw, -T, axis=1)
    W2 = W2 - W2.sum(1, keepdims=True) * (shiftB > 0) / T
    Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0; C = Em - Bw
    sq = math.sqrt(n)
    B0 = mc.lq_matrix(C, W, n); Psi = (W ** 2).sum(1)
    Z = np.column_stack([np.ones(m), Xa]); Hz = Z @ np.linalg.solve(Z.T @ Z, Z.T); Mz = np.eye(m) - Hz; q = m - Z.shape[1]
    Mx = W2.T @ (2 * C - W); BX = (Mx + Mx.T) / (2 * sq)
    B0H2 = float(((B0 @ Hz) ** 2).sum())
    Bfull = B0 + Psi.sum() * (Mz / q) / sq; Bss = np.diag(Bfull)
    BXss = np.diag(BX); BX2 = float((BX ** 2).sum()); Bfro2 = float((Bfull ** 2).sum())

    def stats(Y):
        e1 = Y[ts] - Bw @ Y; D = W @ Y; e2 = e1 - D
        rres = Mz @ Y; s2 = rres @ rres / q
        _, k4, k3 = mc.pukelsheim(rres, Mz)
        dNC = e1 ** 2 - e2 ** 2 + s2 * Psi
        B0F = B0 @ (Hz @ Y)
        V = 2 * s2 ** 2 * Bfro2 + k4 * (Bss ** 2).sum() + 4 * s2 * (B0F @ B0F - s2 * B0H2) + 4 * k3 * (B0F @ Bss)
        D2 = W2 @ Y; dX = D2 * (2 * e1 - D)
        VX = 2 * s2 ** 2 * BX2 + k4 * (BXss ** 2).sum()
        tNC = sq * dNC.mean() / math.sqrt(V) if V > 0 else -np.inf
        tXF = sq * dX.mean() / math.sqrt(VX) if VX > 0 else -np.inf
        return tNC, tXF, dict(e1=e1, D=D, rres=rres, s2=s2, k4=k4, k3=k3, dNC=dNC, dX=dX, V=V)

    tNC, tXF, a = stats(Y)
    dDM = a['e1'] ** 2 - (a['e1'] - a['D']) ** 2; dCW = 2 * a['e1'] * a['D']
    tDM = sq * dDM.mean() / math.sqrt(max(mc.bartlett(dDM, T), 1e-12))
    tCW = sq * dCW.mean() / dCW.std()
    rmc = np.random.default_rng(seed)
    null = np.array([stats(rmc.standard_normal(m))[:2] for _ in range(nmc)])
    LB = float(mc.lb_stats(a['rres'][:, None], 12)[0])
    LBnull = mc.lb_stats(Mz @ np.random.default_rng(seed + 1).standard_normal((m, nmc)), 12)
    from math import erf
    pnorm = lambda t: 0.5 * (1 - erf(t / math.sqrt(2))) if np.isfinite(t) else 1.0
    ev = np.linalg.eigvalsh(Bfull)
    return dict(T=T, n=n, m=m, P=P, kappa=T / n, z=z,
                sigma2=float(a['s2']), Psi=float(Psi.mean()), noise_cost=float(a['s2'] * Psi.mean()),
                mse_gain=float(dDM.mean()), sys_gain=float(a['dNC'].mean()),
                ratio=float((a['D'] ** 2).sum() / (a['s2'] * Psi).sum()),
                tDM=float(tDM), pDM=pnorm(tDM), tCW=float(tCW), pCW=pnorm(tCW),
                tNC=float(tNC), pNC=pnorm(tNC), pNC_mc=float((1 + np.sum(null[:, 0] >= tNC)) / (nmc + 1)),
                tXF=float(tXF), pXF=pnorm(tXF), pXF_mc=float((1 + np.sum(null[:, 1] >= tXF)) / (nmc + 1)),
                mc_q95=[float(np.quantile(null[:, 0], 0.95)), float(np.quantile(null[:, 1], 0.95))],
                LB=LB, pLB_chi2=float(__import__('scipy.stats', fromlist=['chi2']).chi2.sf(LB, 12)), pLB_mc=float((1 + np.sum(LBnull >= LB)) / (nmc + 1)),
                spec=float(np.abs(ev).max() / math.sqrt(Bfro2)), V=float(a['V']))


if __name__ == '__main__':
    csv, out_p = sys.argv[1], sys.argv[2]
    end = sys.argv[3] if len(sys.argv) > 3 else '2025-09'
    windows = [int(w) for w in sys.argv[4].split(',')] if len(sys.argv) > 4 else [60, 120, 240]
    off = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    Xraw, names, dates = fi.load_fredmd(csv, end=end)
    res = json.load(open(out_p)) if os.path.exists(out_p) else []
    done = {(r['target'], r['T'], r['end']) for r in res}
    for tgt, grp, label in TARGETS:
        j = names.index(tgt)
        keep = [k for k, nm in enumerate(names) if nm not in GROUPS[grp]]
        X = Xraw[:, keep]; Xs = (X - X.mean(0)) / X.std(0)
        y = Xraw[:, j].copy()
        for T in windows:
            if (tgt, T, end) in done: continue
            seed = zlib.crc32(f'{tgt}|{T}|{end}'.encode()) + off
            r = cell(Xs, y, T, 1.0, seed)
            r.update(target=tgt, label=label, excluded_group=grp, end=end, start=str(dates[0]), seed=seed,
                     P_excluded=len(names) - len(keep))
            res.append(r)
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k not in ('mc_q95',)}, flush=True)
            json.dump(res, open(out_p, 'w'), indent=1)
    print('done')
