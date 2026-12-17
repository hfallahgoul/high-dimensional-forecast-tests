"""Semi-synthetic illustration for Paper 1: real FRED-MD predictors, simulated targets.

The predictor path is the FRED-MD panel (standard transformation codes, series with missing values in the
sample dropped, each series standardised on the full sample). It is held fixed, as the theory conditions on it.
The target is y_t = theta' x_{t-1} + eps_t, with theta the direction of a full-sample ridge regression of
actual CPI inflation (CPIAUCSL, code 6) on the lagged panel, rescaled so that the population R^2 of the
signal, relative to the innovation, is R2. Benchmark: prevailing (rolling) mean. Candidate: ridge on all
predictors, residualised on the rolling mean. Windows T in {60, 120, 240}; n = all remaining origins.

For each (T, R2, innovation law), reps simulated targets give rejection rates of DM, CW, the corrected test
(plug-in, realised and population centring; Theorems 2-3), and the cross-fitted test, together with the
realised Psi_n, the window-crossover estimate and the diagnostics (operator-norm ratio, Ljung-Box).

Usage: python fredmd_illustration.py path/to/fredmd.csv [reps]
"""
import sys, os, json, math, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mc_paper1 as mc

NMC = 999                                    # Monte Carlo null draws per design


def load_fredmd(path, start='1960-01', end=None):
    import csv
    rows = list(csv.reader(open(path)))
    head = rows[0]; codes = rows[1]
    assert codes[0].lower().startswith('transform'), 'second row must hold the transformation codes'
    dates, data = [], []
    for r in rows[2:]:
        if not r or not r[0]:
            continue
        dates.append(r[0]); data.append([float(x) if x not in ('', 'NA', 'nan') else np.nan for x in r[1:]])
    X = np.array(data); names = head[1:]; tc = [int(float(c)) for c in codes[1:]]
    out = np.full_like(X, np.nan)
    for j, c in enumerate(tc):
        x = X[:, j]
        with np.errstate(invalid='ignore', divide='ignore'):
            if c == 1: y = x
            elif c == 2: y = np.r_[np.nan, np.diff(x)]
            elif c == 3: y = np.r_[np.nan, np.nan, np.diff(x, 2)]
            elif c == 4: y = np.log(x)
            elif c == 5: y = np.r_[np.nan, np.diff(np.log(x))]
            elif c == 6: y = np.r_[np.nan, np.nan, np.diff(np.log(x), 2)]
            elif c == 7: y = np.r_[np.nan, np.nan, np.diff(x[1:] / x[:-1] - 1)]
            else: y = x
        out[:, j] = y
    # dates in FRED-MD are m/d/yyyy
    def ym(d):
        p = d.split('/'); return f"{int(p[2]):04d}-{int(p[0]):02d}"
    ymd = np.array([ym(d) for d in dates])
    keep = (ymd >= start) & ((ymd <= end) if end else True)
    keep[:2] = False                      # the transformations need two lags
    out = out[keep]; ymd = ymd[keep]
    ok = ~np.isnan(out).any(0)
    return out[:, ok], [n for n, k in zip(names, ok) if k], ymd


def build(path, end='2025-09'):
    # the sample ends in 2025-09: October 2025 is missing for 21 series (US federal shutdown)
    Xraw, names, dates = load_fredmd(path, end=end)
    j = names.index('CPIAUCSL')
    infl = Xraw[:, j].copy()
    Xs = (Xraw - Xraw.mean(0)) / Xraw.std(0)
    # signal direction: ridge of inflation on the lagged panel, full sample
    Xl, yl = Xs[:-1], infl[1:] - infl[1:].mean()
    lam = Xl.shape[0] * 1.0
    th = np.linalg.solve(Xl.T @ Xl + lam * np.eye(Xl.shape[1]), Xl.T @ yl)
    return Xs, th, names, dates


def one(rng, X, th, T, r2, innov, z, reps):
    m_all, P = X.shape
    n = m_all - 2 * T - 1
    f = X @ th
    f = f / f.std() * math.sqrt(r2)              # Var(signal) = R2, innovation variance 1
    rows = []
    # the predictor row X[t] is used to forecast y_{t+1}: align as target index = row index + 1
    Xa = X[:-1]; F = f[:-1]
    m = Xa.shape[0]
    t0 = 2 * T
    W = mc.ridge_rows(Xa, t0, T, n, z)
    W2 = mc.ridge_rows(Xa, t0, T, n, z, lag=T)
    ts = np.arange(t0, t0 + n)
    Bw = np.zeros((n, m))
    for i, t in enumerate(ts):
        Bw[i, t - T:t] = 1.0 / T
    W = W - W.sum(1, keepdims=True) * (Bw > 0) / T
    shiftB = np.roll(Bw, -T, axis=1)
    W2 = W2 - W2.sum(1, keepdims=True) * (shiftB > 0) / T
    Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0
    C = Em - Bw
    sq = math.sqrt(n)
    B0 = mc.lq_matrix(C, W, n)
    Psi = (W ** 2).sum(1)
    Z = np.column_stack([np.ones(m), Xa]); Hz = Z @ np.linalg.solve(Z.T @ Z, Z.T); Mz = np.eye(m) - Hz; q = m - Z.shape[1]
    Mx = W2.T @ (2 * C - W); BX = (Mx + Mx.T) / (2 * sq)
    opW = np.linalg.norm(W, 2) ** 2
    g = W @ F; fbar = F[ts] - Bw @ F; mubar = float(np.mean(2 * fbar * g - g ** 2)); g2 = W2 @ F
    muinf = float(np.mean(2 * fbar * g2 - g * g2))
    # Monte Carlo Ljung-Box test given the design: null draws M E*, E* i.i.d. N(0, I); separate stream
    LBnull = mc.lb_stats(Mz @ np.random.default_rng(20261211 + T).standard_normal((m, 999)), 12)
    Bfro2 = (B0 ** 2).sum()
    B0H2 = float(((B0 @ Hz) ** 2).sum())          # tr(H B0^2 H): bias of ||B0 Fhat||^2 is sigma^2 times this

    def lin_part(Y, s2, k3, Bss):
        # linear (signal) part of the plug-in of Theorem realised: 4 s2 (Fhat'B0^2 Fhat - s2 tr(H B0^2 H)) + 4 k3 Fhat'B0 diag(B)
        B0F = B0 @ (Hz @ Y)
        return 4 * s2 * (B0F @ B0F - s2 * B0H2) + 4 * k3 * (B0F @ Bss)

    def tstats(Y):
        # corrected and cross-fitted t-statistics; both are invariant to Y -> mu*1 + s*Y
        e1 = Y[ts] - Bw @ Y; D = W @ Y; e2 = e1 - D
        rres = Mz @ Y; s2 = rres @ rres / q
        _, k4, k3 = mc.pukelsheim(rres, Mz)
        B = B0 + Psi.sum() * (Mz / q) / sq; Bss = np.diag(B)
        dCC = e1 ** 2 - e2 ** 2 + s2 * Psi
        V = 2 * s2 ** 2 * (B ** 2).sum() + k4 * (Bss ** 2).sum() + lin_part(Y, s2, k3, Bss)
        D2 = W2 @ Y; dX = D2 * (2 * e1 - D)
        VX = 2 * s2 ** 2 * (BX ** 2).sum() + k4 * (np.diag(BX) ** 2).sum()
        return sq * dCC.mean() / math.sqrt(max(V, 1e-12)), sq * dX.mean() / math.sqrt(max(VX, 1e-12))

    # Monte Carlo critical values given the design: Gaussian draws at the sharp null (separate stream)
    rmc = np.random.default_rng(20261212 + T)
    MCnull = np.array([tstats(rmc.standard_normal(m)) for _ in range(NMC)])
    Bfull = B0 + Psi.sum() * (Mz / q) / sq
    eig = np.linalg.eigvalsh(Bfull)
    spec = float(np.abs(eig).max() / math.sqrt((Bfull ** 2).sum()))
    for _ in range(reps):
        eps = mc.innovations(rng, m, innov)
        Y = F + eps
        e1 = Y[ts] - Bw @ Y; D = W @ Y; e2 = e1 - D
        rres = Mz @ Y; s2 = rres @ rres / q
        _, k4, k3 = mc.pukelsheim(rres, Mz)
        Q = Mz / q
        B = B0 + Psi.sum() * Q / sq; Bss = np.diag(B)
        dCC = e1 ** 2 - e2 ** 2 + s2 * Psi
        V = 2 * s2 ** 2 * (B ** 2).sum() + k4 * (Bss ** 2).sum() + lin_part(Y, s2, k3, Bss)
        dDM = e1 ** 2 - e2 ** 2; dCW = 2 * e1 * D
        D2 = W2 @ Y; dX = D2 * (2 * e1 - D)
        VX = 2 * s2 ** 2 * (BX ** 2).sum() + k4 * (np.diag(BX) ** 2).sum()
        rr = rres - rres.mean(); ac = [(rr[k:] @ rr[:-k]) / (rr @ rr) for k in range(1, 13)]
        LB = m * (m + 2) * sum(a * a / (m - k) for k, a in enumerate(ac, 1))
        rows.append(dict(DM=sq * dDM.mean() / math.sqrt(max(mc.bartlett(dDM, T), 1e-12)),
                         CW=sq * dCW.mean() / dCW.std(),
                         CC=sq * dCC.mean() / math.sqrt(max(V, 1e-12)),
                         XF=sq * dX.mean() / math.sqrt(max(VX, 1e-12)),
                         mspe=float(dDM.mean()), dcc=float(dCC.mean()), LB=LB,
                         LBp=float((1 + np.sum(LBnull >= LB)) / (len(LBnull) + 1)),
                         CCmc=float((1 + np.sum(MCnull[:, 0] >= sq * dCC.mean() / math.sqrt(max(V, 1e-12)))) / (NMC + 1)),
                         XFmc=float((1 + np.sum(MCnull[:, 1] >= sq * dX.mean() / math.sqrt(max(VX, 1e-12)))) / (NMC + 1)),
                         ratio=float((D ** 2).sum() / max((s2 * Psi).sum(), 1e-12))))
    res = dict(T=T, n=n, kappa=T / n, P=P, c=P / T, z=z, r2=r2, innov=innov, reps=reps,
               Psi=float(Psi.mean()), opW2=float(opW), BF2=float((B0 ** 2).sum()), mubar=mubar, muinf=muinf,
               opratio=float(np.abs(np.linalg.eigvalsh(B0 + Psi.sum() * (Mz / q) / sq)).max() * math.log(m) /
                             math.sqrt((B0 ** 2).sum() * 2)))
    for k in ['DM', 'CW', 'CC', 'XF']:
        v = np.array([r[k] for r in rows]); res[k] = dict(rej5=float((v > mc.ZA).mean()), mean=float(v.mean()), sd=float(v.std()))
    for k in ['mspe', 'dcc', 'ratio']:
        res[k] = float(np.mean([r[k] for r in rows]))
    res['LB_rej5'] = float(np.mean([r['LB'] > 21.026 for r in rows]))            # chi-square(12) critical value
    res['LBmc_rej5'] = float(np.mean([r['LBp'] <= 0.05 for r in rows]))           # Monte Carlo test given the design
    res['CCmc_rej5'] = float(np.mean([r['CCmc'] <= 0.05 for r in rows]))           # corrected test, Monte Carlo critical value
    res['XFmc_rej5'] = float(np.mean([r['XFmc'] <= 0.05 for r in rows]))
    res['spec'] = spec                                                              # ||B||_op / ||B||_F
    res['mc_q95'] = [float(np.quantile(MCnull[:, 0], 0.95)), float(np.quantile(MCnull[:, 1], 0.95))]
    return res

# The study of Section 5.1 is run by run_fredmd.py (one seed per cell, resumable).
