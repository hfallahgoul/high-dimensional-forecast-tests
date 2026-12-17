"""Design diagnostics for Table 12 (Section 5.2): K, residual degrees of freedom, largest leverage of the
variance regression, Gaussian skewness 2*sqrt(2)*tr(B^3)/||B||_F^3 of the quadratic part, largest eigenvalue
share, and the estimated linear share of the variance. Same design as real_targets.py.
Usage: python real_targets_diag.py <fredmd csv> <out json>"""
import sys, os, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fredmd_illustration as fi, mc_paper1 as mc, real_targets as rt
csv, outp = sys.argv[1], sys.argv[2]
out = []
for end in ['2025-09', '2019-12']:
    Xraw, names, dates = fi.load_fredmd(csv, end=end)
    for tgt, grp, label in rt.TARGETS:
        j = names.index(tgt); keep = [k for k, nm in enumerate(names) if nm not in rt.GROUPS[grp]]
        X = Xraw[:, keep]; Xs = (X - X.mean(0)) / X.std(0); y = Xraw[:, j].copy()
        for T in [60, 120, 240]:
            Xa = Xs[:-1]; Y = y[1:].copy(); m, P = Xa.shape; n = m - 2*T; t0 = 2*T
            W = mc.ridge_rows(Xa, t0, T, n, 1.0); ts = np.arange(t0, t0+n)
            Bw = np.zeros((n, m))
            for i, t in enumerate(ts): Bw[i, t-T:t] = 1.0/T
            W = W - W.sum(1, keepdims=True)*(Bw > 0)/T
            Em = np.zeros((n, m)); Em[np.arange(n), ts] = 1.0; C = Em - Bw
            B0 = mc.lq_matrix(C, W, n); Psi = (W**2).sum(1)
            Z = np.column_stack([np.ones(m), Xa]); Hz = Z @ np.linalg.solve(Z.T@Z, Z.T); Mz = np.eye(m)-Hz; K = Z.shape[1]; q = m-K
            Bf = B0 + Psi.sum()*(Mz/q)/math.sqrt(n)
            ev = np.linalg.eigvalsh(Bf); skew = 2*math.sqrt(2)*np.sum(ev**3)/np.sum(ev**2)**1.5
            rres = Mz@Y; s2 = rres@rres/q; l = 2*B0@(Hz@Y)
            V = 2*s2**2*np.sum(ev**2) + s2*(l@l)
            out.append(dict(target=tgt, end=end, T=T, n=n, m=m, K=K, K_over_m=K/m, dfres=q, maxlev=float(Hz.diagonal().max()),
                            skew=float(skew), top_ev_share=float(np.max(ev**2)/np.sum(ev**2)),
                            lin_share=float(s2*(l@l)/V), max_lin_infl=float(np.max(l**2)*s2/V), sigma2=float(s2)))
json.dump(out, open(outp, 'w'), indent=1)
