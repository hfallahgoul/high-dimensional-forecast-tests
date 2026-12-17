"""Check of Theorem thm:hetrobust (Section 4.6): exact centring and size of the
weighted (zero-diagonal) corrected statistic with the plug-in
Vhat = 2 sum_{r!=s} B_rs^2 y_r^2 y_s^2, at the sharp null, under heteroskedasticity
sigma_s^2 ∝ exp(gamma * x_{s,1}).  Designs are held fixed (inference is conditional
on the design); 4 designs x 2000 innovation draws per cell.  Ridge penalty zT, z = 1.
Columns: standardised mean of the statistic, E[Vhat]/V, Var/V, one- and two-sided
rejection at 5%, mean t, standardised bias of the scalar correction.
Seeds are deterministic (crc32 of the cell key). The numbers quoted in the draft
came from a first run seeded by Python's per-process hash, so a rerun reproduces
them up to Monte Carlo error, not digit for digit.
Usage: python het_robust_check.py  ->  results/het/het_robust_check.json
"""
import numpy as np, json, os, zlib

def build(rng, T, kappa, P, z, gamma, bench):
    n = int(round(T / kappa)); m = n + T
    X = rng.standard_normal((m, P))
    s2 = np.exp(gamma * X[:, 0]); s2 /= s2.mean()
    B = np.zeros((m, m)); Psi = np.zeros(n)
    for i in range(n):
        t = T + i; W = X[t - T:t]
        if bench == 'mean':
            mu = W.mean(0); Wc = W - mu; xt = X[t] - mu
        else:
            Wc = W; xt = X[t]
        a = np.zeros(m); a[t - T:t] = Wc @ np.linalg.solve(Wc.T @ Wc + z * T * np.eye(P), xt)
        b = np.zeros(m)
        if bench == 'mean':
            b[t - T:t] = 1.0 / T
        Psi[i] = a @ a
        M = np.outer(a, a) + np.outer(a, b) + np.outer(b, a)   # d_t = 2 y_t Delta_t - Y'MY
        B[t, :] += a; B[:, t] += a
        B -= M
    Bw = B.copy(); np.fill_diagonal(Bw, 0.0)
    return n, m, s2, B, Bw, Psi

def cell(T, kappa, P_T, gamma, bench, innov, designs=4, reps=2000, seed=0):
    rng = np.random.default_rng(seed); out = []
    for d in range(designs):
        n, m, s2, B, Bw, Psi = build(rng, T, kappa, int(P_T * T), 1.0, gamma, bench)
        E = rng.standard_normal((reps, m)) if innov == 'normal' else rng.standard_t(5, (reps, m)) / np.sqrt(5 / 3)
        Y = E * np.sqrt(s2)
        S = np.einsum('ri,ij,rj->r', Y, Bw, Y)
        Y2 = Y ** 2
        Vhat = 2 * np.einsum('ri,ij,rj->r', Y2, Bw ** 2, Y2)
        Vtrue = 2 * s2 @ (Bw ** 2) @ s2
        t = S / np.sqrt(np.maximum(Vhat, 1e-300))
        Ss = np.einsum('ri,ij,rj->r', Y, B, Y) + Y2.mean(1) * Psi.sum()
        out.append((S.mean() / np.sqrt(Vtrue), Vhat.mean() / Vtrue, S.var() / Vtrue,
                    (t > 1.645).mean(), (np.abs(t) > 1.96).mean(), t.mean(),
                    Ss.mean() / np.sqrt(Vtrue)))
    return np.array(out).mean(0)

if __name__ == '__main__':
    rows = []
    for bench in ['zero', 'mean']:
        for gamma in [0.0, 1.0, 2.0]:
            for innov in ['normal', 't5']:
                for (T, kappa, P_T) in [(120, .5, .5), (120, .1, .5), (60, .5, .25)]:
                    r = cell(T, kappa, P_T, gamma, bench, innov,
                             seed=zlib.crc32(repr((bench, gamma, innov, T, kappa)).encode()))
                    rows.append((bench, gamma, innov, T, kappa, P_T, *map(float, r)))
                    print(bench, gamma, innov, T, kappa, P_T, np.round(r, 3), flush=True)
    os.makedirs('het_check', exist_ok=True)
    json.dump(rows, open('results/het/het_robust_check.json', 'w'))
