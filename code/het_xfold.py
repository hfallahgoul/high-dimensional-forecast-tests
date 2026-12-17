"""Cross-fitted heteroskedasticity-robust corrected statistic (Paper 1, Section 4.6, Theorem xfhet).

Zero-diagonal statistic S = Y'AY with
    A = R + diag(w) - sym( sum_s w_s e_s h_s' ),   w_s = -R_ss,
where R is the raw loss-differential form (Y'RY = sum_t e1^2 - e2^2) and h_s' Y = fhat_s^{(c(s))} is the fitted value
of date s from the regression of Y on Z over fold c(s) != fold(s). Under spanning (F = Z gamma) and independent,
heteroskedastic innovations: E[S|D] = F'AF (realised estimand), Var(S|D) = 4 sum_s s2_s (AF)_s^2 + 2 sum_{r!=s} A_rs^2 s2_r s2_s,
and Vhat = Lhat + Qhat below is exactly unbiased for it (four folds, role-averaged).
"""
import itertools, math
import numpy as np

NF = 4


def folds_setup(Z, fold, nf=NF):
    m = Z.shape[0]; Hs = []
    for j in range(nf):
        idx = np.where(fold == j)[0]; Zj = Z[idx]
        G = Z @ np.linalg.solve(Zj.T @ Zj, Zj.T)
        H = np.zeros((m, m)); H[:, idx] = G; Hs.append(H)
    return Hs


def corrected_matrix(R, fold, Hs, nf=NF):
    m = R.shape[0]; w = -np.diag(R).copy(); c = (fold + 1) % nf
    Hrow = np.vstack([Hs[c[s]][s] for s in range(m)])
    Cm = np.diag(w) - w[:, None] * Hrow
    return R + 0.5 * (Cm + Cm.T)


def stat_parts(Y, A, fold, Hs, nf=NF):
    """Returns S = Y'AY, Lhat, Qhat (role-averaged, each exactly unbiased)."""
    m = len(Y); S = Y @ A @ Y
    Fh = np.vstack([H @ Y for H in Hs])                 # fitted values from each fold
    sig = Y[None, :] * (Y[None, :] - Fh)               # unbiased for sigma_s^2 when s not in fold j
    AF = Fh @ A
    L = 0.0
    for kk in range(nf):
        ii = np.where(fold == kk)[0]; o = [j for j in range(nf) if j != kk]; acc = 0.0
        for c1 in o:
            ab = [j for j in o if j != c1]
            acc += np.sum(sig[c1, ii] * AF[ab[0], ii] * AF[ab[1], ii])
        L += 4 * acc / 3
    A2 = A ** 2; Q = 0.0
    for kr in range(nf):
        ir = np.where(fold == kr)[0]
        for ks in range(nf):
            js = np.where(fold == ks)[0]; rest = [j for j in range(nf) if j not in (kr, ks)]
            prs = list(itertools.permutations(rest, 2))
            Q += sum(sig[cr, ir] @ A2[np.ix_(ir, js)] @ sig[cs, js] for cr, cs in prs) / len(prs)
    return S, L, 2 * Q


def true_var(A, F, s2):
    AF = A @ F
    return 4 * np.sum(s2 * AF ** 2) + 2 * (s2 @ (A ** 2) @ s2)
