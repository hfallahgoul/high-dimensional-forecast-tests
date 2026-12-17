"""Build the LaTeX tables of Section 6 from results/mc/mc_<block>_<cell>.json. Prints each table and writes
tables/<name>.tex. Usage: python mc_tables.py [results/mc] [tables]"""
import json, glob, os, sys
from collections import defaultdict

src = sys.argv[1] if len(sys.argv) > 1 else 'results/mc'
outd = sys.argv[2] if len(sys.argv) > 2 else 'tables'
os.makedirs(outd, exist_ok=True)
R = defaultdict(list)
for f in sorted(glob.glob(os.path.join(src, 'mc_*.json'))):
    d = json.load(open(f)); R[d['cfg']['block']].append(d)


def r(x, k='rej5'):
    return f"{x[k]:.3f}"


def find(block, **kw):
    out = [d for d in R[block] if all(d['cfg'].get(k) == v for k, v in kw.items())]
    return out[0] if out else None


FEAT = dict(gauss='Gaussian', ar9='AR(1), $\\rho=0.9$', t5='$t(5)$ entries', rff='Random Fourier')
tables = {}

# ---- S1: sharp null, normal innovations
L = []
L.append(r"\begin{tabular}{llcccccccc}\toprule")
L.append(r" & & \multicolumn{4}{c}{$\kappa=0.1$} & \multicolumn{4}{c}{$\kappa=1$}\\")
L.append(r"\cmidrule(lr){3-6}\cmidrule(lr){7-10}")
L.append(r"Feature rows & $P/T$ & NC, plug-in & NC, HAC & Cross-fit, plug-in & CW & NC, plug-in & NC, HAC & Cross-fit, plug-in & CW\\\midrule")
for feat in ['gauss', 'ar9', 't5', 'rff']:
    for c in [0.5, 1.0, 2.0]:
        row = [FEAT[feat] if c == 0.5 else '', f"{c:g}"]
        for kap in [0.1, 1.0]:
            d = find('S', feat=feat, innov='normal', c=c, kappa=kap)
            if d is None:
                row += ['--'] * 4; continue
            row += [r(d['res']['CCp']), r(d['res']['CCh']), r(d['res']['XFp']), r(d['res']['CW'])]
        L.append(' & '.join(row) + r'\\')
    L.append(r'\addlinespace')
L[-1] = r'\bottomrule\end{tabular}'
tables['tab_sharp'] = '\n'.join(L)

# ---- S2: innovation laws, range over feature rows and P/T
L = [r"\begin{tabular}{lccccccc}\toprule",
     r" & & \multicolumn{3}{c}{NC, plug-in} & \multicolumn{3}{c}{NC, HAC}\\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r"Innovations & Cells & $\kappa=0.1$ & $0.5$ & $1$ & $\kappa=0.1$ & $0.5$ & $1$\\\midrule"]
for inn, lab in [('normal', 'Normal'), ('t5', '$t(5)$'), ('skew', 'Centred exponential')]:
    row = [lab, '12']
    for key in ['CCp', 'CCh']:
        for kap in [0.1, 0.5, 1.0]:
            v = [d['res'][key]['rej5'] for d in R['S'] if d['cfg']['innov'] == inn and d['cfg']['kappa'] == kap]
            row.append(f"{min(v):.3f}--{max(v):.3f}" if v else '--')
    L.append(' & '.join(row) + r'\\')
L.append(r'\bottomrule\end{tabular}')
tables['tab_innov'] = '\n'.join(L)

# ---- P1: boundary of H0 (spanned signal, regression variance)
L = [r"\begin{tabular}{llllcccccc}\toprule",
     r"Rows & Innov. & $P/T$ & $\kappa$ & NC, realised & NC, population & NC, HAC & CW & DM & $\hPsi_n$\\\midrule"]
for feat in ['gauss', 'ar9']:
    for inn in ['normal', 't5']:
        for c in [0.5, 1.0]:
            for kap in [0.1, 0.5]:
                d = find('P', feat=feat, innov=inn, c=c, kappa=kap, kind='boundary')
                if d is None:
                    continue
                q = d['res']
                L.append(' & '.join([FEAT[feat], 'normal' if inn == 'normal' else '$t(5)$', f"{c:g}", f"{kap:g}",
                                     r(q['CCp_real']), r(q['CCp']), r(q['CCh']), r(q['CW']), r(q['DM']), f"{q['Psi']:.2f}"]) + r'\\')
L.append(r'\bottomrule\end{tabular}')
tables['tab_boundary'] = '\n'.join(L)

# ---- P2: power, Gaussian rows, normal innovations
L = [r"\begin{tabular}{llcccccccc}\toprule",
     r"$P/T$ & $\kappa$ & $R^2$ & $\bar\mu_n$ & MSPE gap & DM & CW & NC & Cross-fit & $\hPsi_n$\\\midrule"]
for c in [0.5, 1.0]:
    for kap in [0.1, 0.5]:
        for r2 in [0.02, 0.05, 0.1, 0.2]:
            d = find('P', feat='gauss', innov='normal', c=c, kappa=kap, kind='alt', r2=r2)
            if d is None:
                continue
            q = d['res']
            L.append(' & '.join([f"{c:g}", f"{kap:g}", f"{r2:g}", f"{q['mubar']:.3f}", f"{q['mspe_gap']:.3f}",
                                 r(q['DM']), r(q['CW']), r(q['CCp']), r(q['XFp']), f"{q['Psi']:.2f}"]) + r'\\')
        L.append(r'\addlinespace')
L[-1] = r'\bottomrule\end{tabular}'
tables['tab_power'] = '\n'.join(L)

# ---- V, H, R, T
L = [r"\begin{tabular}{lcccccc}\toprule",
     r"Omitted predictor & NC & Cross-fit & CW & DM & Ljung--Box flag & $\mathcal R$\\\midrule"]
for d in sorted(R['V'], key=lambda d: d['cfg']['omit_rho']):
    q = d['res']
    L.append(' & '.join([f"AR(1), $\\rho_u={d['cfg']['omit_rho']:g}$", r(q['CCp']), r(q['XFp']), r(q['CW']), r(q['DM']),
                         f"{q.get('LBp', q['LB'])['rej5']:.3f}", f"{q['ratio']:.2f}"]) + r'\\')
L.append(r'\bottomrule\end{tabular}')
tables['tab_omit'] = '\n'.join(L)

L = [r"\begin{tabular}{lccccc}\toprule",
     r"$\gamma$ & Scalar, plug-in & Scalar, HAC & Weighted, HAC & Cross-fit, plug-in & $\mathcal R$\\\midrule"]
for d in sorted(R['H'], key=lambda d: d['cfg']['het']):
    q = d['res']
    L.append(' & '.join([f"{d['cfg']['het']:g}", r(q['CCp']), r(q['CCh']), r(q['CCw']), r(q['XFp']), f"{q['ratio']:.2f}"]) + r'\\')
L.append(r'\bottomrule\end{tabular}')
tables['tab_het'] = '\n'.join(L)

L = [r"\begin{tabular}{llcccccc}\toprule",
     r"Rows & $P/T$ & \multicolumn{3}{c}{NC, plug-in} & \multicolumn{3}{c}{Cross-fit, plug-in}\\",
     r"\cmidrule(lr){3-5}\cmidrule(lr){6-8}",
     r" & & $\kappa=0.1$ & $0.5$ & $1$ & $\kappa=0.1$ & $0.5$ & $1$\\\midrule"]
for feat in ['gauss', 'ar9']:
    for c in [0.5, 2.0]:
        row = [FEAT[feat] if c == 0.5 else '', f"{c:g}"]
        for key in ['CCp', 'XFp']:
            for kap in [0.1, 0.5, 1.0]:
                d = find('R', feat=feat, c=c, kappa=kap)
                row.append(r(d['res'][key]) if d else '--')
        L.append(' & '.join(row) + r'\\')
L.append(r'\bottomrule\end{tabular}')
tables['tab_mean'] = '\n'.join(L)

L = [r"\begin{tabular}{rlcccc}\toprule",
     r"$T$ & $P/T$ & \multicolumn{2}{c}{Lagged block} & \multicolumn{2}{c}{In window}\\",
     r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
     r" & & Plug-in & mean $t$ & Plug-in & mean $t$\\\midrule"]
for T in [20, 40, 80]:
    for c in [0.5, 1.5]:
        a = find('T', T=T, c=c, tune='lagged'); b = find('T', T=T, c=c, tune='inwindow')
        row = [str(T), f"{c:g}"]
        for d in [a, b]:
            row += [r(d['res']['CCp']), f"{d['res']['CCp']['mean']:+.2f}"] if d else ['--', '--']
        L.append(' & '.join(row) + r'\\')
L.append(r'\bottomrule\end{tabular}')
tables['tab_tune'] = '\n'.join(L)

for k, v in tables.items():
    open(os.path.join(outd, k + '.tex'), 'w').write(v + '\n')
    print('%%%%', k); print(v)
print('cells:', {k: len(v) for k, v in R.items()})
