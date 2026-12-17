"""Tables from sim_revision.py output (results/revision/rev_<BLOCK>_<i>.json):
tab_fixedk.tex (block G), tab_opnorm.tex (block O), tab_joint.tex (block J), tab_tunedpower.tex (block U).
Usage: python build_tab_revision.py <rev_results dir> <tables dir>"""
import json, glob, sys, os
src, dst = sys.argv[1], sys.argv[2]
L = lambda b: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(src, f'rev_{b}_*.json')))]
f3 = lambda x: f'{x:.3f}'
# G
G = L('G')
if G:
    rows = []
    for kap in [0.5, 1.0]:
        for d in [g for g in G if g['cfg']['kappa'] == kap]:
            c, r = d['cfg'], d['rej']
            rows.append(f"{kap:g} & {c['T']} & {c['n']} & {d['rho_mean']:.2f} & {d['V_ratio']:.2f} & {f3(r['nc'])} & {f3(r['nc_hac'])} & {f3(r['nc_hac_fixedb'])} & {f3(r['nck'])} & {f3(r['nck_hac'])} & {f3(r['nck_hac_fixedb'])} \\\\")
        rows.append('\\addlinespace')
    tex = r"""\begin{tabular}{rrrrrcccccc}\toprule
 & & & & & \multicolumn{3}{c}{$\hat\sigma^2$ estimated} & \multicolumn{3}{c}{$\sigma^2$ known}\\\cmidrule(lr){6-8}\cmidrule(lr){9-11}
$\kappa$ & $T$ & $n$ & $\rho_n$ & $\E\hat V_n/\Var$ & Plug-in & HAC, $N(0,1)$ & HAC, fixed-$b$ & Plug-in & HAC, $N(0,1)$ & HAC, fixed-$b$\\\midrule
""" + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\n"
    open(os.path.join(dst, 'tab_fixedk.tex'), 'w').write(tex)
# O
O = L('O')
if O:
    lab = {'gauss': '$N(0,I)$', 'mean1': '$1+N(0,I)$', 't3': 'standardised $t(3)$'}
    rows = []
    for f in ['gauss', 'mean1', 't3']:
        ds = sorted([d for d in O if d['cfg']['feat'] == f], key=lambda d: d['cfg']['T'])
        cells = [f"{d['op_q'][1]:.2f} [{d['op_q'][0]:.2f}, {d['op_q'][2]:.2f}]" for d in ds]
        br = f"{min(d['block_ratio'][0] for d in ds):.2f}--{max(d['block_ratio'][1] for d in ds):.2f}"
        ps = f"{min(d['op_over_psi'] for d in ds):.1f}--{max(d['op_over_psi'] for d in ds):.1f}"
        rows.append(f"{lab[f]} & " + " & ".join(cells) + f" & {br} & {ps} \\\\")
    tex = r"""\begin{tabular}{lccccccc}\toprule
Feature rows & $T=20$ & $40$ & $80$ & $160$ & $320$ & Block ratio & $\|W\|_{\op}^2/\hPsi_n$\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n"
    open(os.path.join(dst, 'tab_opnorm.tex'), 'w').write(tex)
# J
J = L('J')
if J:
    rows = []
    for d in sorted(J, key=lambda d: d['cfg']['omit_rho']):
        g = d['p_rej_given_pass']
        rows.append(f"{d['cfg']['omit_rho']:g} & {f3(d['p_rej'])} & {f3(d['p_flag'])} & {f3(d['p_rej_and_flag'])} & {f3(d['p_rej_and_pass'])} & {f3(g) if g is not None else '--'} \\\\")
    tex = r"""\begin{tabular}{rccccc}\toprule
$\rho_u$ & NC rejects & LB flags & Rejects and flagged & Rejects and passes & Rejects given pass\\\midrule
""" + "\n".join(rows) + "\n\\bottomrule\\end{tabular}\n"
    open(os.path.join(dst, 'tab_joint.tex'), 'w').write(tex)
# U
U = L('U')
if U:
    pl = {'fixed': 'fixed, $z=0.5$', 'oracle': 'oracle, $z=c/R^2$', 'gcv': 'GCV, lagged block'}
    rows = []
    for c in [0.5, 1.0]:
        for r2 in [0.05, 0.1, 0.2]:
            for pen in ['fixed', 'oracle', 'gcv']:
                ds = [d for d in U if d['cfg']['c'] == c and d['cfg']['r2'] == r2 and d['cfg']['pen'] == pen]
                if not ds: continue
                d = ds[0]
                rows.append(f"{c:g} & {r2:g} & {pl[pen]} & {d.get('z_mean', d.get('z')):.2f} & {d['Psi']:.3f} & {d['mubar']:.3f} & {d['mspe_gap']:.3f} & {f3(d['rej']['NC'])} & {f3(d['rej']['CW'])} & {f3(d['rej']['DM'])} \\\\")
            rows.append('\\addlinespace')
    tex = r"""\begin{tabular}{rrlrrrrccc}\toprule
$P/T$ & SNR & Penalty & $\bar z$ & $\hPsi_n$ & $\bar\mu_n$ & MSPE gap & NC & CW & DM\\\midrule
""" + "\n".join(rows[:-1]) + "\n\\bottomrule\\end{tabular}\n"
    open(os.path.join(dst, 'tab_tunedpower.tex'), 'w').write(tex)
print('ok', len(G), len(O), len(J), len(U))
