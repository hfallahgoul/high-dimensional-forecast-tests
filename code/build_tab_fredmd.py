"""Table tab_fredmd.tex (Section 5.1) from results/fredmd/fredmd_illustration_mc_v2.json (per-cell seeds).
Usage: python build_tab_fredmd.py <json> <out tex>"""
import json, sys
d = json.load(open(sys.argv[1]))
rows = [r"\begin{tabular}{rrlcccccccccc}\toprule",
        r" & & & & & & & \multicolumn{2}{c}{NC} & \multicolumn{2}{c}{Cross-fit} & \multicolumn{2}{c}{Ljung--Box}\\"
        r"\cmidrule(lr){8-9}\cmidrule(lr){10-11}\cmidrule(lr){12-13}",
        r"$T$ & $R^2$ & & $\bar\mu_n$ & MSPE gain & DM & CW & $N(0,1)$ & MC & $N(0,1)$ & MC & $\chi^2$ & MC\\\midrule"]
prev = None
for c in d['cells']:
    if prev is not None and c['T'] != prev:
        rows.append(r"\addlinespace")
    if c['T'] != prev:
        rows.append(r"\multicolumn{13}{l}{\emph{$T=%d$: $n=%d$, $\kappa=%.2f$, $P/T=%.2f$, $\rho_n=%.2f$; MC critical values %.2f and %.2f}}\\"
                    % (c['T'], c['n'], c['kappa'], c['c'], c['spec'], c['mc_q95'][0], c['mc_q95'][1]))
    prev = c['T']
    inn = '$N$' if c['innov'] == 'normal' else '$t_5$'
    rows.append(f"{c['T']} & {c['r2']:.2f} & {inn} & {c['mubar']:.3f} & {c['mspe']:+.3f} & "
                f"{c['DM']['rej5']:.3f} & {c['CW']['rej5']:.3f} & {c['CC']['rej5']:.3f} & {c['CCmc_rej5']:.3f} & "
                f"{c['XF']['rej5']:.3f} & {c['XFmc_rej5']:.3f} & {c['LB_rej5']:.3f} & {c['LBmc_rej5']:.3f}\\\\")
rows.append(r"\bottomrule\end{tabular}")
open(sys.argv[2], 'w').write('\n'.join(rows) + '\n')

# summary ranges for the text
null = [c for c in d['cells'] if c['r2'] == 0]
alt = [c for c in d['cells'] if c['r2'] > 0]
def rng(cells, f): v = [f(c) for c in cells]; return round(min(v), 3), round(max(v), 3)
print('null CC N(0,1)', rng(null, lambda c: c['CC']['rej5']), 'mean t', rng(null, lambda c: c['CC']['mean']), 'sd t', rng(null, lambda c: c['CC']['sd']))
print('null CC MC  gauss', rng([c for c in null if c['innov']=='normal'], lambda c: c['CCmc_rej5']), ' t5', rng([c for c in null if c['innov']=='t5'], lambda c: c['CCmc_rej5']))
print('null XF N', rng(null, lambda c: c['XF']['rej5']), 'XF MC gauss', rng([c for c in null if c['innov']=='normal'], lambda c: c['XFmc_rej5']), 't5', rng([c for c in null if c['innov']=='t5'], lambda c: c['XFmc_rej5']))
print('null CW', rng(null, lambda c: c['CW']['rej5']), 'DM', rng(null, lambda c: c['DM']['rej5']))
print('LB chi2 all', rng(d['cells'], lambda c: c['LB_rej5']), 'LB MC all', rng(d['cells'], lambda c: c['LBmc_rej5']), 'LB MC t5', rng([c for c in d['cells'] if c['innov']=='t5'], lambda c: c['LBmc_rej5']))
print('ratio null', rng(null, lambda c: c['ratio']), 'ratio max', max(c['ratio'] for c in d['cells']))
for c in d['cells']:
    if c['r2'] in (0.1,) or (c['T']==240 and c['r2']==0.05):
        print(c['T'], c['r2'], c['innov'], 'mubar', round(c['mubar'],3), 'mspe', round(c['mspe'],3), 'Psi', round(c['Psi'],3), 'DM', c['DM']['rej5'], 'CW', c['CW']['rej5'], 'CC', c['CC']['rej5'], 'CCmc', c['CCmc_rej5'], 'XF', c['XF']['rej5'])
print('spec by T', sorted({(c['T'], round(c['spec'],3), tuple(round(x,2) for x in c['mc_q95'])) for c in d['cells']}))
