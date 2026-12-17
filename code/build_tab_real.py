"""Table tab_real.tex (Section 5.2) from results/fredmd/real_targets.json, real_targets_pre2020.json
and real_targets_diag.json (design diagnostics: K, leverage, Gaussian skewness of the quadratic part).
Usage: python build_tab_real.py <results/fredmd dir> <tables dir>"""
import json
import sys
from pathlib import Path
R = Path(sys.argv[1])
full = json.loads((R / 'real_targets.json').read_text()); pre = json.loads((R / 'real_targets_pre2020.json').read_text())
diag = {(d['target'], d['end'], d['T']): d for d in json.loads((R / 'real_targets_diag.json').read_text())}
order = ['CPIAUCSL', 'INDPRO', 'UNRATE', 'PAYEMS']
short = {'CPIAUCSL': 'CPI inflation', 'INDPRO': 'Industrial production', 'UNRATE': 'Unemployment rate', 'PAYEMS': 'Payroll employment'}
def fmtp(p): return f'{p:.3f}'          # with 999 draws the smallest attainable p-value is 0.001
def rows(d):
    out = []
    for tg in order:
        for i, c in enumerate(sorted([x for x in d if x['target'] == tg], key=lambda x: x['T'])):
            g = diag[(tg, c['end'], c['T'])]
            name = short[tg] if i == 0 else ''
            out.append(f"{name} & {c['T']} & {c['n']} & {c['Psi']:.2f} & {c['sys_gain']/c['sigma2']:.2f} & {c['mse_gain']/c['sigma2']:.2f} & {c['ratio']:.1f} & {c['tDM']:.2f} & {c['tCW']:.2f} & {c['tNC']:.2f} & {fmtp(c['pNC_mc'])} & {c['tXF']:.2f} & {fmtp(c['pLB_mc'])} & {c['spec']:.2f} & {g['skew']:.2f} \\\\")
        out.append('\\addlinespace')
    return out[:-1]
nc = 15
tex = (r"""\begin{tabular}{lrrrrrrrrrrrrrr}\toprule
Target & $T$ & $n$ & $\hPsi_n$ & Sys. & MSE & $\mathcal R$ & DM & CW & NC & $p^{\mathrm{sharp}}_{\mathrm{MC}}$ & Cross-fit & LB $p_{\mathrm{MC}}$ & $\rho_n$ & Skew\\\midrule
\multicolumn{%d}{l}{\emph{Panel A. Sample 1960:01--2025:09}}\\
""" % nc + "\n".join(rows(full)) + r"""
\addlinespace
\multicolumn{%d}{l}{\emph{Panel B. Sample 1960:01--2019:12}}\\
""" % nc + "\n".join(rows(pre)) + "\n\\bottomrule\\end{tabular}\n")
(Path(sys.argv[2]) / 'tab_real.tex').write_text(tex)
print('wrote tables/tab_real.tex')
