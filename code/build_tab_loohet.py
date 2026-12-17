"""Table tab_loohet.tex (Theorem 5 simulations, Section 4) from results/fredmd/het_final.json, written by het_final.py.
Usage: python build_tab_loohet.py <het_final.json> <tables dir>"""
import json, sys, os
HEAD = r"""\begin{table}[!htbp]\centering
\caption{Heteroskedasticity-robust test off the sharp null}\label{tab:loohet}
\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrlrrrrrrr}
\toprule
 & & & & & & & \multicolumn{2}{c}{$D_n$} & \multicolumn{3}{c}{$\hat V^{\mathrm{xf}}_n$} & sharp-null \\
\cmidrule(lr){8-9}\cmidrule(lr){10-12}\cmidrule(lr){13-13}
Rows & $T$ & $n$ & $R^2$ & $\gamma$ & $\varepsilon$ & linear share & mean$/V^\dagger$ & rej.\ (\%) & mean$/V^\dagger$ & $\le0$ (\%) & rej.\ (\%) & rej.\ (\%) \\
\midrule"""
FOOT = r"""\bottomrule
\end{tabular}}
\begin{minipage}{\textwidth}\footnotesize\raggedright\smallskip
\emph{Notes.} Statistic: $S_n$, the NC differential summed over origins with each squared target in the correction replaced by its leave-one-out proxy $y_s\hat e_s/M_{ss}$ (Theorem~\ref{thm:loohet}); $V^\dagger_n$ its conditional variance. $D_n$: the fold-free variance estimator; $\hat V^{\mathrm{xf}}_n$: the four-fold estimator; mean$/V^\dagger$: average over draws relative to $V^\dagger_n$; $\le0$: share of draws with a non-positive estimate. Ridge with $z=0.5$ (Gaussian rows, $P=T/2$) or $z=1$ (FRED-MD predictors, sample ending 2019:12, $P=121$) against the rolling mean; $Z$ is the constant and the predictors, four folds by date modulo four. The signal is a fixed linear combination of the predictors with mean $0.3$ and the stated $R^2$; $R^2=0$ is the sharp null with $f^0=0$. $\sigma_s^2\propto\exp(\gamma h_s)$ with $h$ the first predictor (Gaussian) or the first principal component (FRED-MD), standardised. $D_n$ uses $\vartheta=0$. ``Linear share'' is $4\sum_s\sigma_s^2\phi_s^2/V^\dagger_n$. Rejection rates are one-sided at the 5 percent level for the statistic centred at the realised estimand $n\bar\mu_n$, with $t_n=-\infty$ when the variance estimate is not positive; ``sharp-null'' studentises by $2\sum_{r\neq s}\tilde A_{n,rs}^2y_r^2y_s^2$. 1{,}000 innovation draws per row, conditional on the design.
\end{minipage}
\end{table}
"""
d = json.load(open(sys.argv[1]))
rows = []
for r in d:
    rows.append(' & '.join([
        'Gaussian' if r['design'].startswith('Gaussian') else 'FRED-MD',
        str(r['T']), str(r['n']), f"{r['r2']:g}", f"{r['gam']:g}",
        '$N$' if r['innov'] == 'normal' else '$t_5$',
        f"{r['Lshare']:.2f}", f"{r['ED']:.2f}", f"{100 * r['rejD']:.1f}",
        f"{r['EVx']:.2f}", f"{100 * r['negVx']:.1f}", f"{100 * r['rejVx']:.1f}", f"{100 * r['rejV0']:.1f}"]) + r' \\')
open(os.path.join(sys.argv[2], 'tab_loohet.tex'), 'w').write(HEAD + '\n' + '\n'.join(rows) + '\n' + FOOT)
