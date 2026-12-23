# Replication files for "Noise-Corrected Tests for High-Dimensional Forecasting Models"

Hasan Fallahgoul, School of Mathematics and Centre for Quantitative Finance and Investment Strategies,
Monash University.

Paper: https://ssrn.com/abstract=7610138. Companion paper, for benchmarks that regress on lags of the target:
"Testing High-Dimensional Forecasts against Autoregressive Benchmarks", https://ssrn.com/abstract=7856521
(code: https://github.com/hfallahgoul/ar-benchmark-forecast-tests). The test is implemented in the Python package
[nctest](https://github.com/hfallahgoul/nctest) (`pip install nctest`).

This repository reproduces every table and figure of the paper. Each one can be rebuilt in about a minute
from the saved simulation output in `results/`, or regenerated from scratch.

## Quick start

```
pip install -r requirements.txt
make tables      # rebuild all tables (tables/) and figures (figures/) from results/
make check       # compare the rebuilt tables, file by file, with the versions in the paper (paper_tables/)
```

`make check` prints `same` for every table when the replication is exact.

To regenerate the results themselves:

```
make simulations   # Section 4 Monte Carlo (many hours on one core; cells can be run in parallel)
make fredmd        # Sections 2.4 and 5; needs the FRED-MD file, see data/README.md
make all           # both, then tables and check
```

Every Monte Carlo cell draws from a generator seeded by its own configuration (a CRC32 of the cell's
settings, or a fixed per-cell seed), so cells can be run in any order or in parallel. A rerun reproduces the
saved JSON to floating-point precision on the package versions in `requirements.txt`.

## Where each table and figure comes from

| Paper | Content | Produced by | Saved results | Built by |
|---|---|---|---|---|
| Figure 1 | Gain, noise cost and three tests by window length | `run_example71.py`, `run_example71_boundary.py` | `results/fredmd/example71*.json` | `make_figures.py` |
| Figure 2 | Extreme FRED-MD rows and the noise load | `fredmd_rows.py` | `results/fredmd/fredmd_rows.json` | `make_figures.py` |
| Table 1 | Which result tests which null | text of the paper | — | — |
| Table 2 | Size at the sharp null | `mc_paper1.py S` | `results/mc/mc_S_*.json` | `mc_tables.py` |
| Table 3 | Size by innovation law | `mc_paper1.py S` | `results/mc/mc_S_*.json` | `mc_tables.py` |
| Table 4 | Fixed window-to-sample ratio, growing sample | `sim_revision.py G` | `results/revision/rev_G_*.json` | `build_tab_revision.py` |
| Table 5 | Boundary of the composite null | `mc_paper1.py P`; calibration check `boundary_calibration.py` | `results/mc/mc_P_*.json` | `mc_tables.py` |
| Table 6 | Power | `mc_paper1.py P` | `results/mc/mc_P_*.json` | `mc_tables.py` |
| Table 7 | Power with fixed, optimal and cross-validated penalties | `sim_revision.py U` | `results/revision/rev_U_*.json` | `build_tab_revision.py` |
| Table 8 | Rejections and diagnostic flags in the same samples | `sim_revision.py J` | `results/revision/rev_J_*.json` | `build_tab_revision.py` |
| Table 9 | An omitted predictor | `run_blockV.py` | `results/mc/mc_V_*.json` | `mc_tables.py` |
| Table 10 | Heteroskedastic innovations at the sharp null | `mc_paper1.py H` | `results/mc/mc_H_*.json` | `mc_tables.py` |
| Table 11 | Heteroskedasticity-robust test off the sharp null | `het_final.py` | `results/het/het_final.json` | `build_tab_loohet.py` |
| Table 12 | Rolling-mean benchmark | `mc_paper1.py R` | `results/mc/mc_R_*.json` | `mc_tables.py` |
| Table 13 | Penalty chosen by cross-validation | `mc_paper1.py T` | `results/mc/mc_T_*.json` | `mc_tables.py` |
| Table 14 | Operator norm of the ridge weights | `sim_revision.py O` | `results/revision/rev_O_*.json` | `build_tab_revision.py` |
| Table 15 | FRED-MD predictors, simulated targets | `run_fredmd.py` | `results/fredmd/fredmd_illustration_mc_v2.json` | `build_tab_fredmd.py` |
| Table 16 | FRED-MD real targets | `real_targets.py`, `real_targets_diag.py` | `results/fredmd/real_targets*.json` | `build_tab_real.py` |

Numbers quoted in the text that are not in a table come from the same files. The check of Theorem 4 in
Section 3.5 is `het_robust_check.py` (`results/het/het_robust_check.json`); its docstring explains why a rerun
matches the quoted figures up to Monte Carlo error rather than digit for digit. The calibration error quoted
in the notes to Table 5 is `results/fredmd/boundary_calibration.json`.

## Code

All scripts are in `code/` and are run from the repository root.

- `mc_paper1.py`: the core library. Ridge weights over rolling windows, the matrices of the exact
  linear-quadratic representation (Lemma 3), the plug-in variances of Theorems 2 and 3, the Monte Carlo
  Ljung–Box diagnostic, and the simulation blocks of Section 4.
- `fredmd_illustration.py`: reading and transforming FRED-MD, and the design of Section 5.1.
- `het_grid.py`, `het_xfold.py`: the zero-diagonal statistics and the fold-free and four-fold variance
  estimators of Theorem 5.
- Run scripts (`run_*.py`, `sim_revision.py`, `real_targets*.py`, `het_*.py`, `boundary_calibration.py`,
  `fredmd_rows.py`) write JSON into `results/`.
- Table builders (`mc_tables.py`, `build_tab_*.py`) and `make_figures.py` write `tables/` and `figures/`.

## Data

FRED-MD, November 2026 vintage (McCracken and Ng, 2016), sample 1960:01–2025:09. The file is not included;
see `data/README.md` for where to get it and its checksum.

## Requirements

Python 3.11 or later with NumPy, SciPy and Matplotlib (`requirements.txt` lists the versions used).
No other software is needed. Each script uses one core; set `OMP_NUM_THREADS=1` (the Makefile does).

## Licence

Code: MIT (see `LICENSE`). The FRED-MD data are subject to the terms of the Federal Reserve Bank of St. Louis
and of the original sources of the series.
