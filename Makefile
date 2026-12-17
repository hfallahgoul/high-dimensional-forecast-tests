# Replication of "Noise-Corrected Tests for High-Dimensional Forecasting Models" (Fallahgoul).
# Run every target from the repository root.
#   make tables     rebuild every table and figure from the saved results (about a minute)
#   make check      compare the rebuilt tables with the copies used in the paper (paper_tables/)
#   make all        rerun every simulation and the FRED-MD analyses, then rebuild (many hours)
PY ?= python3
CSV ?= data/2026-11-MD.csv
export OMP_NUM_THREADS = 1

.PHONY: tables figures check all simulations fredmd data-check

tables:
	@mkdir -p tables
	$(PY) code/mc_tables.py results/mc tables > /dev/null
	$(PY) code/build_tab_revision.py results/revision tables > /dev/null
	$(PY) code/build_tab_loohet.py results/het/het_final.json tables
	$(PY) code/build_tab_fredmd.py results/fredmd/fredmd_illustration_mc_v2.json tables/tab_fredmd.tex > /dev/null
	$(PY) code/build_tab_real.py results/fredmd tables > /dev/null
	$(MAKE) figures

figures:
	$(PY) code/make_figures.py

check: tables
	@status=0; for f in paper_tables/*.tex; do b=$$(basename $$f); \
	  if cmp -s tables/$$b $$f; then echo "same     $$b"; else echo "DIFFERS  $$b"; status=1; fi; done; exit $$status

data-check:
	@$(PY) -c "import hashlib,sys; h=hashlib.sha256(open('$(CSV)','rb').read()).hexdigest(); \
	ok=h=='78456359a2be3cf62ccfeb3a9283063fd0865c415a4d8f1b71ab7d70d617f947'; \
	print('FRED-MD 2026-11 vintage:', 'checksum matches' if ok else 'CHECKSUM DIFFERS ' + h); sys.exit(0 if ok else 1)"

# Section 4: Monte Carlo blocks (cells are seeded from their configuration, so any subset can be rerun)
simulations:
	$(PY) code/mc_paper1.py S 2000        # Tables 2, 3
	$(PY) code/mc_paper1.py P 2000        # Tables 5, 6 (1,000 replications in power cells)
	$(PY) code/mc_paper1.py H 2000        # Table 10
	$(PY) code/mc_paper1.py R 2000        # Table 12
	$(PY) code/mc_paper1.py T 2000        # Table 13
	$(PY) code/run_blockV.py              # Table 9
	$(PY) code/sim_revision.py G 1000     # Table 4
	$(PY) code/sim_revision.py U 500      # Table 7
	$(PY) code/sim_revision.py J 2000     # Table 8
	$(PY) code/sim_revision.py O 200      # Table 14
	$(PY) code/boundary_calibration.py results/fredmd/boundary_calibration.json   # Table 5 notes
	$(PY) code/het_robust_check.py        # Section 3.5, check of Theorem 4
	$(PY) code/het_final.py $(CSV)        # Table 11

# Sections 2.4 and 5: FRED-MD
fredmd: data-check
	$(PY) code/run_example71.py           # Figure 1
	$(PY) code/run_example71_boundary.py  # Figure 1
	$(PY) code/fredmd_rows.py $(CSV) results/fredmd/fredmd_rows.json            # Figure 2
	$(PY) code/run_fredmd.py $(CSV)       # Table 15
	$(PY) code/real_targets.py $(CSV) results/fredmd/real_targets.json          # Table 16, panel A
	$(PY) code/real_targets.py $(CSV) results/fredmd/real_targets_pre2020.json 2019-12   # Table 16, panel B
	$(PY) code/real_targets_diag.py $(CSV) results/fredmd/real_targets_diag.json         # Table 16, Skew

all: simulations fredmd tables check
