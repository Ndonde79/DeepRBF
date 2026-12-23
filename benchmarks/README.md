# Benchmarks

All random inputs are seeded. Scripts and raw results behind the performance and accuracy figures in the DeepRBF software paper.

- `bench_deeprbf.py`: RBF engine suite. B0 environment and build flags; B1 interpolation accuracy (3-D Franke
  function, kernels x N); B2 solver scaling (dense direct, GMRES with two-level Schwarz, sparse Cholesky/Schur);
  B3 drift and extrapolation; B4 prediction backends; B5 synthetic two-lens orebody recovery (drill spacing x nugget,
  indicator RBF vs nearest neighbour); B6 the three Kilamongo shell methods (`examples/kilamongo`, or set
  `KILAMONGO_DIR`). `python bench_deeprbf.py B1 B5` runs a subset, `--quick` is a smoke test.
  B7 H-matrix scaling for long-tailed kernels on drillhole-like data.
- `bench_geostats.py`: GSLIB-convention geostatistics (G1-G3). G1 `kriging_gslib` against a direct solve, 10^4-10^6
  targets; G2 `sgs_gslib` on 400,000 nodes (histogram and variogram reproduction, single vs multiple grid); G3
  `sis_gslib` on 400,000 nodes (proportions and indicator variogram). The conditioning data come from a known field
  with the variogram given to the simulation; one repeat with uncorrelated data shows the effect of a mismatch.
- `bench_repeats.py`: scaling and workflow timings repeated five times, with median and range (the performance tables of the paper).
- `check_solvers.py`: sparse, iterative and H-matrix solutions against the dense one at 20,000 points, for four kernels.
- `known_deposit.py`: drill-hole tables to shell to block grades on synthetic deposits of known shape and grade, compared with
  the truth. Ten cases, about 15 minutes on two cores; results in `results/known_deposit_4.2.0.jsonl`.
- `figures_software_paper.py`: the three figures of the software paper (Fig. 2 needs a run of `ore_shell_study/grade_inside_shell.py` and
  the package pyvista).
- `rerun_software_paper.py`: repeats the checks of the software paper, draws its figures and compares every number with the stored one.
- `kt3d_check/`: 3D kriging against the GSLIB `kt3d` Fortran code, 84 cases on synthetic holes and Bootu Creek composites. The kt3d
  estimates are stored, so `run_kt3d_check.py --stored` needs no Fortran compiler.
- `ore_shell_study/`: data, settings, scripts and results of the Bootu Creek ore-shell paper (NTGS data, CC BY 4.0).
- `RUN_BENCHMARKS.bat`: Windows runner (about 60-90 minutes).
- `results/*.jsonl`: one JSON record per benchmark case, including machine, thread count and library versions;
  `results/_b*.npy`: predicted values used for the accuracy comparisons; `results_console.txt`: console log.

Results of the current release (4.2.0), as used in the software paper: `repeats_4.2.0.jsonl` and `repeats_4.2.0_summary.csv`
(timings on the Windows workstation below, build with oneMKL and ScalFMM), `check_solvers_4.2.0.jsonl`, `bench_results_4.2.0.jsonl`
(B3) and `bench_geostats_4.2.0.jsonl` (G1 to G3, run with a portable build on a two-core Linux machine; smaller grids for G2 and G3:
`--shape 60 60 24 --nreal 4` and `--shape 100 100 20 --nreal 4`). The engine gives the same output for the same input and seed;
the last digits of G2 and G3 can differ between NumPy versions, which generate the synthetic data slightly differently.

The other archived results belong to older releases and are kept as the record behind the first manuscript:
`bench_results.jsonl` and `results_console.txt` are from 3.3.3, `bench_results_3_3_4_B2.jsonl` and `bench_geostats.jsonl`
from 3.3.4 (identical code to 3.4.0), `bench_results_3_4_2_B3_B5.jsonl` from 3.4.2. They predate the H-matrix, the symmetric
preconditioner and the thread fix of 4.1.0, and do not describe the current release. In `bench_results.jsonl` most fields
of the B6 report are null because of a key error in the script, now corrected. In `bench_geostats.jsonl` the G2 and G3
data were spatially uncorrelated, and the `run_sgs`/`run_sis` rows are functions of 3.3.3. Timings are from one Windows
workstation (24 logical CPUs, portable build without oneMKL or ScalFMM) and will differ on other machines.

```
cd benchmarks
python bench_deeprbf.py
python bench_geostats.py
```
