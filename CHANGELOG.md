# Changelog

## 4.2.0 — 23 December 2026

### Workflow
- **Trend surface** (`workflow.trend_surface.SurfaceFrame`, settings `trend.surface`): the anisotropy is measured from a
  curved surface through the ore centre of each hole (or through given points) instead of a flat plane, for one seam,
  reef or vein that wanders about its mean plane. The mean plane can be estimated. In withheld-hole folds the plane, the
  surface and the fit are rebuilt from the training holes. `workflow.domains` accepts it with given points.
- **Threshold from withheld holes** (`"iso": "withheld_share"`): the share of withheld composites called ore equals the
  logged share. The withheld-hole report adds AUC, Brier score and the Brier score of a constant share.
- **Bridging distance limit** (`surface.distance_limit.bridge`): a shell stays continuous across gaps between holes and
  still stops at a short distance beyond the outermost ones.
- **Grid spacing per axis** (`"spacing": [x, y, z]`), and nodes well past a distance limit are no longer evaluated; the
  wireframe is unchanged by that step.
- **Timing and memory**: the report separates fit, field evaluation, limits and marching cubes, and gives the grid size
  in megabytes.
- The Technical Reference is corrected: the workflow drift defaults to `none` for every method (it said `constant` and `linear` for
  signed distance and contacts), and settings, report fields and functions added in 4.1.0 are listed.
- The Technical Reference describes the search neighbourhood, the simulation path, the order-relation rule and the variogram fit
  of the software paper.
- The Technical Reference gives the solver times and memory of 4.2.0; it still quoted those of 3.5.0.
- The console and the manuals no longer say "gold" for every element. The report field is `value_inside_share`;
  `gold_inside_share` is still written with the same number.

### Geostatistics
- The cause of the extra short-range variation in `sis_gslib` is identified and documented with a test: the clipping of
  kriged probabilities outside 0 to 1. It belongs to the method and is not removed by the correction below.
- `kriging_gslib` checked in three dimensions against the Fortran `kt3d` code distributed with PyGSLIB, search included
  (`benchmarks/kt3d_check`), with a frozen reference in the tests.
- **`sis_gslib` no longer inflates rare categories.** Clipping the order-relation violations of simple indicator kriging
  (probabilities below 0 or above 1) biased the simulated proportions towards one half. The part removed or added by the
  clip is now carried over to the following nodes, so it cancels over a realisation. This changes the results of
  `sis_gslib` for a given seed; `order_correction="gslib"` reproduces releases up to 4.1.0 exactly.
- `benchmarks/bench_repeats.py`: repeated timings on one machine (median and range of five runs, each in a new process).
- `benchmarks/check_solvers.py`: the sparse and iterative solvers against the dense solution, for four kernels.
- `benchmarks/rerun_software_paper.py`: repeats the checks of the software paper and compares every number. The kt3d check also covers the
  Bootu Creek composites, and its kt3d estimates are stored, so it runs without a Fortran compiler.
- `benchmarks/known_deposit.py`: the whole path from drill-hole tables to block grades on synthetic deposits with a known answer.
- `benchmarks/ore_shell_study`: data, settings, scripts and results of the Bootu Creek ore-shell study. The drill holes are
  open data of the Northern Territory Geological Survey (CC BY 4.0).
- Benchmarks: the Kilamongo report blocks are logged (they were null), G2 and G3 use conditioning data that follow the
  given variogram, and results are written to one file per release. `bench_geostats.py`
  takes a smaller grid (`--shape`, `--nreal`). Results for 4.2.0 are in `benchmarks/results/*4.2.0*`. README and manuals
  brought up to date.

## 4.1.0

Engine and workflow extensions (19 Dec 2026; developed as 4.0.3-4.0.5, none of which was released). Every item has its own tests (`tests/test_*_405.py`); results of
earlier versions are unchanged except where a fix is listed.

### Public release (22 Dec 2026)
- The block-model CSV export in `deeprbf.io` is renamed `export_block_model_csv` (same arguments and output: block-model CSV,
  `.csv.txt` import note and `.grid.json` geometry file).
- Thalanga results are attributed to their public source, GSQ dataset DS100103 (CC BY 4.0); no Thalanga data is
  distributed. `examples/uncertainty/quickstart_synthetic.py` (no input files) is the default quickstart.
- Build and release scripts read their locations from settings (`DEEPRBF_PYTHON`, `DEEPRBF_BUILD_ROOT`,
  `DEEPRBF_SCALFMM_ROOT`) instead of fixed paths.

### Core engine
- **Threads.** Since 3.5.1 the Windows runtime pinned OpenMP to 2 threads whatever the machine had. The default is now
  the number of physical cores; `DEEPRBF_THREADS` overrides it and an `OMP_NUM_THREADS` already set is respected.
  `deeprbf.runtime_info()` reports threads, cores and backends and warns when fewer threads than cores are in use;
  `deeprbf.set_threads()` changes the count. Results are identical at 1 and at 4 threads (checksum of a fixed solve);
  evaluation ran 3.7 times faster at 4 threads on the test machine. The acceptance record now holds a timed benchmark
  at 1 thread and at all cores, and the acceptance tests run on all cores.
- **H-matrix memory budget.** The low-rank far field of the iterative solver had no memory limit (about 1 GB at
  25,000 drillhole points and rising). `set_hmatrix_lowrank_memory_mb` (default 4096 MB) stops the build when the
  budget is exceeded and the solve uses the exact matrix-free product instead (O(n) memory), with the same answer;
  `iterative_info()` reports `hmatrix_budget_fallback`.
- **Kernel catalogue** (`deeprbf.kernels`): one description per kernel (formula, definiteness, minimum drift,
  regularisation sign, meaning of epsilon), values from the native closed forms, practical ranges, and kernel
  comparisons computed by the engine (`compare`, `best_match`).
- **Multiple right-hand sides.** `NativeExactRBFImplicitModel.fit_predict_multi`: one dense factorisation solved for
  K right-hand sides (used by the multi-domain model).

### Workflow
- **Trend-line frame** (`workflow.trend_frame.TrendFrame`, settings `trend.line`): anisotropy measured along and
  across a digitised trend line, so a bent body (arch, fold hinge) is not joined through the core of the bend. On a
  real arch-shaped copper dataset the settings-file workflow reproduced a separately built shell exactly
  (same volume, bodies, recall and precision).
- **Smooth limits** (`surface.topography_ramp`, `surface.distance_limit`): the field is capped at
  iso - excess / ramp past the topography or past an extrapolation distance in the model frame, so shells meet these
  limits without stepped faces. `surface.write_unlimited` also writes the shell without the distance limit.
- **No-data intervals** (`drillholes.no_data`): listed intervals are blanked before compositing, so they count
  neither as ore nor as waste.
- **Geometry checks with every shell** (`deeprbf.geometry`, report key `geometry`): true widths of intercepts along
  the contact normal (from the field gradients at the two contacts of each intercept; optional width along a fixed
  axis), volumes with the boundary moved by fixed distances (default +/-1 and +/-2 m; the zero contour of
  (f - iso) + d |grad f|, so 0 m is the shell itself), and contact support computed
  locally (codes from the other holes only, capped at about two hole spacings). On a 10 m-thick planar lode: median
  true width 9.95 m, horizontal width 14.15 m (true 14.14 m), +/-1 m changes the volume by about +/-10.6 %.
- **Multi-domain model** (`workflow.domains`): one indicator field per logged domain from one factorisation; the
  domain at a node is the largest field; wireframes share their contacts (no gaps, no overlaps) and the block model
  is derived from the same surfaces (sub-block fractions).
- **Contouring.** Surfaces of bodies that reach the edge of the grid now close on the grid faces instead of half a
  cell beyond them (volumes of such bodies were slightly too large).

### Data
- **Datamine `.dm`** (`deeprbf.datamine`): extended-precision tables read directly (drillhole tables, points,
  wireframe pairs), including headers that run over several pages and files larger than memory (memory-mapped,
  chunked, column selection). **Fixed:** pages hold floor(511 / record words) records; the earlier reader took
  512 / record words and added one empty record per page when the record length divided 512 (a topography point
  file gained 112 points at the origin). Single-precision files are detected and refused (layout not verified).
- `workflow.drillholes.composites_from_tables`: collar, survey and interval tables (CSV, Excel or `.dm`) to
  desurveyed composites in one call.

### Estimation
- **Regression kriging and kriging with external drift** (`deeprbf.estimation`): covariate trends, moving
  neighbourhood; GLS regression kriging equals kriging with external drift (to 1e-14 in the tests).
- **Empirical Bayes kriging**: local subsets, spectra of re-estimated semivariograms, mixture prediction, variance and
  quantiles (log transform optional).
- **Bayesian maximum entropy**: hard data plus interval or Gaussian soft data under a Gaussian prior (Gibbs sampling
  of the interval values); matches the analytic truncated-normal mean.

### Benchmarking and release
- **Synthetic truth benchmark** (`deeprbf.truth`): a deposit known everywhere, built inside a shell (trend plus
  residual structures in the model frame, target mean and CV), drilled at real sample intervals with assay noise,
  and scores between holes (all blocks and blocks far from samples) with global-mean, inverse-distance and quantile
  forest baselines. Results are synthetic by construction.
- **Release package** (`scripts/make_release.py`, `scripts/MAKE_RELEASE.cmd`): checks versions, a clean tree, the
  acceptance record of the commit and the client-name guard, then writes the source zip, wheel, manuals, checksums
  and a manifest to a local folder. It publishes nothing.
- The acceptance script reads the expected version from `pyproject.toml` (the 4.0.2 run failed only on a check
  still expecting 4.0.1).

## 4.0.2

From the internal check of 4.0.1 on the Thalanga massive-sulphide lenses (19 Dec 2026). The rerun of the Thalanga
geometry study reproduced every engine result of 3.5.0; these changes concern the uncertainty layer only.

- **`slope_contacts` on discontinuous bodies.** On thin, patchy lenses coded as a capped signed distance, most of the
  calibration error is presence/absence, not position, and the slope over-states the spread (Thalanga FarEast:
  b = 249 against 18 from `slope_loho`; realisation volumes 0.44–4.69 Mm³ P10–P90 around a 0.16 Mm³ shell). New
  `uncertainty.contact_support` reports the share of withheld contacts the neighbouring holes do not predict
  (0 % on SYN-LODE, 32 % on Thalanga FarEast); `slope_contacts(check=True)` warns above 10 % (`max_unsupported`).
  The returned slope is unchanged; `check=False` skips the extra solves.
- **Text hole IDs.** `loho`, `tune_nugget`, `slope_loho`, `slope_contacts` and `contact_support` accept text hole IDs
  (e.g. `TH046`); 4.0.1 raised `ValueError: invalid literal for int()`. Integer IDs behave exactly as before; `loho`
  returns residuals keyed by the IDs as given.
- **Sign convention stated.** `realisations` and `interpolate` document that `f` is negative inside and that
  `p_inside` is the share of realisations with a negative field; the user guide notes that data coded positive
  inside give the probability of being outside.
- Tests: `tests/uncertainty/test_slope_checks_402.py`.

## 4.0.1

Corrections from the 4.0.0 technical review and system audit (18 Dec 2026) and an MPS (SNESIM) check. Each fix has
a regression test (files `tests/**/*_401.py`, `tests/test_mesh_containment.py`, and additions to existing tests);
the dense, iterative and kriging solvers that passed the audit's direct controls are unchanged.

### Fixed: results that could pass review while wrong

- **Failed solves (uncertainty engine).** Collocated data with `tau = 0`, coplanar data and non-finite inputs raise
  before any factorisation; every solve is checked (finite, relative residual ≤ 1e-6); a non-finite field
  invalidates the run. 4.0.0 turned a singular solve into zero probability and zero tonnes. New
  `uncertainty.resolve_collocated` (reject / support / mean) and `v4.validate_conditioning`.
- **Query grid changed the simulated model.** The spectral range comes from the data extent or an explicit
  `spectral_range` (returned, to reuse across tiles); every draw is keyed by (seed, realisation, stream, node ID) with
  optional stable `node_ids`. Adding a node at (1000, 1000, 1000) no longer moves any original P(inside)
  (4.0.0: 66.5 % → 84.1 %). C++ and the Python reference now give the same draws, on every compiler.
- **Exact contacts.** With `tau = 0`, nodes on data take the datum; nodes on zero contacts follow `boundary_inside`
  (default inside); `hard_nodes` and `contact_nodes` are reported.
- **Block identity in the grade export.** Estimates are joined to blocks by `block_id`; unkeyed, missing, duplicate
  or stale results are refused; `bind_result` binds a result to rule, validation ledger and block table; a manifest
  of hashes is written beside the CSV. 4.0.0 accepted a reversed block table (2.333 → 1.667 g/t, both releasable).
- **Point-in-solid containment.** `mesh.inside` counts each crossing once (exact shared-edge/vertex rule), so flags
  do not depend on mesh orientation; `return_boundary=True` gives an explicit boundary class. On an exported
  Kilamongo envelope solid, 963 of 18,314 composites changed (4,977 → 4,710, equal to a three-rotation consensus).
  The commercial reference solid used in the Kilamongo and software papers is unchanged (4,381).

### Fixed: numerics and conventions

- **SNESIM.** Rotation, affinity and their maps now transform the training image (nearest-neighbour), so features
  rotate and stretch (4.0.0 changed only the template shape). Hard data off a coarse lattice are relocated to it for
  that grid (both backends; agreement beside odd-column data 0.65 → 0.93). Soft data use the target as marginal
  (soft = target now changes nothing). Seeds use `SeedSequence(seed, spawn_key=(r,))` (4.0.0: seed + 104729 r
  collided). Native draws no longer use implementation-defined `std::` distributions.
- **Weighted trend:** linear and multiquadric take −ν on the diagonal, as the exact path (unit weights now equal the
  exact fit; 4.0.0 differed by 0.30 and 5.9).
- **Gradient constraints:** exact radial derivatives for all kernels; kernels with a cusp at r = 0 (linear,
  spherical, exponential, generalised Cauchy with power < 2, including the default) are rejected for gradient
  constraints (4.0.0 reversed requested slopes for three of them).
- **Kriging and simulation:** neighbour caps are 128 everywhere and a larger request raises (4.0.0 clamped legacy
  point kriging to 32, block kriging to 64, indicator cokriging to 64, GSLIB to 128, silently); OK and block kriging
  return `n_available`; legacy anisotropic estimators use the documented GSLIB frame and rank neighbours by covariance
  distance; normal-score SGS conditions on the model scale (4.0.0 at sill 4: 8.45 beside a datum of 10);
  `kriging_gslib`, `sgs_gslib`, `sis_gslib` reject exact duplicate locations.
- **Lodes:** unsampled ground is kept apart from logged waste and is bridged only up to `max_unknown` (default 0);
  `max_internal_waste` default 10 → 3 m; `max_cumulative_waste`; intercepts report `WASTE_LENGTH`, `UNKNOWN_LENGTH`.
- **Blind validation:** check holes are out of the warp tuning system; the shell workflow calibrates the contact
  shift on the selected method refitted per fold and reports out-of-fold coverage.
- **Decision layer:** oxide routing needs a site rule (`oxide_rule`), probabilities outside [0, 1] raise;
  `excavation_fraction(..., ambiguous=)` reports ambiguous volume; isotonic calibration pools ties; the octree
  evaluates clipped cells and takes a `lipschitz` bound; the 4.0 bindings validate shapes, spacing, indices and
  callback lengths.

### New

- `deeprbf.workflow.blocks`: explicit discretisation, ordinary block kriging (GSLIB frame), block fractions inside a
  solid. The worked example `docs/examples/krige_inside_shell.py` now selects samples by domain, resolves shared
  locations, estimates blocks on block support and weights tonnes by the share inside the solid.

### Packaging and release

- `include/deeprbf4` is installed; the source distribution carries `tests/assertions_on.h`; CTest runs from an
  unpacked sdist. The engine bridge test is registered (`deeprbf4_engine_bridge`, large case labelled `large`). The
  acceptance script runs CTest as well as pytest and writes `ACCEPTANCE_RECORD.json` (versions, backends, commit,
  counts, skipped tests with reasons). CI installs scikit-image so the shell tests run.

### Behaviour changes to check before re-running a study

Same seed, different realisations: uncertainty realisations (keyed draws, data-only spectral range) and native
SNESIM. Legacy anisotropic estimators (`IndicatorVariogram`, `anisotropic_scaled_distance`, IK, SIS, cokriging) now
read azimuth clockwise from north. Errors where 4.0.0 continued: neighbour requests above 128, duplicate locations in
GSLIB estimators and exact (`tau = 0`) realisations, unkeyed grade exports, gradient constraints with cusp kernels.
Oxide is no longer routed to NAG without `oxide_rule`. Lode intercepts no longer bridge unsampled ground.

## 4.0.0

One package, one build, one version. Everything below is always compiled and tested on Windows and Linux,
Python 3.11, 3.12 and 3.13.

### New

- **`deeprbf.uncertainty`**: the public API for geometry uncertainty (below), each function documented, with typed
  stubs. `deeprbf_recovered.v4` remains the compiled layer.
- **`interpolate`** (native): the deterministic implicit field. `realisations(...)["mean_field"]` is an average of
  simulated fields and is not the interpolant with few realisations; the docs say so.
- **`deeprbf.evaluate`**: `Anisotropy` (strike, dip, plunge, range ratios) and `evaluate_tiled` (tiles with a data
  margin and point caps; equals the global solve when one tile covers the model).
- **`deeprbf.lodes`**: lode modelling. Sample types (drillhole, channel, blast hole; only drillholes define geometry by
  default), intercepts with internal-waste merge, linking in a vein frame with one intercept per hole per lode and a
  plane-consistency rule that stops chaining, frame comparison, one field per lode with pinch-out, and one categorical
  model through `uncertainty.categorical`.
- Uncertainty methods (from 4.0.0-alpha):
  - **Withheld-hole statistics:** Rippa leave-one-out (exact, and distance-coloured probing for large n), exact
    block leave-one-hole-out solving only the needed columns.
  - **Amplitude of the uncertainty:** `slope_contacts` (default for contact data; calibrated on contacts at withheld
    holes), `slope_loho` (indicator data), REML. On SYN-LODE, confidently wrong points 2.0 % (REML) → 0.36 %.
  - **Conditional realisations:** spectral simulation of the linear generalised covariance, conditioning by kriging
    with the factorisation reused (Eigen LU up to 8,000 points, the engine's iterative path above), `target_nugget`
    (fixes overconfident P(inside) when the nugget is large; Kilamongo), masks and tonnes per realisation.
  - **Learned diffeomorphic warp** with acceptance rules (check holes, Jacobian bounds) and a subsampled objective
    for large n.
  - **Decision layer:** drill targeting by cross-fitted value of information, isotonic recalibration of
    probabilities, precedence categorical model, fault blocks (experimental), octree evaluation.
  - Engine bridge: `EngineSaddle`, `EngineRefitSolver`, `EigenFactorSolver`, `choose_solver`.
  - Validation on Kilamongo South, SYN-LODE and Thalanga (GSQ DS100103, CC BY 4.0): `examples/uncertainty` and the Technical Reference,
    chapter "Geometry uncertainty".

### Changed

- The 4.0 code is always built: `DEEPRBF_ENABLE_V4` is gone. Headers only in `include/deeprbf4/`.
- `deeprbf4/` dissolved: reference implementations in `deeprbf/uncertainty/`, tests in `tests/uncertainty/` (pytest,
  plus a ctest of the header-only core), studies in `examples/uncertainty/`, design notes in `docs/`.
- Python 3.11–3.13 (the CMake `EXACT 3.11` restriction is removed); full package metadata; extras `[workflow]`,
  `[pit]`, `[svgp]`, `[all]`; `deeprbf.pit` imports shapely only when used.
- Legacy turning bands moved to `deeprbf/_legacy/`; the `python/` folder and the SNESIM shim are removed.
- No compiler warnings in DeepRBF's own sources (GCC `-Wall -Wextra`); Eigen is a system include.
- CI: Linux and Windows × Python 3.11, 3.12, 3.13; wheels for each.
- Wheels: the engine inside the wheel is built as Release on Linux too (`setup.py` now passes
  `CMAKE_BUILD_TYPE=Release`; earlier Linux wheels were unoptimised).

### Fixes carried from 3.5.2

- **MKL builds:** the dense solver now selects MKL's sequential threading layer before its first call, so MKL never
  loads `libiomp5md.dll`. With current oneAPI MKL beside Conda NumPy/SciPy or PyTorch, the Intel threading layer could
  end the process with Windows exception 0xc06d007f. MKL already ran single-threaded (`MKL_NUM_THREADS=1`), so speed
  is unchanged; an explicit `MKL_THREADING_LAYER` is respected.
- **Tests:** `test_runtime_bootstrap` accepts `mkl_rt.3.dll` from the oneAPI folder that `scripts/runtime_bootstrap.py`
  adds; `scripts/runtime_bootstrap.py` now ships with the source tree.
- **Acceptance:** `scripts/RUN_ENGINE_ACCEPTANCE.ps1` builds out of tree and pins `DEEPRBF_MODULE_DIR` to the module
  just built (an unset value made 16 test files load whatever engine sat in the working folder).
- **CI:** GitHub Actions (`.github/workflows/ci.yml`) builds and tests on Windows and Linux for every push and pull
  request, and on `v*` tags builds wheels, a source archive and `SHA256SUMS` for a GitHub release. Verified locally
  on Linux (GCC, Eigen 3.4, Python 3.11): ctest 3/3, 282 Python tests passed (3 Windows-only skipped), 4.0 tests pass,
  wheel builds and imports.

## 3.5.1 — 23 November 2026

Iterative fits that stalled in 3.5.0 now converge: cubic, multiquadric and Gaussian kernels on drillhole data.

- **Symmetric two-level preconditioner.** New form for the Schwarz preconditioner of the iterative solver: coarse
  correction, local blocks on the updated residual, then a second coarse correction (two extra products per
  iteration). With the 3.5.0 forms the coarse and local solutions of the same residual partly cancel for kernels
  that grow with distance or are nearly flat over a few hole spacings, and GMRES stalled. Drillhole-like data (holes
  25 m apart, 2 m samples), two cores:

  | kernel, solver | 3.5.0 form | symmetric |
  |---|---|---|
  | cubic, 4,000, exact product | 23.6 s (745 products) | 5.8 s (179) |
  | cubic, 10,000, exact product | no convergence (residual 2.1 after 600 iterations) | converges |
  | cubic, 10,000, H-matrix | no convergence (133 s) | 18.8 s |
  | multiquadric, 4,000, exact product | no convergence (289 s) | 62 s |
  | Gaussian, ε = 50 m, 3,000 | stalls at 12 % of the initial residual | 5×10⁻⁵ after 3,000 iterations |

  For the other kernels (linear, thin plate, exponential, generalised Cauchy) the 3.5.0 forms are 10–40 % faster,
  so they are kept.
- `set_preconditioner_form(form)` / `preconditioner_form()`: `"auto"` (default: symmetric for cubic, Gaussian,
  multiquadric and inverse multiquadric, the 3.5.0 form otherwise), `"symmetric"`, `"hybrid"`, `"additive"`
  (`"additive"` reproduces 3.5.0: additive with the exact product, hybrid with the H-matrix). The backend name ends
  in `_symmetric` when the symmetric form is used; `iterative_info()` adds `preconditioner_symmetric`. The H-matrix
  fallback solve keeps the symmetric form.
- Results for linear, thin-plate, exponential, generalised Cauchy and spherical fits are unchanged.
- Tests: `tests/test_preconditioner_form.py`.
- Known limitation, narrowed: wide Gaussian shapes are ill-conditioned in any solver (condition number ~10⁹ at
  ν = 10⁻⁶); the iterative fit now gets within a factor of 1–2 of the tolerance there but may still stop at the
  iteration limit. Use the dense solver within its limits or a compactly supported kernel.

## 3.5.0 — 15 November 2026

Faster fits with long-tailed kernels. Results within the dense limits are unchanged apart from rounding (about 1e-15).

- **Tabulated kernel evaluation** (`include/deeprbf/kernel_table.hpp`). In the O(n²) loops (dense assembly, exact
  matrix-free product, prediction) the kernels `gen_cauchy`, `exponential`, `gaussian`, `multiquadric`,
  `inverse_multiquadric` and `thin_plate` are evaluated from geometric bands of degree-6 Chebyshev interpolants
  instead of `pow`/`exp` and the three-argument `hypot`. The table is checked against the closed form when built
  (relative error ≤ 1e-13, about 1e-15 in practice; closed form used if any check fails). These loops are 3–4 times
  faster: an iterative `gen_cauchy` fit of 7,980 drillhole samples takes 23 s instead of 81 s on two cores.
- **H-matrix product** (`include/deeprbf/hmatrix.hpp`, `src/hmatrix.cpp`). k-d cluster tree, admissible blocks
  compressed by adaptive cross approximation (partial pivoting, tolerance 1e-9) with QR/SVD recompression, exact near
  field (stored within 2 GB, else recomputed). ACA checks the rows and columns farthest from its pivots, and random
  ones, before accepting convergence, so separate drillhole pieces in one cluster are not missed. Product error about
  1e-9 on drillhole data for every kernel; cost about O(n log n).
- **Iterative solver.** With the H-matrix the two-level Schwarz preconditioner is applied in hybrid (multiplicative)
  form, the coarse level holds up to 4,000 centres (partial-pivot LU instead of full-pivot LU, also without the
  H-matrix) and the GMRES restart grows to at most 500 vectors within 512 MB. The local blocks of the preconditioner
  now run in parallel. `set_hmatrix("auto")` (default) uses the H-matrix from 4,000 centres for `gen_cauchy`,
  `exponential`, `linear`, `cubic` and `thin_plate`; the Gaussian, multiquadric and inverse multiquadric kernels keep the
  exact product (their ill-conditioned systems amplify the product error). The 7,980-sample fit above takes 4.7 s
  (17 times faster than 3.4.2); 19,980 samples take 22 s and 39,960 samples 117 s on two cores. On a 24-thread
  workstation: 8,000 samples 2.0 s (3.4.2: 23.0 s), 20,000 in 10 s, 40,000 in 42 s, 80,000 in 182 s (without the
  memory limit added in 4.1.0; the Technical Reference has the times of the current release).
- **Preconditioner fix (affects 3.4.2 too).** The coarse level and each local block of the Schwarz preconditioner
  re-checked their solve on every application and dropped out when the residual exceeded 1e-8. On ill-conditioned
  blocks (closely spaced composites) that made the preconditioner change from one GMRES iteration to the next, and
  GMRES stalled. Validity is now decided once, by a test solve when the preconditioner is built (relative residual
  1e-6), and blocks up to 25% over the size limit are kept. The Kilamongo indicator fit with `gen_cauchy` (17,933
  points), which never converged before, now converges in 45 iterations (28 s with the H-matrix, 136 s with the exact
  product, on two cores); the whole shell, including a 4.5-million-node grid, takes 255 s on the workstation.
- **Exact residual check.** After every iterative fit the residual is computed exactly on 2,000 evenly spaced rows. If
  an H-matrix solution fails the check, the solve is repeated with the exact product (backend name contains
  `after_hmatrix_check`), so a result is never less accurate than with the exact product.
- New Python API: `NativeExactRBFImplicitModel.set_hmatrix`, `hmatrix_mode`, `iterative_info`, `weights`; class
  `HMatrix`; function `kernel_table_check`.
- Tests: `tests/test_kernel_table.py`, `tests/test_hmatrix.py` (277 Python tests pass, 3 skipped).
- Benchmark B7 (`benchmarks/bench_deeprbf.py`): dense, exact-product and H-matrix fits of `gen_cauchy` and
  `exponential` on drillhole-like data, 5,000 to 80,000 centres.
- Known limitation, unchanged from 3.4.2: GMRES may not converge in the iterative path for the `cubic` kernel and for
  wide Gaussian shapes.
- Documentation: Technical Reference (Solvers, native interface) and User Guide updated for 3.5.0.

## 3.4.2 — 15 November 2026

- **Regularisation sign (engine fix).** The linear and multiquadric kernels are conditionally positive definite of
  order 1 only after a change of sign: on the drift-orthogonal subspace their matrices are negative definite. Earlier
  releases added +ν to the diagonal for every kernel, which for these two moved the spectrum towards zero instead of
  smoothing: with ν = 0.1 and noise of 0.3 the fit error rose to 18 (linear) and 8 (multiquadric). The engine now adds
  −ν for these two kernels (`regularization_sign` in `kernels.hpp`; dense, iterative and preconditioner paths) and +ν
  for all others, so ν smooths in every case. Results with ν = 0, and all results with the spherical, exponential,
  Gaussian, generalised Cauchy, cubic or thin-plate kernels, are unchanged; no Kilamongo shell changes.
  `tests/test_regularization_sign.py` checks dense and iterative fits; `tests/test_regression.py` uses the same sign.
- `benchmarks/bench_deeprbf.py`: B3 adds a signed-distance coding and a far field across the lens; B5 adds a
  threshold calibrated to the ore proportion. Results with 3.4.2 in `benchmarks/results/bench_results_3_4_2_B3_B5.jsonl`.
- `docs/`: User Guide for resource geologists and Technical Reference Manual (Markdown and PDF), and
  `docs/examples/krige_inside_shell.py`, all checked against 3.4.2.
- `CITATION.cff`: ORCID added.
- This changelog: the 3.4.1 entry wrongly said the 3.4.1 wheel carries the 3.4.0 native module; the wheel was rebuilt
  and its native module reports 3.4.1.

## 3.4.1 — 15 November 2026

Corrections to the Kilamongo example and the test suite. The native engine code is unchanged from 3.4.0; the 3.4.1
wheel is rebuilt from it and its native module reports version 3.4.1, as the version check requires.

- `examples/kilamongo/kilamongo_signed_distance.json`: drift changed from `linear` to `constant`. With a linear drift
  the signed-distance field crossed to the ore side beyond the drilling and the shell gained about 1.0 Mm³ against the
  southern model boundary with no composites in it (1.79 Mm³ in total; precision 0.93, recall 0.77). With a constant
  drift the shell is 0.78 Mm³ with the same honouring of the data (precision 0.93, recall 0.76). A signed-distance field
  needs a constant drift: with none it reverts to zero, which is the boundary itself (25.5 Mm³).
- `tests/test_runtime_bootstrap.py` runs only in the Windows development tree it was written for; elsewhere it is
  skipped. On Linux (GCC 13.3, Eigen 3.4, Python 3.11) all 19 native tests and all other Python tests pass.

## 3.4.0 — 15 November 2026

First public source release. Geostatistics with GSLIB conventions, and a faster dense solver.
(Released internally as 3.3.4 on 14 November 2026; identical code.)

- `kriging_gslib`: ordinary or simple point kriging with a nugget plus nested spherical, exponential and gaussian
  structures (`GSLIBVariogram`, `GSLIBStructure`), each with its own ranges and GSLIB angles (azimuth clockwise from
  north, dip positive down, rake). The variogram range is independent of the anisotropic search (`SearchEllipsoid`).
  Agrees with GSLIB kb2d (GeostatsPy port) to 1e-14 isotropic and 7e-10 anisotropic, about 100x faster.
- `sgs_gslib`: sequential Gaussian simulation with normal-score transform and linear tails, simple kriging by
  default (ordinary optional), separate limits on data and previously simulated nodes, multiple-grid path and
  realisations in parallel. Reproduces the variogram and histogram as GSLIB sgsim does on the same data.
- `sis_gslib`: sequential indicator simulation with simple IK on global proportions, one variogram per category,
  order-relation correction, spatial index (the 3.3.3 `run_sis` scanned every node) and multiple-grid path.
- `normal_score`, `gslib_rotation`, `GSLIBVariogram.covariance` exposed for checking.
- Dense RBF solves use partial-pivot LU, falling back to full-pivot LU only if the residual check fails. The 3.3.3
  full-pivot LU took 127 s at 5,000 points; partial-pivot LU takes 2.8-3.0 s (Windows, 24 threads).
- The 3.3.3 functions (`ordinary_kriging`, `run_sgs`, `run_sis`, ...) are unchanged for reproducibility. Note their
  conventions: range equals the search radius, azimuth is counter-clockwise from east, SGS uses ordinary kriging on
  standardised values without a normal-score transform.
- Tests: `tests/test_gslib_simulation.py` (12).

## 3.3.3 — 14 November 2026

Covariance kernels, drift choice, a sparse solver for compact kernels, and a reusable grade-shell workflow.

- Kernels: `spherical` and `exponential` (unit sill, epsilon = range) and `gen_cauchy[:alpha:power]`, a long-tailed
  covariance at 96 % of the sill at the range (the spheroidal convention of common commercial software; default alpha 9, power 1.667,
  fitted to a spheroidal alpha 9 curve). `deeprbf_recovered.kernel_value(kernel, r, epsilon)` evaluates any kernel.
- Drift: `NativeExactRBFImplicitModel.set_drift("none" | "constant" | "linear")`, default `linear` (unchanged).
  `none` is accepted only for positive-definite kernels, `constant` not for cubic or thin-plate.
- Sparse solver for compact kernels (spherical): neighbour assembly on a grid hash, sparse Cholesky (LDLT, AMD) with a
  Schur complement for the drift, selected automatically above the dense limit (`set_sparse_solver`,
  `sparse_solve_info`); compact prediction sums only centres within the range. 17,934 drillhole composites fitted in
  54 s where the dense and iterative paths did not finish; agreement with dense below 1e-8.
- `deeprbf.workflow.shell`: drillhole CSVs + one JSON settings file -> composites (minimum curvature) -> indicator,
  signed-distance (BOUNDSIM) or contacts-with-normals shell -> topography clipping (DXF, Surpac, CSV) -> small bodies
  removed on the grid before contouring -> Surpac .str/.dtm and DXF -> JSON report (honouring of the data, volumes,
  reference comparison, withheld-hole folds, conservative/expected/aggressive shells). Run
  `python -m deeprbf.workflow.shell settings.json`; examples in `examples/workflow`. Needs scikit-image.
- Kilamongo South 0.3 g/t (public data): with the settings of the commercial reference shell the shell honours the 1 m composites with F1 0.84
  (reference 0.82) and shares 90 % of the reference shell volume.
- Tests: 62 new (kernels and drift, sparse solver, sparse with drift, workflow).

## 3.3.2 — 13 November 2026

Large RBF models.

- Iterative fits now converge on drillhole data. The two-level domain-decomposition preconditioner uses
  fixed-size nearest-neighbour overlaps and restricted additive Schwarz; the coarse level is capped at 2,000
  points. In 3.3.1 most overlap blocks exceeded the local size limit and were skipped.
- GMRES: restart 150 and up to 3,000 iterations by default, configurable with
  `NativeExactRBFImplicitModel.set_iterative_solver(restart, max_iter, tol)`. The true residual is computed only
  when the Arnoldi estimate passes.
- Kernels are resolved once; non-Gaussian kernels use the exact OpenMP product directly.
- Prediction backend is explicit: `set_predict_backend("auto" | "direct" | "scalfmm")`, with the backend used
  recorded by `last_predict_backend()`. `scalfmm` never falls back silently; `auto` uses ScalFMM only for
  Gaussian evaluations of at least 2e9 source-target pairs.
- Dense-solver memory budget configurable with `set_dense_memory_limit_mb` (default 1 GB, was 256 MB).
- New tests: `tests/test_large_rbf_solver.py`.

Benchmark (Windows, 8 threads, oneMKL + ScalFMM build): a drillhole contact field (+1 inside the logged unit,
-1 outside, 0 at down-hole contacts) with the linear kernel fitted 6,000 points in 8 s, 12,000 in 40 s and
19,358 in 264 s, honouring every data point. 3.3.1 did not converge at 6,000 points on the same data.
For 4,000 Gaussian centres and 1,000,000 targets, ScalFMM took 8.6 s against 11.3 s for exact evaluation,
with a relative L2 difference of 4e-9.

Guidance: for implicit contact modelling use the `linear` (or `cubic`) kernel. A Gaussian kernel at a range of
tens of metres cannot separate contacts logged one to two metres apart down a hole.
