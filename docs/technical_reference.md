---
title: "DeepRBF Technical Reference Manual"
subtitle: "Version 4.2.0"
author: "Ramadhani W. Ndonde, DeepFusion Geoscience Limited"
date: "December 2026"
---

# Scope

This manual describes the DeepRBF engine: the interpolation model, kernels, drift, solvers and prediction
backends, the grade-shell workflow (every setting and report field), the GSLIB-convention geostatistics, the
native and Python interfaces, building from source, testing and versioning. The [User Guide](user_guide.md) covers
everyday use.

This manual describes release 4.2.0 (Python package `deeprbf` and native module `deeprbf_recovered`, both 4.2.0).
Features added after 3.4.0 name the version that introduced them. Cite the release as Ndonde (2026), DeepRBF version 4.2.0,
with the version DOI that Zenodo assigns to the release (all versions: https://doi.org/10.5281/zenodo.24232966; each release also has its own version DOI).

# Architecture

| Layer | Content |
|---|---|
| Native core (C++20, Eigen 3.4, OpenMP) | RBF model, kernels (tabulated evaluation, `kernel_table.hpp`), dense, iterative and sparse solvers, H-matrix/ACA product (`hmatrix.hpp`), compact-support neighbour grid, kriging, simulation, variograms |
| Bindings (pybind11) | module `deeprbf_recovered`, built from `src/bindings.cpp` |
| Python package `deeprbf` | grade-shell workflow (`deeprbf.workflow`), lithology, categorical and simulation helpers, I/O |
| Optional | Intel oneMKL (dense solves), ScalFMM 3 (fast multipole evaluation of Gaussian sums), PyTorch (`deeprbf.svgp`) |

The pip distribution is named `deepfusion-deeprbf`. Importing `deeprbf` imports `deeprbf_recovered` and refuses
to load if the two versions differ (see *Versioning*).

# The interpolation model

## Formulation

Given centres $x_i$ with values $f_i$ ($i = 1 \dots n$), DeepRBF fits

$$ s(x) = \sum_{i=1}^{n} \lambda_i \, \varphi(\lVert x - x_i \rVert) + \sum_{k=1}^{m} c_k \, p_k(x) $$

where $\varphi$ is the kernel and $p_k$ the drift basis: none ($m = 0$), constant $[1]$ ($m = 1$) or linear
$[1, x, y, z]$ ($m = 4$). The coefficients solve the augmented system

$$ \begin{bmatrix} \Phi + \rho I & P \\ P^{\mathsf T} & 0 \end{bmatrix}
   \begin{bmatrix} \lambda \\ c \end{bmatrix} = \begin{bmatrix} f \\ 0 \end{bmatrix},
   \qquad \Phi_{ij} = \varphi(\lVert x_i - x_j \rVert), \; P_{ik} = p_k(x_i) $$

with regularisation $\rho \ge 0$ added to the diagonal. $\rho = 0$ interpolates exactly; $\rho > 0$ smooths
(it plays the role of a nugget effect). For the `linear` and `multiquadric` kernels, which are conditionally
positive definite of order 1 only after a change of sign, the engine adds $-\rho I$ instead, so that $\rho$ smooths
for every kernel. Releases before 3.4.2 added $+\rho I$ for all kernels, which for these two could make the system
nearly singular. Duplicate centres must be removed or averaged before fitting; the
workflow averages composites that coincide in model space.

Anisotropy is applied by transforming coordinates before fitting, so the kernel always sees isotropic distances
(see *Anisotropy*).

## Kernels

$r$ is distance, $\varepsilon$ the shape parameter (`epsilon`) and $q = r / \varepsilon$.

| Kernel string | $\varphi(r)$ | Type | Minimum drift |
|---|---|---|---|
| `linear` | $r$ | conditionally positive definite (CPD) | constant |
| `cubic` (alias `biharmonic`) | $r^3$ | CPD order 2 | linear |
| `thin_plate` (alias `thin_plate_spline`) | $q^2 \ln q$ | CPD order 2 | linear |
| `multiquadric` | $\sqrt{r^2 + \varepsilon^2}$ | CPD | constant |
| `inverse_multiquadric` | $1 / \sqrt{r^2 + \varepsilon^2}$ | positive definite (PD) | none |
| `gaussian` | $e^{-q^2}$ | PD | none |
| `spherical` | $1 - 1.5q + 0.5q^3$ for $q < 1$, else 0 | PD, compact support $r < \varepsilon$ | none |
| `exponential` | $e^{-3q}$ | PD (practical range $\varepsilon$) | none |
| `gen_cauchy[:a:p]` | $(1 + (r/b)^p)^{-a/p}$ | PD for $a > 0$, $0 < p \le 2$ | none |

For the generalised Cauchy kernel, $b = \varepsilon / (0.04^{-p/a} - 1)^{1/p}$, so $\varepsilon$ is the distance
at which the covariance falls to 0.04 (the variogram reaches 96% of the sill, the convention of common commercial software for the
spheroidal range). The defaults $a = 9$, $p = 1.667$ (`gen_cauchy` or `gen_cauchy:9:1.667`) are a fit to the
spheroidal curve with alpha 9 used in commercial software. The shape can also be set with `set_kernel_shape(alpha, power)` before
fitting.

`set_drift` enforces the minimum drift: `none` with a CPD kernel raises
`set_drift("none"): kernel "linear" is not positive definite ...`, and `constant` with a CPD order-2 kernel raises
`... is conditionally positive definite of order 2 ...`. The default drift of `NativeExactRBFImplicitModel` is
`linear`; the grade-shell workflow defaults to `none`.

`kernel_value(kernel, r, epsilon)` evaluates any kernel. Unknown strings raise `unknown RBF kernel: <name>`.

## Choosing kernel and drift

- **Contacts and signed implicit surfaces** with data in a few planes or holes: `linear` or `cubic` with a linear
  drift. The Gaussian kernel at ranges of tens of metres cannot separate contacts logged 1–2 m apart in one hole.
- **Indicator and distance fields** from many composites: `spherical` with a range matched to the continuity.
  Compact support makes the matrix sparse (see *Solvers*).
- **Smooth trends** far from data: `gen_cauchy` or `exponential`. The matrix is dense; cost grows as $n^2$ in memory.
- **Drift and extrapolation.** A linear drift extrapolates trends beyond the data; on a bounded indicator or
  distance field it can create spurious surfaces near the edge of the model box. A constant drift pins the far
  field to the data mean; no drift pulls the field to zero away from data. The workflow default is `none` for
  every method, which suits the indicator method only. For `signed_distance` and `contacts` set the drift yourself: the
  boundary of those fields is at 0, so with a compact kernel and no drift every point far from the holes counts as inside.
  The example files use `constant` for signed distance and `linear` for contacts.

# Solvers

`fit` chooses a solver from the problem size and the kernel. $n$ is the number of centres and $m$ the drift size.

| Solver | `solver_backend()` reports | Used when |
|--------|----------------------|-------------|
| Dense LU | `dense_augmented_eigen_partial_pivot_lu` | $n \le$ dense limit and memory within budget (default) |
| Sparse LDL^T^ + Schur complement | `sparse_cholesky_schur` | compact kernel (`spherical`) and the dense limits exceeded, or forced |
| GMRES, two-level Schwarz | `iterative_augmented_direct_openmp_gmres_ddm_levels=2_blocks=<k>` | non-compact kernel beyond the dense limits, or forced |
| GMRES with H-matrix product (3.5.0) | `iterative_augmented_hmatrix_aca_gmres_ddm_levels=2_blocks=<k>_hybrid` (`_symmetric` for `cubic`, 3.5.1) | as GMRES, $n \ge 4000$, and a finitely smooth kernel (`gen_cauchy`, `exponential`, `linear`, `cubic`, `thin_plate`) |

**Dense.** Partial-pivot LU of the augmented matrix (Eigen, or oneMKL when built with it), with a full-pivot LU
fallback if the partial-pivot solve is inaccurate. The dense limits are $n \le 8000$
(`set_dense_direct_limit`) and a working-memory budget of $3 (n+m)^2 \times 8$ bytes $\le$ 1024 MB
(`set_dense_memory_limit_mb`).

**Sparse.** For compact kernels the matrix $\Phi + \rho I$ is sparse and positive definite. It is assembled from a
neighbour grid of cell size equal to the support radius, factorised by sparse LDL^T^, and the drift is handled
through the Schur complement $P^{\mathsf T} (\Phi + \rho I)^{-1} P$. `sparse_solve_info()` returns
`nnz_lower`, `assembly_seconds`, `factor_seconds`, `solve_seconds` and `relative_residual`.
`set_sparse_solver(True)` forces this path for compact kernels at any size.

**Iterative.** Restarted GMRES on the augmented system, preconditioned by a two-level additive Schwarz method
(overlapping local blocks plus a coarse level). Defaults: restart 150, at most 3000 iterations, relative tolerance
$10^{-6}$ (`set_iterative_solver(restart, max_iter, tol)`). The full backend name is
`iterative_augmented_direct_openmp_gmres_ddm_levels=2_blocks=<k>`, with k the number of local blocks. `force_iterative_solver(True)` forces it.

**Kernel evaluation (3.5.0).** In the $O(n^2)$ loops (dense assembly, the exact matrix-free product, prediction)
each kernel except `linear`, `cubic` and `spherical`, which are cheap in closed form, is evaluated from a table: the
distance, scaled by $\varepsilon$ (or by the generalised Cauchy scale $b$), is split into geometric bands
$[2^e, 2^{e+1})$ of 32 cells, each with a degree-6 polynomial interpolant at Chebyshev nodes. Geometric bands keep the
error uniform near $r = 0$, where $r^p$ ($p < 2$), $|r|$ and $r^2 \log r$ are not smooth. The table is checked against
the closed form when it is built (relative error $\le 10^{-13}$; in practice a few units in the last place) and is
discarded in favour of the closed form if any check fails. It makes these loops 3 to 4 times faster with no change
to the results. `kernel_table_check(kernel, epsilon, d_max)` reports the table's error on random distances.

**H-matrix product (3.5.0).** For large iterative fits the product $\Phi \lambda$ is computed from a hierarchical
approximation of $\Phi$. The centres are ordered by a k-d cluster tree (bisection of the longest box side at the
median; leaves of at most 64 points). A pair of clusters $(t, s)$ with
$\min(\operatorname{diam} t, \operatorname{diam} s) \le \eta \operatorname{dist}(t, s)$, $\eta = 1.5$, is
compressed to $U V^{\mathsf T}$ by adaptive cross approximation with partial pivoting to a tolerance of $10^{-9}$
relative to the block, then recompressed by QR and a truncated SVD. Before accepting convergence ACA checks the 8 rows
and 8 columns farthest from all pivots so far and 8 random ones of each; this catches the separate drillhole pieces
and isolated samples that partial pivoting alone can miss. Blocks that are not admissible down to the leaves are
evaluated exactly: stored if they fit in 2048 MB, recomputed on every product otherwise. The product then costs about
$O(n \log n)$; its relative error is about $10^{-9}$ for all kernels on drillhole data.

With the H-matrix the Schwarz preconditioner is applied in hybrid (multiplicative) form: coarse correction, residual
update with one product, local blocks on the remainder. The coarse level grows from 2,000 to 4,000 centres (blocked
partial-pivot LU) and the GMRES restart to $\min(500, 512\,\text{MB} / (16 (n+m)))$ vectors.

*Exact check and fallback.* After the solve, the residual $|(\Phi + \rho I)\lambda + P c - f|$ is computed exactly
(closed-form kernel sum) on 2,000 evenly spaced rows. If its maximum exceeds $\max(10^{-4},
10\,\mathrm{tol}\,\|f\|_2 / \|f\|_\infty) \cdot \|f\|_\infty$, or GMRES fails, the solve is repeated with the exact
product (and the same preconditioner form; additive for the 3.5.0 form), starting from the H-matrix solution; the backend name then contains
`after_hmatrix_check`. The Gaussian, multiquadric and inverse multiquadric kernels give very ill-conditioned systems at
practical shape parameters, where the product error is amplified by large weights; `auto` therefore keeps the exact
product for them.

`set_hmatrix(mode, tol=1e-9, eta=1.5, leaf_size=64, near_memory_mb=2048)` sets `auto` (default), `on` (always in the
iterative path) or `off`. `iterative_info()` returns a dictionary for the last iterative fit: `products`, the set-up,
GMRES and check times, `gmres_restart`, `preconditioner_hybrid`, `preconditioner_symmetric` (3.5.1), `sampled_rows`, `sampled_rel_residual`
($\max |r_i| / \max |f_i|$), `hmatrix`, `hmatrix_fallback`, `hmatrix_budget_fallback` (4.1.0), and with the H-matrix its build time, memory, ranks,
compression and `hmatrix_sampled_rel_residual`.

*Memory limit (4.1.0).* The compressed far field may take at most 4,096 MB by default
(`set_hmatrix_lowrank_memory_mb`). When the limit is passed the H-matrix is dropped and GMRES computes the products
directly from the kernel; the solution is the same, and the backend name then contains `after_hmatrix_memory_budget`.

*Timings of 4.2.0 (24-thread Windows workstation, 64 GB, build with oneMKL; generalised Cauchy, drillhole-like data,
constant drift; median of five runs, each in a new process).*

| Centres | Fit (s) | Peak memory (GB) | Product used |
|---|---|---|---|
| 5,000 | 0.91 | 0.5 | H-matrix |
| 10,000 | 2.6 | 1.1 | H-matrix |
| 20,000 | 13.3 | 3.0 | H-matrix |
| 40,000 | 84 | 4.7 | direct, memory limit passed |
| 80,000 | 202 | 4.8 | direct, memory limit passed |

The dense solver takes 12.3 s at 10,000 centres. The Kilamongo indicator shell with `gen_cauchy` (17,958 composites,
fitted and evaluated on a 2 m grid of 4.5 million nodes) takes 76 s from start to end. Every run is in
`benchmarks/results/repeats_4.2.0.jsonl`. Releases before 4.1.0 had no memory limit, so the times in their notes for
40,000 centres and more are for the H-matrix and cannot be compared with these. On a computer with enough memory the
limit can be raised. GMRES iterations still grow with $n$; a more scalable preconditioner is future work.

The coarse level and the local blocks are checked once, by a test solve when the preconditioner is built (relative
residual $10^{-6}$); before 3.5.0 they were re-checked on every application, which made the preconditioner vary
between GMRES iterations on ill-conditioned blocks and stalled the solver.

*Preconditioner form (3.5.1).* The two-level preconditioner can be applied in three ways: additive,
$z = C r + L r$ (3.5.0, exact product); hybrid, $z = C r$ then $z \mathrel{+}= L (r - A z)$ (3.5.0, H-matrix); and
symmetric, the hybrid step followed by a second coarse correction $z \mathrel{+}= C (r - A z)$, at two extra products
per iteration. For kernels that grow with distance or are nearly flat over a few hole spacings, the coarse and local
solutions of the same residual partly cancel in the first two forms and GMRES stalls; the symmetric form converges.
On drillhole-like data with two threads: cubic, 4,000 centres, 23.6 s (745 products) with the 3.5.0 form and 5.8 s
(179) with the symmetric form; cubic, 10,000 centres with the H-matrix, no convergence in 133 s and 18.8 s;
multiquadric, 4,000 centres, no convergence in 289 s and 62 s. For the linear, thin-plate, exponential and generalised
Cauchy kernels the 3.5.0 forms are 10--40 % faster. `set_preconditioner_form(form)` chooses `auto` (default: symmetric
for `cubic`, `gaussian`, `multiquadric` and `inverse_multiquadric`, the 3.5.0 form otherwise), `symmetric`, `hybrid`
or `additive` (the 3.5.0 behaviour); `iterative_info()` reports `preconditioner_symmetric`, and the backend name ends
in `_symmetric`.

*Limitation.* Wide Gaussian shapes remain ill-conditioned in any solver (condition number near $10^{9}$ at
$\nu = 10^{-6}$); the iterative fit gets within a factor of 1--2 of the tolerance but may stop at the iteration
limit. Use the dense solver within its limits, a compactly supported kernel, or `fit_with_reduction`.

The solver controls are static: they apply to all models created afterwards in the process.

**Greedy reduction.** `fit_with_reduction(centers, values, fitting_accuracy=1e-4, initial_ratio=0.1,
append_ratio=...)` starts from a subset of the centres and adds the worst-fitted points until every value is
reproduced within `fitting_accuracy`. Useful for very dense, redundant data.

# Prediction backends

| `set_predict_backend` | `last_predict_backend()` reports | Behaviour |
|------|---------|-----------|
| `auto` (default) | `compact_grid_openmp` for compact kernels, `direct_openmp` otherwise, `scalfmm` when used | compact kernels sum only centres within the support radius (exact); Gaussian uses ScalFMM when available and targets × centres ≥ 2×10^9^ |
| `direct` | `direct_openmp` | full $O(n)$ sum per target, exact |
| `scalfmm` | `scalfmm` | fast multipole method (approximate); raises if the build has no ScalFMM |

`deeprbf_scalfmm_runtime_status()` and `deeprbf_scalfmm_diagnostics()` report whether ScalFMM is compiled in.
The release wheel does not include ScalFMM or oneMKL.

# Anisotropy

## Dip, dip azimuth and pitch (grade-shell workflow)

`deeprbf.workflow.anisotropy.Frame(dip, dip_azimuth, pitch, ranges, origin)` maps world coordinates to a model
frame in which each range becomes 1:

- `dip`, `dip_azimuth` define the plane of maximum continuity.
- `pitch` is measured in that plane from the strike direction (dip azimuth − 90°) towards down-dip; 90 puts the
  maximum axis down-dip.
- `ranges` = (maximum, intermediate, minimum); minimum is normal to the plane.

Coordinates are first shifted by `origin` (the workflow uses the composite mean) for numerical conditioning.
Because ranges become 1, the workflow fits with `epsilon = 1`, and `range_factor` scales all three ranges.

## GSLIB convention (kriging and simulation)

`GSLIBStructure`, `SearchEllipsoid` and `gslib_rotation(azimuth, dip, rake, range_major, range_minor,
range_vertical)` use GSLIB `setrot` angles: `azimuth` of the major axis clockwise from north, `dip` of the major
axis, `rake` about the major axis. In DeepRBF a **positive dip plunges the major axis downward**.
`gslib_rotation` returns the row-major 3×3 matrix mapping a lag to range-scaled (major, minor, vertical)
coordinates; with unit ranges its first row is the major-axis direction (east, north, up).

Checked equivalence: workflow dip 18, dip azimuth 068, pitch 90 equals GSLIB azimuth 68, dip 18, rake 0. The
GSLIB vertical axis is then normal to the plane and the minor axis lies along strike.

# Grade-shell workflow

Entry point: `python -m deeprbf.workflow.shell settings.json` (or `deeprbf.workflow.shell.run(cfg, base)`).
Requires scikit-image (marching cubes).

## Processing steps

1. Load collar, survey and interval CSVs (`drillholes.load_tables`); missing columns raise
   `<table> table lacks columns [...]; set them in "columns"`.
2. Composite each hole (`drillholes.composite`): fixed length from the first sampled depth, length-weighted mean
   of the sampled part, drop composites with sampled fraction below `min_fraction`, break at hole ends.
3. Desurvey composite mid-points by minimum curvature (`drillholes.desurvey`). Dips with $90 < |dip| \le 90.001$
   are clipped to 90. Holes without collar or survey are dropped and listed.
4. Code ore as value ≥ `cutoff`.
5. Build constraints by method (below), transform to the anisotropic frame, average duplicates, fit
   `NativeExactRBFImplicitModel(kernel, 1.0, nugget/(sill − nugget))` with the chosen drift.
6. Evaluate on a regular grid of `spacing` over `bounds` (or data extent ± `padding`), clip to topography, remove
   bodies below `min_volume`, contour with marching cubes, write Surpac and DXF.
7. Score honouring on all composites; optionally compare with a reference wireframe, run withheld-hole folds and
   build uncertainty shells.

## Methods

| `method` | Constraints | Boundary |
|---|---|---|
| `indicator` | composites coded 1 (ore) / 0 (waste) | field ≥ `iso` |
| `signed_distance` | each composite coded with its anisotropic distance to the nearest composite of the other class, ore negative; in-hole contact mid-points (`distance.signed_distance_codes`) | field ≤ 0 |
| `contacts` | ore/waste contacts along holes at 0; points at ±`delta` along normals estimated by PCA of neighbouring contacts; interval mid-points up to `max_half` (`contacts.extract_contacts`, `estimate_normals`, `constraint_points`, `interval_points`) | field ≤ 0 |

For the distance-type methods the prediction is negated internally so that "inside" is positive, and the iso is
fixed at 0. The contacts method approximates Hermite (gradient) constraints (Wang et al., 2018) with offset points; true gradient
constraints in the native engine are not implemented. Virtual boreholes are deliberately not implemented.

Normal estimation (`estimate_normals`): `k` = 8 neighbours, at most one contact per hole, at least 3 neighbours
and planarity ≥ 0.5; otherwise the trend normal is used (counted as `normals_fallback`).

## Settings schema

Paths are relative to the settings file. Defaults apply when a key is absent.

| Key | Type | Default | Notes |
|---------------|-----|--------|---------|
| `name` | string | `shell` | output file stem |
| `output_dir` | string | `out` | created if absent |
| `drillholes.collar`, `.survey`, `.intervals` | path | required | CSV |
| `drillholes.value` | string | required | grade column in the interval file |
| `drillholes.columns` | object | `BHID, XCOLLAR, YCOLLAR, ZCOLLAR, AT, DIP, BRG, FROM, TO` | keys `hole, x, y, z, depth, dip, azimuth, from_, to` |
| `drillholes.dip_positive_down` | bool | `true` | `false` negates survey dips |
| `drillholes.composite_length` | m | 1.0 | |
| `drillholes.min_fraction` | 0–1 | 0.5 | |
| `drillholes.no_data` | object | none | (4.1.0) `{"intervals": path}` with hole, from, to, and `min_overlap` (0.5): neither ore nor waste |
| `cutoff` | grade | required | ore = value ≥ cutoff |
| `trend.dip`, `.dip_azimuth` | degrees | required | dip, dip azimuth and pitch convention; optional with `trend.surface` (4.2.0) |
| `trend.pitch` | degrees | 90 | |
| `trend.ranges` | [m, m, m] | required | maximum, intermediate, minimum |
| `trend.line` | object | none | (4.1.0) `plane` (`xz`, `xy`, `yz`), `points`, `smooth` (40 m), `step` (1 m) |
| `trend.surface` | object | none | (4.2.0) curved reference surface; `{}` takes the defaults below |
| `trend.surface.points` | path or [[x,y,z], ...] | ore centre of each hole | trend points |
| `trend.surface.bandwidth` | m or `"auto"` | 40 | Gaussian weight length; `auto` = smallest median left-out error |
| `trend.surface.neighbours` | int | 20 | trend points per local plane |
| `trend.surface.ridge` | number | 0.005 | on the slopes, distances in units of 100 m |
| `interpolant.kernel` | string | `spherical` | any kernel string |
| `interpolant.range_factor` | number | 1.0 | 1.04 ≈ spheroidal alpha 9 with `spherical` |
| `interpolant.sill` | number | 1.0 | |
| `interpolant.nugget` | number | 0.0 | 0 ≤ nugget < sill; regularisation = nugget/(sill − nugget) |
| `interpolant.drift` | string | `none` | `none`, `constant`, `linear`; set `constant` or `linear` for `signed_distance` and `contacts` |
| `method` | string | `indicator` | `indicator`, `signed_distance`, `contacts` |
| `contacts.max_gap` | m | 2 × composite length | |
| `contacts.k` | int | 8 | |
| `contacts.same_kind` | bool | `true` | |
| `contacts.delta` | m | 2.0 | |
| `contacts.max_half` | m | 10.0 | |
| `surface.iso` | number or `"withheld_share"` | 0.5 | indicator only; 0 for distance-type methods. `withheld_share` (4.2.0): see below |
| `surface.spacing` | m or [x, y, z] | 2.0 | one length per axis since 4.2.0 |
| `surface.min_volume` | m³ | 0 | |
| `surface.padding` | m | 20 | used when `bounds` is absent |
| `surface.bounds` | [[x,y,z],[x,y,z]] | data extent ± padding | |
| `surface.topography` | path or null | null | DXF, Surpac `.str`/`.dtm`, CSV; Datamine `.dm` via `surfaces.register_reader` |
| `surface.topography_ramp` | m | none | (4.1.0) smooth instead of hard clip at the topography |
| `surface.distance_limit.lengths` | [m, m, m] | none | (4.1.0) limit past the data along the three axes of the frame |
| `surface.distance_limit.ramp` | m | 20 | distance over which the field falls by one unit |
| `surface.distance_limit.data` | string | `ore` | `ore` or `all`: composites the limit is measured from |
| `surface.distance_limit.bridge` | m | none | (4.2.0) see *Bridging* below |
| `surface.write_unlimited` | bool | `false` | also write the shell without the distance limit |
| `geometry.enabled` | bool | `true` | (4.1.0) true widths, offset volumes and contact support |
| `geometry.offsets` | list, m | [-2, -1, 1, 2] | boundary shifts for the offset volumes |
| `geometry.width_axis` | [x, y, z] | none | also report the width along this direction |
| `geometry.width_floor` | 0–1 | 0.25 | smallest cosine used for a true width |
| `geometry.contact_support` | bool | `true` | share of contacts that neighbouring holes do not predict |
| `geometry.max_holes` | int | 200 | holes used for contact support |
| `uncertainty.quantiles` | list | [0.1, 0.5, 0.9] | signed distance only |
| `uncertainty.folds` | int | 5 | |
| `uncertainty.seed` | int | 0 | |
| `validation.reference` | path | none | `.dtm`, `.str` or `.dxf` |
| `validation.folds` | int | 0 | > 1 enables withheld-hole folds |
| `validation.seed` | int | 0 | |

**Trend surface (4.2.0).** For a tabular body that wanders about its mean plane, the anisotropy is measured from a
curved surface. With $(a, b, c)$ the coordinates along the maximum, intermediate and normal axes, the surface height at
$(a, b)$ is the value of a plane fitted to the $k$ nearest trend points with weights
$\exp[-\tfrac12((d_i - d_{\min})/w)^2]$, $w$ the bandwidth, and a ridge on the two slopes. The interpolant then uses
$(a, b, c - c_0(a, b))$ divided by the ranges. If dip and dip azimuth are absent, the mean plane is the median of the
planes fitted through each trend point and its neighbours. The surface is a height over a plane: it cannot represent
overturned folds, and one model holds one tabular body, because each hole contributes a single ore centre. In
withheld-hole folds the plane, the surface and the fit are all rebuilt from the training holes.

**Threshold from the withheld field (4.2.0).** `"iso": "withheld_share"` predicts every composite without its own hole
and sets the threshold to the quantile at which the share called ore equals the logged ore share. It needs
`validation.folds` of at least 2. The withheld F1 in the same report uses that threshold and is therefore slightly
favourable; AUC and Brier score do not depend on it.

**Bridging (4.2.0).** `surface.distance_limit.bridge` (metres, at least `lengths[0]`) replaces the distance to the nearest
composite by a footprint in the plane of the model frame: all positions within `bridge` of a composite, trimmed back by
`bridge − lengths[0]` (a morphological closing). With `"data": "ore"` the composites at or above the cut-off are used; with
`"all"` (trend surface only) the point where each hole crosses the surface, barren holes included, if the hole comes within
`lengths[2]` of it. Gaps between holes stay in the shell when every point of the gap is
within `bridge` of a hole; the outer edge stops `lengths` beyond the last holes. Across the body the field itself sets the boundary. Without `bridge` the limit works as in 4.1.0.

**Nodes evaluated (4.2.0).** With a distance limit and the indicator method, nodes more than two ramps beyond the
limit are not evaluated: the limit alone sets their value. The wireframe and the offset volumes are the same with and
without this step.

Topography CSV columns are recognised as X/Y/Z, XP/YP/ZP, EAST/NORTH/RL, EASTING/NORTHING/ELEVATION or XC/YC/ZC.
DXF entities read: 3DFACE, POLYLINE vertices, LWPOLYLINE (with elevation), POINT, LINE.

## Report schema (`<name>_report.json`)

| Block | Fields |
|---|---|
| top level | `name`, `settings` (the settings as read), `seconds`, `engine.native_version` |
| `drillholes` | `holes`, `composites`, `holes_skipped_no_collar_or_survey`, `survey_dips_clipped_to_90`, `composite_length`, `metres`, `share_at_or_above_cutoff` |
| `model` | `method`, `constraints`, `kernel`, `regularization`, `drift`, `backend` (solver), `fit_seconds`, `nodes` (`total`, `evaluated`; 4.2.0), `frame` (trend line or surface); contacts adds `contacts`, `normals_fallback`, `median_planarity` |
| `wireframe` | `files`, `points`, `triangles`, `volume_m3`, `grid` (`lo`, `hi`, `spacing`), `iso`, `iso_source`, `topography`, `bodies_found`, `bodies_kept`, `bodies_removed`, `body_volumes_m3` |
| `timing` | (4.2.0) seconds: `fit`, `field_evaluation`, `limits_and_small_bodies`, `marching_cubes`; `grid_megabytes` |
| `limits` | (4.1.0) `topography`, `distance`: the limits used |
| `unlimited` | with `write_unlimited`: `volume_m3`, `bodies`, `files` |
| `honouring` | `precision`, `recall`, `f1`, `value_inside_share`, `mean_inside`, `mean_outside` |
| `reference` | `file`, `composites_on_boundary`, `volume_m3`, `honouring` (precision, recall, f1, value_inside_share), `shared_share_of_reference`, `shared_share_of_deeprbf`, `grid_volume_reference_m3`, `grid_volume_deeprbf_m3` |
| `geometry` | (4.1.0) `widths`, `intercepts_file`, `offset_volumes`, `contact_support` |
| `withheld_holes` | `folds`, `precision`, `recall`, `f1`, `baseline_f1_all_ore`, `auc`, `brier`, `brier_constant_share`, `value_inside_share`, `note` |
| `uncertainty` | `method`, `C`, `label`, `coverage`, `coverage_out_of_fold`, `shells` (per label: `quantile`, `C`, `volume_m3`, `bodies`, `files`) |

Definitions, with "inside" meaning inside the shell at the composite location and "ore" value ≥ cut-off:
precision = ore inside / all inside; recall = ore inside / all ore; F1 = 2PR/(P + R);
`value_inside_share` = Σ value inside / Σ value, for whatever element is modelled (up to 4.1.0 it was called
`gold_inside_share`; that key is still written with the same number); `baseline_f1_all_ore` = 2p/(1 + p) with p the ore share.
Reference overlap volumes are counted on a grid of twice the contouring spacing.

Withheld-hole folds assign whole holes to folds and predict each fold from a model fitted without it. They score
the trend and settings on unseen holes, as support for geometry decisions; the wireframe always uses all holes.

Uncertainty shells: for each quantile q, the shift C is the q-quantile of the withheld-hole field values at true
contacts, so the boundary at C reaches or passes a fraction q of unseen contacts (`coverage`). Shells are written as
`<name>_<label>` with label `conservative` (q < 0.5), `expected` (q = 0.5) or `aggressive` (q > 0.5). This differs from the bootstrap
of the mean code in McLennan and Deutsch (2006).

## Mesh and surface utilities (`deeprbf.workflow.mesh`, `surfaces`)

| Function | Purpose |
|---|---|
| `grid_axes(lo, hi, spacing)`, `evaluate(predict, lo, hi, spacing, slab=1)` | grid and field evaluation |
| `clip_topography(f, ax, topo_xyz, iso)`, `filter_small(f, spacing, iso, min_volume)` | clipping, small-body removal |
| `contour(f, ax, iso)`, `volume(V, F)` | marching cubes, enclosed volume |
| `write_surpac(V, F, stem, name)`, `write_dxf(V, F, path, layer)` | output |
| `read_surpac(dtm, str)`, `read_dxf(path)`, `read_wireframe(path)` | input |
| `inside(T, P, cell=10.0)` | point-in-solid test by vertical-ray parity |

Surpac string lines are written as `string, Y, X, Z`; DTM triangles index string points (1-based).

# Geostatistics (GSLIB conventions)

## Variogram objects

`GSLIBStructure(type='spherical', cc=1.0, range_major=100, range_minor=100, range_vertical=100, azimuth=0,
dip=0, rake=0)`: one nested structure; `type` is `spherical`, `exponential` ($e^{-3h/a}$) or `gaussian` ($e^{-3h^2/a^2}$; some GSLIB versions code $e^{-(3h/a)^2}$, which is the same model with $a$ multiplied by $\sqrt3$), `cc` its contribution.

`GSLIBVariogram(nugget=0.0, structures=[])`: nugget plus structures. `sill()` returns nugget + Σ cc;
`covariance(a, b)` the covariance between two points.

`SearchEllipsoid(radius_major=200, radius_minor=200, radius_vertical=200, azimuth=0, dip=0, rake=0)`.

## Search neighbourhood

Only samples inside the ellipsoid are used. When more are found than allowed, the nearest are kept; distance is measured in
the scaled frame of the search ellipsoid (1 at its surface), not with the variogram ranges.

| Setting | Default | Used by |
|---|---|---|
| radii | 200, 200, 200 | all |
| azimuth, dip, rake | 0, 0, 0 | all |
| `max_data` | 24 (kriging), 16 (simulation) | all |
| `min_data` | 1 (`kriging_gslib`), 4 (`block_ordinary_kriging`), 0 (`sgs_gslib`) | not in `sis_gslib` |
| `max_nodes` | 16 | simulation: nodes simulated earlier, searched apart from the data |

The upper limit of each count is 128, and a larger request raises an error. The radii are in the units of the data, so the
default suits few deposits: set them. These functions have no octant rule and no limit of samples per hole;
`audited_ordinary_kriging` has both, set in its `NeighborhoodSpec` (`max_per_octant`, `max_per_hole`). Block kriging uses one neighbourhood for each block,
taken from its centre. With fewer than `min_data` samples kriging returns NaN, and simulation draws from the global
distribution.

## Simulation path

`multigrid_levels = L` (default 3) visits the nodes in L + 1 passes. The spacing on each axis is the smallest step between
the coordinates given, and the grid index of a node is counted from the lowest coordinate. A node belongs to pass $l$ when
$2^l$ is the largest power of two, up to $2^L$, that divides its index on every axis. The passes run from $l = L$ down to 0,
so with L = 3 every eighth node comes first. Inside a pass the order is random and differs between realisations. With
`multigrid_levels = 0`, or fewer than 64 nodes, the whole path is random. Realisation r depends only on the seed and r, so the
number of threads does not change the result.

## Order relations in `sis_gslib`

Let $p_k$ be the kriged probability of category k at a node, $c_k$ the amount carried so far (0 at the start) and $q_k$ the
probability used for the draw:

$$q_k = \frac{\min(1, \max(0, p_k + a c_k))}{\sum_j \min(1, \max(0, p_j + a c_j))}, \qquad c_k \leftarrow c_k + p_k - q_k,$$

after which the mean of c over the categories is subtracted, so that c sums to zero. The share a is 0.1 for
`order_correction='unbiased'` and 0 for `'gslib'`, which is the usual clip and rescale.

## Fitting a variogram

The shell workflow does not fit a grade variogram. The native module has `fit_nested_variogram` and related functions for
binned values. The scripts of the software paper use their own fit (`variogram` in
`benchmarks/ore_shell_study/grade_inside_shell.py`): semivariances divided by the variance of the samples, binned every 1 m
down the hole to 20 m, and between holes in seven bins from 5 to 120 m for pairs within 2 m of the same height above the
trend plane; bins with fewer than 50 pairs are dropped. A nugget and two spherical structures with a total sill of 1 are
fitted to both sets together by bounded least squares (`scipy.optimize.least_squares`), each squared difference weighted by
the number of pairs divided by the largest number in its set.

## Functions

| Function | Signature (defaults) | Returns |
|---|---|---|
| `kriging_gslib` | `(sample_xyz, sample_values, target_xyz, variogram, search, max_data=24, min_data=1, kriging_type='ordinary', mean=0.0)` | dict `estimate`, `variance`, `n_samples`; NaN where fewer than `min_data` |
| `sgs_gslib` | `(sample_xyz, sample_values, target_xyz, variogram, search, n_realizations=10, max_data=16, max_nodes=16, min_data=0, kriging_type='simple', normal_score=True, zmin=nan, zmax=nan, multigrid_levels=3, seed=69069)` | array (targets × realisations), original units |
| `sis_gslib` | `(sample_xyz, sample_categories, target_xyz, categories, variograms, search, n_realizations=10, max_data=16, max_nodes=16, multigrid_levels=3, seed=69069, order_correction='unbiased')` | int array (targets × realisations) |
| `normal_score` | `(values, zmin=nan, zmax=nan)` | normal scores; ties share a score |
| `gslib_rotation` | `(azimuth, dip, rake, range_major, range_minor, range_vertical)` | 9 values, row-major 3×3 |

`kriging_type` is `ordinary` or `simple` (simple uses `mean`). SGS follows `sgsim`: normal-score transform of the
data, simple kriging of normal scores on a random multiple-grid path (`multigrid_levels`), previously simulated
nodes used up to `max_nodes`, back-transform with tails bounded by `zmin`/`zmax`. SIS follows `sisim`: simple
indicator kriging on global proportions with one standardised variogram per category, order-relation correction,
multiple-grid path. Simple indicator kriging gives probabilities below 0 or above 1 at many nodes. `sisim` clips and
rescales them, which raises the mean probability of the rarer category, and later nodes inherit it: with a proportion of
0.25 the simulated proportion was about 0.03 too high. `order_correction='unbiased'` (default since the release after
4.1.0) also clips and rescales, but keeps the sum of the changes per category and adds a tenth of it at each following
node, so the changes cancel over a realisation. It follows the kriged probabilities and does not force a target
proportion. `order_correction='gslib'` gives the results of releases up to 4.1.0 exactly. Coordinates are lists of `[x, y, z]`; NumPy arrays can be passed with `.tolist()`.

**Limit of sequential indicator simulation.** Simple indicator kriging often gives a probability below 0 or above 1,
which has to be clipped before a category can be drawn. Each clip pulls the draw away from its neighbours, and later
nodes inherit the loss, so the realisations vary more at short range than the variogram asks for. Test on a grid of
86,400 nodes, spherical variogram, range about 12 nodes, 24 previous nodes, proportion 0.25, six realisations: with a
nugget of 0.1, 46 % of the kriged probabilities were outside 0 to 1 and the standardised indicator variogram was 0.13 to
0.15 above the model at one and two nodes; with a nugget of 0.5 the figures were 20 % and about 0.03. The same search,
path and kriging with Gaussian draws, which need no clip (`sgs_gslib`, `normal_score=False`), were within 0.01 of the
model at one node in both cases. `order_correction` corrects the proportions, not this effect; both settings give the
same variogram. Check the realisations against the model before use, above all with a low nugget and a long range.

## Other geostatistics in the native module

Available and tested, but not described in the software paper; use `help(deeprbf_recovered.<name>)` for full
signatures: `ordinary_kriging` (and `_anisotropic`, `_nested`, `_local`, `_with_range`), `block_kriging`,
`audited_ordinary_kriging`, `indicator_kriging` (and `_anisotropic`), `ordinary_cokriging`,
`sequential_indicator_cokriging`, `run_sgs`, `run_sgs_summary`, `run_sgs_with_range`, `run_sis`,
`run_sis_anisotropic` (the 3.3.x simulation interface), `simulate_gaussian_native`, `gibbs_truncated_native`,
`vecchia_truncated_native`, `snesim_native_static`, variogram fitting (`fit_spherical_variogram`,
`fit_exponential_variogram`, `fit_gaussian_variogram`, `fit_nested_variogram`, `auto_fit_variogram`,
`fit_local_variogram_spherical`, `fit_local_variograms_batch`), cross and indicator variograms
(`compute_direct_indicator_variograms_fast`, `compute_cross_indicator_variograms_fast`), the linear model of
coregionalisation (`build_lmc_from_variograms`, `fit_lmc_from_experimental_variograms`, `is_positive_definite`),
change of support (`affine_correction`, `lognormal_correction`, `compute_variance_reduction_factor`,
`apply_change_of_support_to_realizations`), cross-validation (`cross_validate_ordinary_kriging`,
`cross_validate_indicator_kriging`), `select_neighborhood`, `categorical_rbf_native`,
`indicator_lithology_native`, `solve_dense_linear_system`, `spherical_covariance`,
`anisotropic_scaled_distance`.

# Native interface: `NativeExactRBFImplicitModel`

```python
import numpy as np
import deeprbf_recovered as d

rng = np.random.default_rng(0)
P = rng.uniform(0, 10, (3000, 3))
v = (P[:, 2] > 5).astype(float)

m = d.NativeExactRBFImplicitModel("spherical", 2.0, 0.01)   # kernel, epsilon, regularisation
m.set_drift("constant")                                     # before fit
m.fit(P.tolist(), v.tolist())
f = np.asarray(m.predict(P[:10].tolist()))
print(m.solver_backend(), m.last_predict_backend(), m.n_centers())
```

| Member | Description |
|---|---|
| `NativeExactRBFImplicitModel()`, `(kernel, epsilon, regularization)` | construct |
| `set_drift(drift)` / `drift()` | `none`, `constant`, `linear` (default); call before `fit` |
| `set_kernel_shape(alpha, power)` | generalised Cauchy shape; call before `fit` |
| `fit(centers, values)` | solve; chooses the solver (see *Solvers*) |
| `fit_with_reduction(centers, values, fitting_accuracy=1e-4, initial_ratio=0.1, append_ratio)` | greedy centre reduction |
| `predict(points)` | list of values |
| `kernel()`, `epsilon()`, `regularization()`, `n_centers()`, `is_fitted()` | properties |
| `solver_backend()`, `sparse_solve_info()` | solver used and sparse statistics |
| `last_predict_backend()`, `scalfmm_status()` | backend of the last `predict` |
| static `set_predict_backend(b)`, `predict_backend()` | `auto`, `direct`, `scalfmm` |
| static `set_dense_direct_limit(n)`, `set_dense_memory_limit_mb(mb)` | dense thresholds (8000, 1024 MB) |
| static `set_sparse_solver(force)`, `sparse_solver_forced()` | force sparse path for compact kernels |
| static `force_iterative_solver(force)`, `set_iterative_solver(restart=150, max_iter=3000, tol=1e-6)` | iterative solver |
| static `set_hmatrix(mode, tol=1e-9, eta=1.5, leaf_size=64, near_memory_mb=2048)`, `hmatrix_mode()` | H-matrix product in the iterative solver (3.5.0) |
| static `set_hmatrix_lowrank_memory_mb(mb)`, `hmatrix_lowrank_memory_mb()` | memory limit of the compressed far field, 4096 MB (4.1.0) |
| static `set_preconditioner_form(form)`, `preconditioner_form()` | `auto`, `symmetric`, `hybrid`, `additive` (3.5.1) |
| static `fit_predict_multi(...)` | one dense factorisation for several right-hand sides (4.1.0) |
| `iterative_info()` | statistics and exact residual check of the last iterative fit (3.5.0) |
| `weights()` | fitted coefficients: $n$ kernel weights, then the drift coefficients (3.5.0) |

`HMatrix(points, kernel, epsilon, tol=1e-9, eta=1.5, leaf_size=64, near_memory_mb=2048)` exposes the H-matrix on its
own: `apply(x)` returns $\Phi x$ (no regularisation), `stats()` its block counts, ranks, memory and build time.

Module functions: `kernel_value`, `kernel_table_check`, `set_openmp_threads(n)` (returns `False` without OpenMP),
`get_openmp_threads()`, `deeprbf_scalfmm_runtime_status()`, `deeprbf_scalfmm_diagnostics()`, `__version__`.

Other model classes in the module (not covered in the paper): `NativeGeologicalImplicitModel`,
`NativeTrendImplicitModel`, `NativeCategoricalModel`.

# Python package `deeprbf`

| Module | Content | Status |
|---|---|---|
| `deeprbf.workflow` | grade-shell workflow: `shell`, `drillholes`, `anisotropy`, `distance`, `contacts`, `mesh`, `surfaces`, `blocks`, `trend_frame`, `trend_surface` | described in the paper, except `trend_frame` |
| `deeprbf.workflow.domains` | several domains in one model (4.1) | available |
| `deeprbf.normal_score` | `NormalScoreTransform`, `run_sgs_normal_score` | available |
| `deeprbf.simulation` | turning bands, direct block simulation (`simulate_tb`, `simulate_dbs`) | available |
| `deeprbf.lithology`, `sparse_pgs`, `ensemble` | lithology IK, SIS, (sparse) plurigaussian simulation, ensembles | available |
| `deeprbf.snesim`, `training_images`, `geological_priors` | multiple-point simulation | available |
| `deeprbf.categorical`, `domain_rbf`, `contact_rbf`, `paired_contact_surface`, `paired_lens` | categorical and contact models | available |
| `deeprbf.grade`, `resource`, `recoverable` | `GradeEstimator`, `LocalEstimator`, recoverable moments | available |
| `deeprbf.desurvey`, `io` | `minimum_curvature`, `export_block_model_csv` | available |
| `deeprbf.svgp` | sparse variational Gaussian processes (Gonçalves and Nwaila, 2026; needs PyTorch, `[svgp]`) | optional |
| `deeprbf.pit` | pit-surface readers and depletion (needs shapely, `[pit]`) | optional |
| `deeprbf.uncertainty` | geometry uncertainty, withheld-hole statistics, warp, decision layer (4.0) | public API |
| `deeprbf.evaluate` | `Anisotropy`, `evaluate_tiled` (4.0) | public API |
| `deeprbf.lodes` | lode modelling: sample types, intercepts, linking, per-lode fields, categorical assembly (4.0) | public API |
| `deeprbf.threads`, `kernels`, `datamine`, `geometry` | threads, kernel catalogue, Datamine files, shell geometry checks (4.1) | public API |
| `deeprbf.estimation`, `truth` | regression kriging, external drift, empirical Bayes kriging, BME; synthetic deposits (4.1) | public API |

"Available" modules are tested and kept for compatibility, but they are not part of the software paper and their
interfaces may change in minor releases. `deeprbf.runtime_status()` reports the package and backend status.

# Geometry uncertainty

DeepRBF 4.0 adds geometry uncertainty, withheld-hole statistics, a learned structural warp and a decision layer to
the engine. They are always compiled into the native module (`deeprbf_recovered.v4`); the public Python interface is
`deeprbf.uncertainty`. Typed stubs (`.pyi`) ship with the package.

## Model and conventions

The 4.0 core works with the generalised covariance $K(r) = -b\,r$ and a linear drift. Universal kriging of an
intrinsic random function (Matheron, 1973) gives the same interpolant as the linear RBF. The saddle-point system is

$$\mathbf{B}\begin{bmatrix}\boldsymbol{\lambda}\\ \mathbf{c}\end{bmatrix} =
\begin{bmatrix}\mathbf{K}+b\tau\mathbf{I} & \mathbf{P}\\ \mathbf{P}^{\top} & \mathbf{0}\end{bmatrix}
\begin{bmatrix}\boldsymbol{\lambda}\\ \mathbf{c}\end{bmatrix} = \begin{bmatrix}\mathbf{f}\\ \mathbf{0}\end{bmatrix},$$

where $\tau$ is the nugget written as a ratio of the slope $b$. The engine's `"linear"` kernel solves
$[[\mathbf{R}-\tau\mathbf{I},\mathbf{P}],[\mathbf{P}^\top,\mathbf{0}]]$ (signed regularisation for conditionally positive
definite kernels of order 1). For every right-hand side $[\mathbf{f};\mathbf{0}]$, the engine weights
$(\boldsymbol{\lambda}',\mathbf{c})$ map to the 4.0 coefficients $(-\boldsymbol{\lambda}',\mathbf{c})$. The test
`test_deeprbf4_engine.cpp` checks this to $10^{-15}$. The drift order is $[1, x, y, z]$. Inside is $s < 0$.

**Solvers.** `engine::choose_solver` factorises the full saddle matrix once with Eigen's partial-pivot LU, up to
8,000 points (the engine's dense limit). It then reuses that factorisation for every probe and realisation: 0.012 s per
solve at 4,400 points against 2.7 s to factorise. Above that limit each solve runs through the engine's iterative path:
GMRES with the two-level domain-decomposition preconditioner and the H-matrix product. At 4,400 points the two paths
agree to $4\times10^{-8}$.

**ScalFMM.** The ScalFMM backend accepts only the Gaussian kernel. Linear and cubic implicit models are accelerated by
the H-matrix product and the preconditioner, never by ScalFMM. Grid evaluation in 4.0 uses the direct OpenMP evaluator
or the octree (below).

## Withheld-hole statistics

**Leave-one-out (Rippa, 1999).** $e_k = \lambda_k / (\mathbf{B}^{-1})_{kk}$. At unit slope the LOO variance is
$1/(\mathbf{B}^{-1})_{kk}$.

**Diagonal by probing.** Points are coloured greedily so that no two points closer than $\rho$ share a colour. One
solve per colour then gives $(\mathbf{B}^{-1}\mathbf{z}_c)_k \approx (\mathbf{B}^{-1})_{kk}$. On 1,800 drillhole
samples, $\rho = 100$ m used 57 solves and gave a median relative error of 0.09 %. Random (Hutchinson) probing with 64
solves gave 4.6 %. Check $\rho$ against the exact value on a subset of each deposit.

**Leave-one-hole-out (block Rippa).** $\mathbf{e}_H = [(\mathbf{B}^{-1})_{HH}]^{-1}\boldsymbol{\lambda}_H$. It is exact,
and it solves only the columns of $\mathbf{B}^{-1}$ that the selected holes need.

## Amplitude of the uncertainty (slope $b$)

The interpolant does not depend on $b$, but the realisations do. Three estimators are available.

| Estimator | Formula | Use |
| --- | --- | --- |
| `slope_reml` | $b = \boldsymbol{\lambda}_{(1)}^\top\mathbf{f}/(n-4)$ | no hole identifiers |
| `slope_loho` | $b = \sum_H \boldsymbol{\lambda}_H^\top\mathbf{M}_H^{-1}\boldsymbol{\lambda}_H / \sum_H \lvert H\rvert$, with $\mathbf{M}_H = (\mathbf{B}^{-1})_{HH}$ | indicator data |
| `slope_contacts` (default) | $b = \operatorname{mean}_p\, e_p^2 / [\mathbf{M}_H^{-1}]_{pp}$ over contact points $p$ ($\lvert f\rvert \le$ tol) of withheld holes | contact or signed-distance data |

REML and `slope_loho` are dominated by points far from the contact, because the field is smooth along each densely
sampled hole. On SYN-LODE they left contact uncertainty too narrow. `slope_contacts` was 8.4 times REML there and
restored calibration (see Validation).

`slope_contacts` reads each withheld contact's error as a position error, which requires the body to continue between
holes. When neighbouring holes do not see the body at all, as with thin, discontinuous lenses coded as a capped
signed distance, the error is of the order of the cap and $b$ is far too large. `contact_support` (4.0.2) reports the
share of withheld contacts whose error exceeds half of $\max\lvert f\rvert$. It is 0 % on SYN-LODE and 32 % on the
Thalanga FarEast massive sulphide (signed distance capped at 20 m), where `slope_contacts` gave $b = 249$ against 18
from `slope_loho`, and realisation volumes of 0.44–4.69 Mm³ (P10–P90) against 0.15–0.38 Mm³ around a 0.16 Mm³ shell.
Above 10 % `slope_contacts` warns. A ratio of the two slopes is not a usable test: it was 10.8 on SYN-LODE, where
`slope_contacts` is the right choice, and 13.6 on Thalanga.

## Conditional realisations

Conditioning by kriging (Journel, 1974) gives $s_c = s^* + Z - Z^*$. The unconditional field $Z$ approximates the
linear generalised covariance by an exponential covariance whose range $a$ is 20 times the domain diagonal, with
$C_0 = b\,a$. It is simulated with random Fourier features whose frequencies are $\boldsymbol{\omega} =
\mathbf{g}/(a\sqrt{\chi^2_1})$, a Student-t with one degree of freedom, which is exact for the exponential in 3D.
Every realisation reuses the factorisation and is warm-started.

**Target nugget.** `target_nugget` adds independent noise of variance $\texttt{target\_nugget}\cdot b\tau$ at the
prediction points: 1 for sample support, the block variance-reduction factor for blocks, 0 for smooth geometry. At
Kilamongo the nugget is 99.5 % of the composite-scale variance. Without it, P(inside) was 0.4 % where 16.7 % was
observed.

**Outputs.** P(inside) per node, the mean field, inside masks per realisation and tonnes per realisation (from
`block_tonnes`).

## Learned diffeomorphic warp

The map $\varphi$ is the time-1 flow of $d\mathbf{y}/dt = \boldsymbol{\Theta}\boldsymbol{\psi}(\mathbf{y})$, where
$\boldsymbol{\psi}$ are random Fourier features at a length scale $\ell$. Because it is a flow,
$\det J_\varphi = \exp\int\nabla\cdot\mathbf{v}\,dt > 0$, so the warp cannot fold space. It is integrated with RK4,
with the number of steps set from the Lipschitz bound. The RBF is solved in warped coordinates, which ScalFMM and the
H-matrix product handle unchanged.

The objective is the withheld-hole error on tune holes, plus an orientation misfit, a $\lVert\boldsymbol{\Theta}\rVert^2$
penalty and $(\log\det J)^2$. The warp is accepted only if the error on separate check holes drops by more than 10 %
and $0.2 < \det J < 5$ on the check grid. Above `max_points` (default 3,000), the objective uses a subsample of whole
holes, while acceptance uses the full data.

## Decision layer

| Function | Method |
| --- | --- |
| `select_holes` | Greedy value of information, $\operatorname{var}(T) - \mathbb{E}[\operatorname{var}(T\mid o)]$. The outcome $o$ is the binned intercept length and entry depth along the candidate hole. The conditional variance is cross-fitted: group means are learned on half the realisations and scored on the other half. Later picks are scored on the joint outcome with earlier ones, and picking stops when no hole removes variance. |
| `IsotonicMap` / `isotonic_fit_apply` | Pool-adjacent-violators map from withheld-hole P to observed frequency (minimum block size 20). |
| `categorical` | One label per block: the first domain in the precedence order whose realisation is inside. |
| `fault_block_id` | Partition by known fault planes; each block is modelled from its own data (experimental). |
| `adaptive_evaluate` | Octree. A cube is split while $\lvert s\rvert \le$ band + half its diagonal. Leaf volumes are clipped to the model box. |

## Interfaces

**C++ headers** (`include/deeprbf4/`, C++17, OpenMP): `deeprbf4.hpp` (interfaces `SaddleOperator`, `Solver` and
`Evaluator`; GMRES and dense LU; `loo_exact`, `loo_probing`, `SpectralField`, `conditional_realisations`,
`VelocityWarp`), `deeprbf4_engine.hpp` (`EngineSaddle`, `EngineRefitSolver`, `EigenFactorSolver`, `choose_solver`) and
`deeprbf4_decision.hpp` (`loho_block`, `slope_loho`, `slope_contacts`, `select_holes`, `IsotonicMap`, `categorical`,
`fault_block_id`, `adaptive_evaluate`).

**Python** (`deeprbf.uncertainty`, over `deeprbf_recovered.v4`):

| Function | Returns |
| --- | --- |
| `interpolate(X, f, grid, tau)` | the deterministic field at `grid` (no simulation noise) |
| `tune_nugget(X, f, hole_id, taus)` | best `tau` and the withheld-hole error per `tau` |
| `loo(X, f, tau, method, radius)` | `e`, `dinv`, `b_hat`, `nsolves`, `solver` |
| `realisations(X, f, grid, b, tau, nreal, seed, nfeat, a_factor, keep_masks, block_tonnes, target_nugget)` | `p_inside`, `mean_field`, `masks`, `tonnes`, `solver` |
| `loho(X, f, hole_id, tau, holes)` | residuals per hole |
| `slope_loho(...)`, `slope_contacts(...)` | slope $b$ |
| `select_holes(masks, grid, collars, azimuth, dip, length, k, spacing, max_dist, block_tonnes)` | `order`, `gain`, `gain_frac`, `p_hit` |
| `isotonic_fit_apply(p_withheld, y_withheld, p_apply)` | recalibrated P |
| `categorical(inside_by_domain, precedence)`, `fault_block_id(points, fault_points, fault_normals)` | labels, block codes |
| `adaptive_evaluate(fun, lo, hi, base, levels, band)` | `centres`, `sizes`, `values`, `volumes`, `n_evals` |
| `VelocityWarp(Om, ph, theta, centre)` | `.map(X)`, `.jacobian_det(X)`, `.lipschitz()` |

Python-only members: `fit_warp` (the learned warp with its acceptance rule), `slope_reml`, `tonnage`, `IsotonicMap`,
`domain_probabilities` and `shell_levels`. The NumPy/SciPy reference implementations
(`deeprbf/uncertainty/_reference.py`, `_decision_reference.py`) hold every method; the tests compare the native code
with them.

`realisations(...)["mean_field"]` is the average of the simulated fields. With few realisations it carries
simulation noise; it is not the interpolant. Use `interpolate`.

## Validation

All tests run on 13 December 2026. The scripts are in `examples/uncertainty`; the Thalanga scripts need the GSQ data (see `examples/uncertainty/README.md`).

**Synthetic, with a known truth.** Rippa and block leave-one-hole-out agree with brute-force refits to $3\times10^{-13}$.
The C++ code agrees with Python to between 0 and $5\times10^{-12}$. Over 12 simulated fields, the 90 % interval covered
the truth 88.7 % of the time, and the standardised error had a standard deviation of 1.04. When the VOI-selected hole
was actually drilled and the model re-run, it removed 24.6 % of the tonnage variance, against 1.5 % for a random hole.

**Kilamongo South** (8,214 composites of 2 m in 352 holes; 0.5 g/t indicator; 3 folds of withheld holes).

| Withheld composites, predicted P band | Mean predicted | Observed |
| --- | --- | --- |
| 0.10–0.15 | 0.127 | 0.127 |
| 0.25–0.30 | 0.273 | 0.272 |
| 0.30–0.40 | 0.340 | 0.323 |

Brier scores are 0.132, 0.137 and 0.158 by fold, against climatology 0.137, 0.145 and 0.158; AUC is 0.55–0.66.
A contiguous 0.5 g/t shell holds only 17,695 m³ at P50, while the ore-grade volume at sample support is
197,709–215,375 m³ (P10–P90). The warp was rejected, and 5 drill holes remove about 23 % of the tonnage variance.

**SYN-LODE** (MAIN lode, 90 holes, true geometry from the generator). The median mid-surface error at withheld holes is
2.2–2.9 m and the P90 error 5.4–6.8 m. The warp was rejected. With 40 holes withheld one at a time:

| Slope | Confident but wrong | Brier |
| --- | --- | --- |
| REML | 2.0 % | 0.0343 |
| `slope_contacts` | 0.36 % | 0.0296 |

**Thalanga** (ore horizon, a window of 5,000 composites of 2 m in 148 holes, 3 folds). Data: GSQ dataset DS100103, *NEQ Deposit Atlas – Thalanga* (Geological Survey of Queensland Open Data Portal, CC BY 4.0), prepared with the public Thalanga geometry study (github.com/Ndonde79/thalanga-geometry); scripts in `examples/uncertainty/thalanga_*.py`. AUC is 0.82–0.93, and Brier 0.09–0.11
against climatology 0.15–0.19. The warp was accepted in 2 of 3 folds with small gains. Probabilities are calibrated
up to P = 0.6. Above that, isotonic recalibration (learned on two folds, applied to the third) corrects them, from 0.88
predicted / 0.71 observed to 0.87 / 0.86. Brier is unchanged and AUC falls from 0.883 to 0.866.

## Building and testing

`src/deeprbf4_bindings.cpp` is always part of the module. `tests/uncertainty/` holds the pytest suites: native module
against a NumPy reference, native ports against the Python reference, the reference checks themselves, and the
modelling tools. `ctest` runs `uncertainty_core_vs_reference`, the header-only core against a case exported from the
Python reference. `RUN_ENGINE_ACCEPTANCE.ps1 -Rebuild` builds on Windows, runs the full suite and checks that the
package, native and `v4` versions agree.

## Limitations

- The realisations simulate the linear kernel only; the cubic kernel ($r^3$) needs its own spectral law.
- Grid evaluation is direct, tiled (`evaluate_tiled`) or octree. It does not yet use the H-matrix.
- `select_holes` needs about 200 realisations or more. With a large nugget, outcomes along a hole are nearly unique,
  and the cross-fitted estimate is then conservative.
- Indicator models of thin units (Thalanga) are overconfident above P = 0.6 unless recalibrated. Contact coding is
  preferred where contacts are logged.
- Faults are inputs. Learned faults and topology uncertainty are not included.

# Lode modelling and tiled evaluation

## Anisotropy and tiled evaluation (`deeprbf.evaluate`)

`Anisotropy(strike, dip, plunge, ratios)` gives orthonormal axes (major along the plunge in the plane, semi in the
plane, minor normal to it; right-hand rule, the plane dips to `strike + 90`) and `transform(P, centre)`, the scaled
coordinates in which the isotropic kernel acts: $P' = \mathrm{diag}(1/r)\,A\,(P - c)$.

`evaluate_tiled(X, f, nodes, tau, anisotropy, tile, margin, max_points, thin_cell, fill)` sorts the nodes into
plan-view tiles. Each tile is solved with `interpolate` on the data inside the tile plus `margin`; above `max_points`
the outside data ($f > 0$) are thinned on a voxel grid first, then inside and contact points. With one tile covering the
model the result equals the global solve to $10^{-8}$ (test `test_tiled_equals_global_when_one_tile_covers_all`).

## Lodes (`deeprbf.lodes`)

| Function | Does |
| --- | --- |
| `geometry_samples(samples, type_col, use)` | keeps the sample types that define geometry (`drillhole` by default; `channel`, `blasthole` flagged out) |
| `build_intercepts(samples, ore_col, ..., max_internal_waste)` | one intercept per ore run per hole; returns the intercept table and member samples |
| `VeinFrame(strike, dip)` | vein frame: `u` along strike, `v` up dip, `w` across the plane |
| `link_intercepts(I, members, samples, frame, tol0, tol1, range_strike, range_dip, local_radius, min_holes)` | lodes, numbered by number of holes |
| `compare_frames(I, members, samples, frames)` | lodes, ore captured and share in the five largest lodes, per frame |
| `lode_fields(samples, I, members, nodes, anisotropy, tau, window, outside_value, clip, close_range)` | one field per lode on the shared nodes |
| `assemble_categorical(fields, below)` | one label per node through `uncertainty.categorical`; larger lodes take precedence |

**Linking.** Candidates are intercept pairs in different holes within the in-plane ellipse
$(\Delta u / R_s)^2 + (\Delta v / R_d)^2 \le 1$ and with $|\Delta w| \le t_0 + t_1 d$. They are joined nearest first
(union-find). A join is refused if the two lodes share a hole, or if either intercept lies more than the tolerance from
the other lode's local plane: the median $w$ of that lode's intercepts within `local_radius`. The second rule stops
dense drilling from chaining parallel lodes.

**Per-lode fields.** For lode $L$ the data are the signed along-hole distances to $L$'s intercept in each of its holes
(negative inside, at least 0.5 m in magnitude, clipped at `clip`), and `outside_value` for samples of other holes within
`window` (scaled) of $L$. The field is evaluated with `evaluate_tiled` near $L$ and closed with a smooth maximum
$\tfrac12\left(s + c + \sqrt{(s - c)^2 + 1}\right)$, $c = d_L - $ `close_range`, where $d_L$ is the scaled distance to
$L$'s intercepts.

# Block support (`deeprbf.workflow.blocks`, 4.0.1)

| Function | Purpose |
|---|---|
| `discretise(centres, sizes, nd=(3,3,3))` | explicit nx × ny × nz discretisation points per block |
| `block_ordinary_kriging(X, v, centres, sizes, vario, search, max_data, min_data, nd)` | ordinary kriging of block averages (GSLIB frame, one neighbourhood per block as kt3d); returns estimate, variance, n_samples, n_available, status |
| `fraction_inside(triangles, centres, sizes, nd)` | share of each block inside a closed solid (exact edge rule), for tonnes and metal |
| `gslib_covariance(vario, A, B)` | covariance matrix of a `GSLIBVariogram` |

Select samples by domain (membership of the solid), not by assay; aggregate tonnes and metal from block estimates
times the block volume inside the domain. See `docs/examples/krige_inside_shell.py`.

# 4.1 methods

**Threads.** `_runtime.configure` sets `OMP_NUM_THREADS` to `DEEPRBF_THREADS` or the physical core count unless it is
already set. `threads.benchmark` fits a fixed 3,000-point linear RBF and evaluates 200,000 points; its checksum is
compared across thread counts in the acceptance record.

**H-matrix budget.** During the parallel ACA build the stored low-rank doubles are summed in a critical section;
past `lowrank_memory_mb` the remaining blocks are skipped, the H-matrix is flagged and discarded, and GMRES runs
with the exact matrix-free product and the same preconditioner.

**Trend-line frame.** The polyline is resampled at `step`, smoothed by a moving average of width `smooth`, and its
tangents t and normals n (left of travel) are stored; a point maps to (a_j + (p - l_j)·t_j, third axis,
(p - l_j)·n_j) with j the nearest line sample, then divided by the ranges.

**Smooth limits.** g = min(f, iso - e / ramp) with e the height above the topography or the distance beyond the
limit (distances in the frame's axes, scaled so all three lengths count as the limit).

**True width.** For an intercept from a to b with hole direction u, N is the normalised difference of the field
gradients at the two contacts; width = (b - a) max(|u·N|, floor); width along axis c = width / |N·c|.

**Offset volumes.** The shell moved by d metres is the zero contour of (f - iso) + d |grad f| (a first-order
boundary shift); at d = 0 it is the shell itself.

**Local contact support.** For each withheld hole, signed-distance codes of the other holes (capped at twice the
median contact-to-other-hole distance) and their contact points are fitted around each withheld contact (k nearest,
linear RBF with linear drift); a contact is unsupported when the prediction exceeds half the cap.

**Multi-domain model.** One-hot indicators Y (n x K) are solved against one LU factorisation of the augmented RBF
matrix; g_k = f_k - max_{j != k} f_j is contoured at zero for each domain, so adjacent domains share their contacts.
Block fractions are the share of sub-block points where each g_k is the largest.

**Datamine layout.** Header word 25: number of field entries; 26: pages; 27: records on the last page; entries of 7
words (name, type, record word, word within field, unit, default) from word 28, continuing at the start of the next
page when a page is full. Data pages hold floor(511 / record words) records.

**Regression kriging / KED.** KED solves [[C, F], [F', 0]] [w; m] = [c0; f0] in a moving neighbourhood. GLS
regression kriging: beta = (F'C^-1F)^-1 F'C^-1 z, simple kriging of the residuals, variance
sigma^2_SK + (f0 - F'w)'(F'C^-1F)^-1(f0 - F'w); with all data in the neighbourhood it equals KED.

**Empirical Bayes kriging.** Subsets: k-means centres, `subset_size` nearest samples. For each subset, a nugget +
structure model is fitted by weighted least squares (weights n / gamma^2), then data are simulated at the subset
locations from it and re-fitted `n_sim` times. Each node uses its nearest subset's spectrum: ordinary kriging per
member; mean of the means, variance = mean of the variances + variance of the means; quantiles of the Gaussian
mixture (lognormal members with the log transform).

**BME.** With prior mean mu and covariance C, (soft s, node x0) given the hard data is Gaussian (m, S). Interval
values s are drawn from N(m_s, S_ss) truncated to their intervals by Gibbs sampling; x0 given s is Gaussian with
mean m_0 + S_0s S_ss^-1 (s - m_s) and variance S_00 - S_0s S_ss^-1 S_s0. The posterior is the mixture over the
draws. Unbounded intervals are dropped (no information); Gaussian soft data enter as hard data with error variance.

**Truth benchmark.** Inside the shell: exp(trend + s r), r a sum of unit-variance exponential random fields (random
Fourier features, Student-t frequencies) in the frame's axes, s set by bisection to the target CV, then scaled to
the target mean. Sampling is domain-aware (inside points from inside nodes only) and trilinear, with mean-preserving
lognormal noise.

# Building from source

Requirements: CMake ≥ 3.20, a C++20 compiler (MSVC 2026 or GCC ≥ 11), Eigen 3.4, pybind11, NumPy, Python 3.11 to 3.13.

```
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDEEPRBF_EIGEN_ROOT=<eigen3> -DDEEPRBF_BUILD_TESTS=ON
cmake --build build --config Release
ctest --test-dir build -C Release
```

| Option | Default | Effect |
|---|---|---|
| `DEEPRBF_BUILD_PYTHON` | ON | build the pybind11 module |
| `DEEPRBF_BUILD_TESTS` | OFF | build the native tests |
| `DEEPRBF_PORTABLE_TESTS` | ON | native core tests without Python or ScalFMM |
| `DEEPRBF_ENABLE_OPENMP` | ON | OpenMP |
| `DEEPRBF_ENABLE_MKL` / `DEEPRBF_REQUIRE_MKL` | OFF | Intel oneMKL; `DEEPRBF_MKL_ROOT` |
| `DEEPRBF_ENABLE_SCALFMM` / `DEEPRBF_REQUIRE_SCALFMM` | OFF | ScalFMM 3; `DEEPRBF_SCALFMM_ROOT` |
| `DEEPRBF_SCALFMM_FORCE_SEQUENTIAL` | OFF | sequential FMM traversal |
| `DEEPRBF_STRICT_SCALFMM_RUNTIME` | OFF | strict ScalFMM runtime checks |
| `DEEPRBF_FAST_MATH` | OFF | fast-math compiler flags |
| `DEEPRBF_NATIVE_ARCH` | OFF | `-march=native` (non-MSVC) |
| `DEEPRBF_USE_NANOFLANN` | OFF | bundled nanoflann KD-tree |
| `DEEPRBF_EIGEN_ROOT` | (search) | Eigen include path; also `EIGEN3_ROOT` |

`pip wheel . --no-build-isolation` builds the portable wheel (OpenMP only) through `setup.py`. Results are
reproducible across platforms: the Kilamongo shells give identical volumes and body counts on Windows (MSVC) and
Linux (GCC 13).

# Testing

`ctest` runs the native tests, including a numerical regression test and the 4.0 core against the Python
reference. `python -m pytest tests` runs the Python tests (engine, `tests/uncertainty`) with the built module on
`PYTHONPATH`; `test_svgp.py` needs PyTorch and Windows-only bootstrap tests skip
elsewhere. `benchmarks/` holds the scripts and stored results
behind the numbers of the papers (see `benchmarks/README.md`); `benchmarks/rerun_software_paper.py` repeats the checks of the
software paper and compares them with the stored results.

# Versioning

Releases follow semantic versioning. The version is set in `CMakeLists.txt` (`DEEPRBF_VERSION_*`),
`pyproject.toml`, `deeprbf/__init__.py` and `CITATION.cff`, and must agree. On import, `deeprbf` compares its
version with `deeprbf_recovered.__version__` and raises
`ImportError: DeepRBF Python X requires native X; loaded Y` if they differ. Each GitHub release is archived by
Zenodo with its own DOI.

| Version | Notes |
|---|---|
| 3.4.0 | first public source release (DOI 10.5281/zenodo.24232967) |
| 3.4.1 | signed-distance example uses a constant drift; Windows-only test skipped elsewhere (DOI 10.5281/zenodo.24241552) |
| 3.4.2 | regularisation sign fixed for the linear and multiquadric kernels; B3/B5 benchmark additions; these manuals (DOI 10.5281/zenodo.24246601) |
| 3.5.0 | tabulated kernel evaluation; H-matrix/ACA product with hybrid preconditioner and exact residual check; benchmark B7 |
| 3.5.1 | symmetric two-level preconditioner |
| 4.0.0 | geometry uncertainty (`deeprbf.uncertainty`), tiled evaluation and anisotropy (`deeprbf.evaluate`), lode modelling (`deeprbf.lodes`); one build; Python 3.11–3.13 |
| 4.1.0 | kernel catalogue, H-matrix memory budget, trend-line frame, smooth limits, Datamine input, block support and the other items under *4.1 methods*; includes 4.0.1 to 4.0.5 (DOI 10.5281/zenodo.25518177) |
| 4.2.0 | trend-surface frame, withheld-share threshold, spacing per axis, timing and memory in the report, unbiased order correction in `sis_gslib` |

# References

Journel, A.G., 1974. Geostatistics for conditional simulation of ore bodies. Economic Geology 69, 673–687.

Matheron, G., 1973. The intrinsic random functions and their applications. Advances in Applied Probability 5,
439–468.

Rippa, S., 1999. An algorithm for selecting a good value for the parameter c in radial basis function
interpolation. Advances in Computational Mathematics 11, 193–210.

Deutsch, C.V., Journel, A.G., 1998. GSLIB: Geostatistical Software Library and User's Guide, 2nd ed. Oxford
University Press, New York.

McLennan, J.A., Deutsch, C.V., 2006. BOUNDSIM: implicit boundary modeling. Centre for Computational
Geostatistics Report 8, University of Alberta.

Geological Survey of Queensland. NEQ Deposit Atlas – Thalanga (dataset DS100103). Queensland Government Open Data
Portal, https://www.data.qld.gov.au/dataset/ds100103. Licence CC BY 4.0.

Gonçalves, Í.G., Nwaila, G.T., 2026. Scalable variational Gaussian process framework for implicit geological
modelling and compositional grade interpolation. Artificial Intelligence in Geosciences 7(2), 100218.
https://doi.org/10.1016/j.aiig.2026.100218

Wang, J., Zhao, H., Bi, L., Wang, L., 2018. Implicit 3D modeling of ore body from geological boundary data
using Hermite radial basis functions. Minerals 8(10), 443. https://doi.org/10.3390/min8100443
