# DeepRBF 4.0 core: fast LOO, conditional shell realisations, learned warp

Theory and mathematics are in the companion document *DeepRBF 4.0 — theory, mathematics and implementation*.

## Contents

| Path | What it is |
| --- | --- |
| `python/deeprbf4_ref.py` | NumPy/SciPy reference: Rippa LOO (exact, probing, Hutchinson), block leave-one-hole-out, nugget tuning, REML slope, spectral simulation, conditional realisations, velocity-field warp with acceptance tests, `run_pipeline` |
| `python/deeprbf4_decision.py` | Decision layer: tonnage P10/P50/P90, drill targeting (entropy and ensemble value of information, greedy), precedence categorical domains, known-fault blocks (experimental), adaptive octree |
| `cpp/deeprbf4.hpp` | Header-only C++17/OpenMP core: `SaddleOperator`, `Solver`, `Evaluator` interfaces; GMRES and dense LU; LOO exact/probing; REML slope; `SpectralField`; `conditional_realisations`; `VelocityWarp` (RK4 flow, Lipschitz bound, Jacobian determinant) |
| `cpp/deeprbf4_decision.hpp` | C++ ports: `loho_block`, `slope_loho`, `slope_contacts`, `select_holes` (cross-fitted VOI), `categorical`, `fault_block_id`, `adaptive_evaluate` |
| `cpp/bindings.cpp` | pybind11 module `_deeprbf4`: `loo`, `realisations` (with `target_nugget`, tonnes, masks), `VelocityWarp`, `loho`, `slope_loho`, `slope_contacts`, `select_holes`, `categorical`, `fault_block_id`, `adaptive_evaluate`. The engine's `deeprbf_recovered.v4` has the same API |
| `tests/test_decision_cpp.py` | C++ ports against the Python reference |
| `examples/uncertainty/` | Synthetic quickstart (default), SYN-LODE and Thalanga (GSQ DS100103) validation scripts |
| `tests/test_ref.py` | 14 verification tests of the reference (brute-force LOO, calibration, warp gain and fallback, pipeline) |
| `tests/test_decision.py` | 8 tests of the decision layer, including drilling the chosen hole and re-running the model |
| `tests/test_core.cpp`, `tests/export_case.py` | C++ tests and cross-check against Python |
| `tests/test_bindings.py` | Bindings vs reference |
| `CMakeLists.txt` | Build for Windows (MSVC) and Linux |

## Build

```bash
pip install pybind11
cmake -S . -B build -Dpybind11_DIR="$(python -m pybind11 --cmakedir)"
cmake --build build --config Release
python -I tests/test_ref.py
python -I tests/test_decision.py
python -I tests/export_case.py case.txt && ./build/test_core case.txt
python -I tests/test_bindings.py
```

## Wiring into the DeepRBF engine (the only engine-specific work)

1. **Operator.** Implement `deeprbf4::SaddleOperator::apply(x, y)` with the existing ScalFMM mat-vec for `[[K + b*tau*I, P],[P^T, 0]]`, where `K(r) = -b r`. If the engine uses `phi(r) = r`, negate the kernel block. The interpolant is unchanged; only the sign of lambda flips.
2. **Solver.** Wrap the engine's preconditioned Krylov solver as `deeprbf4::Solver::solve(B, rhs, x)`. Keep the preconditioner built once. It is reused for every probe and realisation, and `x` arrives as a warm start.
3. **Evaluator.** Wrap FMM evaluation at grid nodes as `deeprbf4::Evaluator::eval`.
4. **Bindings.** Replace `DenseSaddle`/`DenseLU`/`DirectEvaluator` in `bindings.cpp` with the three adapters. The Python signatures don't change.

## Production rules built in

- Slope (amplitude of the realisations): `slope_contacts` for implicit geometry data (calibrated on contact positions at withheld holes), `slope_loho` for indicator data; REML only without hole ids.
- `target_nugget`: 1 for sample support, the block variance-reduction factor for blocks, 0 for smooth geometry.
- Drill targeting uses the cross-fitted value of information; picks stop when no hole removes variance.

- Tune the nugget first (`tune_nugget`), then the warp, so a warp never compensates for a wrong nugget.
- A warp is accepted only if the withheld-hole error on check holes (never used for tuning) improves by more than 10%, and 0.2 < det J < 5 everywhere on the check grid. Otherwise the identity is used.
- Probing LOO is verified against exact LOO on a subset before use. Leave-one-hole-out is exact on the dense path.
- All realisations use deterministic seeds (audit reproducibility).
- Withheld-hole errors support geometry decisions; they are not a measure of the resource model.

## Licence note

The warp (component 3) is the commercial differentiator. Keep it in a private repository until the licensing decision is made. Components 1 and 2 can go into the public BSD-3 release.
