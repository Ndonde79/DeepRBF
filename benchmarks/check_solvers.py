# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Agreement of the solvers: the same drillhole-like data fitted by the dense, sparse and iterative solvers.

    python check_solvers.py [N ...]        (default 3000 6000)

For each kernel the fields are compared at 20,000 other points. max_rel_diff is the largest difference from the dense
solution, as a share of the range of the dense field. One JSON line per case; also in results/check_solvers_<version>.jsonl."""
import json, os, sys, time
from pathlib import Path
import numpy as np
import deeprbf_recovered as n
from bench_repeats import cloud

M = n.NativeExactRBFImplicitModel
OUT = Path(os.environ.get('DEEPRBF_BENCH_OUT') or Path(__file__).resolve().parent / 'results') / f'check_solvers_{n.__version__}.jsonl'


def use(solver):
    M.set_sparse_solver(False); M.force_iterative_solver(False); M.set_hmatrix('auto'); M.set_dense_direct_limit(10 ** 6); M.set_dense_memory_limit_mb(1e6)
    if solver == 'sparse': M.set_sparse_solver(True); M.set_dense_direct_limit(1)
    if solver.startswith('gmres'): M.force_iterative_solver(True); M.set_hmatrix('on' if solver == 'gmres_hmatrix' else 'off')


def main(sizes):
    OUT.parent.mkdir(exist_ok=True); lines = []
    for N in sizes:
        X, y, rg = cloud(N); Q = (X[rg.integers(0, len(X), 20000)] + rg.normal(0, 1, (20000, 3)) * [10, 10, 15]).tolist()
        for kernel in ('spherical', 'gen_cauchy', 'exponential', 'linear'):
            ref = None
            for solver in ('dense', 'sparse', 'gmres_exact', 'gmres_hmatrix'):
                if solver == 'sparse' and kernel != 'spherical': continue
                use(solver); m = M(kernel, 60.0, 0.25); m.set_drift('constant'); t = time.perf_counter(); m.fit(X.tolist(), y.tolist()); t = time.perf_counter() - t
                p = np.asarray(m.predict(Q)); ref = p if solver == 'dense' else ref
                r = dict(n=N, kernel=kernel, solver=solver, backend=m.solver_backend(), fit_s=round(t, 2), max_rel_diff=float(np.abs(p - ref).max() / np.ptp(ref)))
                lines.append(json.dumps(r)); print(lines[-1], flush=True)
    OUT.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__': main([int(a) for a in sys.argv[1:]] or [3000, 6000])
