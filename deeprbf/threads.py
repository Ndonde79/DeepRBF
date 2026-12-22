# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Thread control and runtime report (4.1).

Before 4.1 the runtime pinned OpenMP to 2 threads on Windows whatever the machine had. From 4.1 the default is
the number of physical cores (logical cores when psutil is not installed). DEEPRBF_THREADS overrides it, and an
OMP_NUM_THREADS already set by the user is respected. MKL stays on its sequential layer (see _runtime.py).
"""
import os, time, warnings


def physical_cores():
    try:
        import psutil
        n = psutil.cpu_count(logical=False)
        if n: return int(n)
    except Exception:
        pass
    return int(os.cpu_count() or 1)


def default_threads():
    v = os.environ.get('DEEPRBF_THREADS', '').strip()
    if v:
        try: return max(1, int(v))
        except ValueError: warnings.warn(f'DEEPRBF_THREADS={v!r} is not an integer; using the core count')
    return physical_cores()


def _native():
    import deeprbf_recovered as n
    return n


def get_threads():
    return int(_native().get_openmp_threads())


def set_threads(n):
    """Set the OpenMP thread count for native calls in this process. Returns the count in effect."""
    n = max(1, int(n)); _native().set_openmp_threads(n); return get_threads()


def runtime_info(warn=True):
    """Threads, cores and native backends in effect. Warns when OpenMP has fewer threads than physical cores."""
    n = _native(); t = get_threads(); c = physical_cores()
    info = dict(openmp=bool(n.__has_openmp__), threads=t, physical_cores=c, logical_cores=int(os.cpu_count() or 1),
                mkl=bool(n.__has_mkl__), scalfmm=bool(n.__has_scalfmm__),
                OMP_NUM_THREADS=os.environ.get('OMP_NUM_THREADS'), DEEPRBF_THREADS=os.environ.get('DEEPRBF_THREADS'),
                under_threaded=bool(n.__has_openmp__) and t < c)
    if warn and info['under_threaded']:
        warnings.warn(f'DeepRBF OpenMP is using {t} of {c} physical cores (OMP_NUM_THREADS={info["OMP_NUM_THREADS"]}). '
                      'Set DEEPRBF_THREADS or call deeprbf.threads.set_threads() for full speed.', RuntimeWarning)
    return info


def benchmark(n_points=3000, n_eval=200000, threads=None, seed=0, repeats=3):
    """Timed fixed RBF fit + evaluation (native exact RBF, linear kernel, linear drift), for acceptance records and
    slowdown checks. Returns the best of `repeats` timings, throughput and a checksum so runs with different thread
    counts can be compared for identical results."""
    import numpy as np
    n = _native(); old = get_threads()
    if threads: set_threads(threads)
    try:
        rng = np.random.default_rng(seed)
        x = rng.uniform(0, 1000, (n_points, 3)); f = np.sin(x[:, 0] / 150) + np.cos(x[:, 1] / 200) + x[:, 2] / 1000
        x = x - x.mean(0); q = (rng.uniform(0, 1000, (n_eval, 3)) - 500).tolist(); X = x.tolist(); F = f.tolist()
        fit_s, ev_s, out = [], [], None
        for _ in range(repeats):
            m = n.NativeExactRBFImplicitModel('linear', 1.0, 1e-6); m.set_drift('linear')
            t0 = time.perf_counter(); m.fit(X, F); t1 = time.perf_counter(); out = m.predict(q); t2 = time.perf_counter()
            fit_s.append(t1 - t0); ev_s.append(t2 - t1)
        out = np.asarray(out, float)
        return dict(threads=get_threads(), n_points=n_points, n_eval=n_eval, fit_s=round(min(fit_s), 4),
                    eval_s=round(min(ev_s), 4), eval_points_per_s=int(n_eval / max(min(ev_s), 1e-9)),
                    checksum=float(np.round(out.sum(), 6)))
    finally:
        set_threads(old)
