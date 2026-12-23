# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Repeated timings on one machine and one release: every case runs five times, each time in a new process, and the summary gives
the median and the range. Written for the paper's performance tables (bench_deeprbf.py runs each case once).

    python bench_repeats.py [--repeats 5] [--quick] [--settings FOLDER]

Scaling   drillhole-like points (holes about 25 m apart, 2 m samples, 60 per hole), range 60 m along and 12 m across the body,
          nugget 0.2 of the sill, constant drift. DeepRBF spherical (sparse) and gen_cauchy (H-matrix), 5,000 to 80,000 points;
          dense LU to 10,000 as the reference; SciPy RBFInterpolator with 50 neighbours, and with all points to 10,000.
          Each case also predicts 100,000 points and reports the largest residual at 1,000 data points and the peak memory.
Workflow  Kilamongo South (examples/kilamongo), indicator method, spherical and gen_cauchy, and the settings files in FOLDER.
Results   results/repeats_<version>.jsonl (every run) and results/repeats_<version>_summary.csv (median, min, max)."""
import argparse, copy, json, os, platform, subprocess, sys, tempfile, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent; KILA = HERE.parent / 'examples' / 'kilamongo'


def cloud(n, seed=3, per=60):
    rg = np.random.default_rng(seed); holes = int(np.ceil(n / per)); g = int(np.ceil(np.sqrt(holes))); i = np.arange(holes); t = np.arange(per) * 2.0
    c = np.c_[(i % g) * 25.0, (i // g) * 25.0] + rg.normal(0, 3, (holes, 2))
    X = np.stack([np.repeat(c[:, 0], per), np.repeat(c[:, 1], per) + 0.5 * np.tile(t, holes), -0.866 * np.tile(t, holes)], 1)[:n]
    z = X[:, 2] + 60 + 15 * np.sin(X[:, 0] / 80) + 10 * np.cos(X[:, 1] / 110); y = ((np.abs(z) < 6) ^ (rg.random(n) < 0.05)).astype(float)
    return X * [1.0, 1.0, 5.0], y, rg


def peak_mb():
    try:
        import psutil; m = psutil.Process().memory_info(); return round(getattr(m, 'peak_wset', m.rss) / 1e6)
    except ImportError: pass
    try:
        import resource; return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e3)
    except ImportError: return None


def scaling(c):
    X, y, rg = cloud(c['n']); Q = X[rg.integers(0, len(X), c['m'])] + rg.normal(0, 1, (c['m'], 3)) * [10, 10, 15]; reg = 0.25; clock = time.perf_counter
    if c['solver'].startswith('scipy'):
        from scipy.interpolate import RBFInterpolator
        t = clock(); f = RBFInterpolator(X, y, neighbors=50 if c['solver'] == 'scipy_50' else None, kernel='linear', smoothing=reg * 40.0); a = clock() - t
        t = clock(); f(Q); return dict(fit_s=a, predict_s=clock() - t, backend='scipy', max_residual=None, peak_mb=peak_mb())
    import deeprbf._runtime, deeprbf_recovered as n
    M = n.NativeExactRBFImplicitModel; XL, YL, QL = X.tolist(), y.tolist(), Q.tolist()
    if c['solver'] == 'dense': M.set_dense_direct_limit(10 ** 7); M.set_dense_memory_limit_mb(1e6); M.set_sparse_solver(False)
    elif c['solver'] == 'sparse': M.set_sparse_solver(True); M.set_dense_direct_limit(1)
    else: M.force_iterative_solver(True); M.set_hmatrix('on')
    m = M(c['kernel'], 60.0, reg); m.set_drift('constant'); t = clock(); m.fit(XL, YL); a = clock() - t
    t = clock(); m.predict(QL); b = clock() - t; mem = peak_mb(); i = rg.integers(0, len(X), 1000); w = np.asarray(m.weights() if callable(m.weights) else m.weights)[:len(X)]
    return dict(fit_s=a, predict_s=b, backend=m.solver_backend(), max_residual=float(np.abs(y[i] - np.asarray(m.predict(X[i].tolist())) - reg * w[i]).max()), peak_mb=mem)


def workflow(c):
    import deeprbf._runtime
    from deeprbf.workflow import shell
    cfg = json.loads(Path(c['settings']).read_text())
    if c.get('kernel'): cfg['interpolant']['kernel'] = c['kernel']
    if cfg.get('validation', {}).get('reference'): cfg['validation'].pop('reference')
    with tempfile.TemporaryDirectory() as d:
        cfg['output_dir'] = d; r = shell.run(cfg, str(Path(c['settings']).parent))
    return dict(fit_s=r['timing']['fit'], predict_s=r['timing']['field_evaluation'], limits_s=r['timing']['limits_and_small_bodies'], contour_s=r['timing']['marching_cubes'], total_s=r['seconds'], nodes=r['model']['nodes']['evaluated'],
                backend=r['model']['backend'], n=r['model']['constraints'], volume_m3=r['wireframe']['volume_m3'], bodies=r['wireframe']['bodies_kept'], peak_mb=peak_mb())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('--repeats', type=int, default=5); ap.add_argument('--quick', action='store_true'); ap.add_argument('--settings'); ap.add_argument('--case'); a = ap.parse_args()
    if a.case: c = json.loads(a.case); print('@@' + json.dumps((workflow if c['kind'] == 'workflow' else scaling)(c), default=float), flush=True); return
    import deeprbf, scipy; from deeprbf.threads import runtime_info
    out = HERE / 'results'; out.mkdir(exist_ok=True); tag = deeprbf.__version__ + ('_quick' if a.quick else ''); f = out / f'repeats_{tag}.jsonl'; f.write_text('')
    info = dict(kind='machine', version=deeprbf.__version__, platform=platform.platform(), processor=platform.processor(), python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, started=time.strftime('%Y-%m-%d %H:%M'), **runtime_info(warn=False))
    try: import psutil; info['ram_gb'] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except ImportError: pass
    rows = []; log = lambda r: (rows.append(r), f.open('a').write(json.dumps(r, default=str) + '\n')); log(info); print(json.dumps(info, default=str), flush=True)
    S = [2000, 5000] if a.quick else [5000, 10000, 20000, 40000, 80000]; m = 5000 if a.quick else 100000; C = []
    for n in S:
        C += [dict(kind='scaling', solver='sparse', kernel='spherical', n=n, m=m), dict(kind='scaling', solver='hmatrix', kernel='gen_cauchy', n=n, m=m), dict(kind='scaling', solver='scipy_50', kernel='linear', n=n, m=m)]
        if n <= 10000: C += [dict(kind='scaling', solver='dense', kernel='spherical', n=n, m=m), dict(kind='scaling', solver='dense', kernel='gen_cauchy', n=n, m=m), dict(kind='scaling', solver='scipy_all', kernel='linear', n=n, m=m)]
    if not a.quick: C += [dict(kind='workflow', name='Kilamongo ' + k, settings=str(KILA / 'kilamongo_indicator.json'), kernel=k) for k in ('spherical', 'gen_cauchy')]
    if a.settings: C += [dict(kind='workflow', name=p.stem, settings=str(p.resolve())) for p in sorted(Path(a.settings).glob('*_surface.json'))]
    bad = set()
    for rep in range(1 if a.quick else a.repeats):                                       # whole suite, then again: slow drifts of the machine show up as spread
        for i, c in enumerate(C):
            if i in bad: continue
            t = time.perf_counter(); p = subprocess.run([sys.executable, '-W', 'ignore', __file__, '--case', json.dumps(c)], capture_output=True, text=True); L = [l for l in p.stdout.splitlines() if l.startswith('@@')]
            r = dict(c, case=i, repeat=rep + 1, wall_s=round(time.perf_counter() - t, 2), **(json.loads(L[-1][2:]) if L else dict(error=p.stderr[-600:]))); log(r); 'error' in r and bad.add(i)
            print(f"[{rep + 1}] {r.get('name') or r['solver'] + ' ' + r['kernel'] + ' ' + str(r['n'])}: " + ('ERROR ' + r['error'][-200:] if 'error' in r else f"fit {r['fit_s']:.2f} s, predict {r['predict_s']:.2f} s, {r['peak_mb']} MB"), flush=True)
    import csv
    with open(out / f'repeats_{tag}_summary.csv', 'w', newline='') as h:
        w = csv.writer(h); w.writerow(['case', 'solver', 'kernel', 'n', 'repeats', 'backend', 'fit_median', 'fit_min', 'fit_max', 'predict_median', 'predict_min', 'predict_max', 'peak_mb_median', 'max_residual'])
        for i, c in enumerate(C):
            R = [r for r in rows if r.get('case') == i and 'error' not in r]
            if R: q = lambda k: [round(float(x), 3) for x in (np.median([r[k] for r in R]), min(r[k] for r in R), max(r[k] for r in R))]; w.writerow([c.get('name', 'scaling'), c.get('solver', 'workflow'), c.get('kernel', ''), R[0].get('n'), len(R), R[0]['backend'], *q('fit_s'), *q('predict_s'), np.median([r['peak_mb'] or 0 for r in R]), max((r.get('max_residual') or 0) for r in R)])
    print('FINISHED', time.strftime('%Y-%m-%d %H:%M'), flush=True)


if __name__ == '__main__': main()
