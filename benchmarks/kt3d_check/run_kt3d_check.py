"""DeepRBF 3D kriging against the GSLIB kt3d Fortran code, search ellipsoid and neighbour choice included.

    git clone https://github.com/opengeostat/pygslib            (commit c26c3bf was used)
    python run_kt3d_check.py path/to/pygslib [--freeze] [--superblocks N]
    python run_kt3d_check.py --stored                           (no Fortran needed)

The Fortran is compiled here with gfortran in double precision; it is not distributed with DeepRBF (see its own GPL and
GSLIB notices). kt3d_driver.f90 only passes data in and out. Three facts about this kt3d matter for the comparison:
  1. its Gaussian structure is exp(-(3h/a)^2); DeepRBF uses exp(-3(h/a)^2). The same model needs a * sqrt(3) in kt3d;
  2. its super-block search compares block corners, so with a flat, rotated ellipsoid it can skip a block that the
     ellipsoid crosses. One super block (an exhaustive search) is used here;
  3. ordinary kriging with one sample found is left unestimated and simple kriging with one sample returns that sample.
     DeepRBF solves the one-sample system. Targets with one sample are therefore counted, not compared.
--stored compares with the kt3d estimates of the 84 cases kept in kt3d_estimates.npz, together with the data they were made from.
--superblocks N counts the estimates that change when kt3d searches with an N x N x N super-block grid (10 is used in the papers).
--freeze writes a small reference for the test suite (tests/data/kt3d_reference.json)."""
import json, os, subprocess, sys, tempfile
import numpy as np, pandas as pd
import deeprbf_recovered as nat

HERE = os.path.dirname(os.path.abspath(__file__)); CODE = dict(spherical=1, exponential=2, gaussian=3)
CASES = [  # name, nugget, structures (type, cc, a1, a2, a3, azimuth, dip, rake), search (r1, r2, r3, azimuth, dip, rake)
    ('spherical, isotropic', 0.0, [('spherical', 1.0, 120, 120, 120, 0, 0, 0)], (200, 200, 200, 0, 0, 0)),
    ('nugget + spherical, rotated', 0.2, [('spherical', 0.8, 120, 70, 15, 65, 20, 0)], (200, 120, 30, 65, 20, 0)),
    ('nugget + exponential, rotated with rake', 0.15, [('exponential', 0.85, 150, 60, 20, 310, 35, 25)], (220, 110, 40, 310, 35, 25)),
    ('nugget + gaussian, rotated', 0.1, [('gaussian', 0.9, 90, 60, 20, 120, 50, -30)], (160, 110, 40, 120, 50, -30)),
    ('nugget + 2 spherical, same axes', 0.25, [('spherical', 0.35, 40, 25, 6, 40, 25, 10), ('spherical', 0.4, 160, 90, 20, 40, 25, 10)], (200, 120, 35, 40, 25, 10)),
    ('nugget + spherical + exponential, different axes, search apart', 0.2, [('spherical', 0.5, 60, 40, 10, 20, 15, 0), ('exponential', 0.3, 200, 120, 40, 75, 40, 20)], (180, 140, 50, 50, 30, -15)),
    ('nugget + 3 structures, 3 orientations', 0.1, [('spherical', 0.3, 30, 20, 8, 0, 0, 0), ('spherical', 0.3, 90, 60, 20, 45, 30, 15), ('exponential', 0.3, 240, 150, 60, 100, 10, -20)], (200, 150, 60, 45, 30, 15))]


def build(src, out):
    s = os.path.join(src, 'for_code', 'kt3d'); g = os.path.join(s, 'gslib')
    subprocess.run(['gfortran', '-O2', '-w', '-ffree-line-length-none', '-fallow-argument-mismatch', '-fdefault-real-8', '-fdefault-double-8',
                    '-J' + out, '-o', os.path.join(out, 'kt3d'), os.path.join(s, 'kt3d.f90'), *[os.path.join(g, f) for f in sorted(os.listdir(g)) if f.endswith('.f90')],
                    os.path.join(HERE, 'kt3d_driver.f90')], check=True)


def kt3d(work, X, v, Q, nug, st, se, nmax, kind, mean, blocks=1):
    lo = np.r_[X, Q].min(0); sz = np.r_[X, Q].max(0) - lo + 1e-6; f = os.path.join(work, 'case.txt'); r = lambda a: ' '.join(repr(float(x)) for x in a)
    with open(f, 'w') as h:
        h.write(f"{len(X)} {len(Q)} {len(st)} {nmax} 1 {1 if kind == 'ordinary' else 0}\n{r([mean, nug])}\n{r([*se[:4], -se[4], se[5]])}\n{r(lo + sz / 2 / blocks)}\n{r(sz / blocks)}\n{blocks}\n")
        for t, c, a, b, d, az, dp, rk in st:
            q = 3 ** 0.5 if t == 'gaussian' else 1.0; h.write(f"{CODE[t]} {r([c, a * q, b * q, d * q, az, -dp, rk])}\n")
        np.savetxt(h, np.c_[X, v], fmt='%.17g'); np.savetxt(h, Q, fmt='%.17g')
    subprocess.run([os.path.join(work, 'kt3d'), f, f + '.out'], check=True, stdout=subprocess.DEVNULL)
    return np.array(open(f + '.out').read().split()[1:], float).reshape(-1, 2).T


def deeprbf(X, v, Q, nug, st, se, nmax, kind, mean):
    r = nat.kriging_gslib(X.tolist(), v.tolist(), Q.tolist(), nat.GSLIBVariogram(nug, [nat.GSLIBStructure(*s) for s in st]), nat.SearchEllipsoid(*se),
                          max_data=nmax, min_data=1, kriging_type=kind, mean=mean)
    return np.array(r['estimate']), np.array(r['variance']), np.array(r['n_samples'])


def holes(rng, n, metres, extent=400.0):
    c = rng.uniform(0, extent, (n, 2)); d = np.arange(metres) + 0.5; az, dp = np.radians(rng.uniform(0, 360, n)), np.radians(rng.uniform(55, 90, n))
    u = np.c_[np.sin(az) * np.cos(dp), np.cos(az) * np.cos(dp), -np.sin(dp)]; X = (np.c_[c, np.full(n, 100.0)][:, None] + d[None, :, None] * u[:, None]).reshape(-1, 3)
    X = X + rng.normal(0, 1e-3, X.shape); g = rng.normal(size=(6, 3)) / 60                    # no exact distance ties
    return X, np.exp(0.6 * np.sin(X @ g.T + rng.uniform(0, 6, 6)).sum(1) + rng.normal(0, 0.3, len(X)))


def data():
    """Two sets of samples and targets: synthetic holes, and the 12,167 one-metre manganese composites of Bootu Creek. 2,050 targets each."""
    rng = np.random.default_rng(42); X, v = holes(rng, 60, 60); i = rng.choice(len(X), 2000); yield 'synthetic holes', X, v, np.r_[X[i] + rng.normal(0, 1, (2000, 3)) * [25, 25, 8], X[rng.choice(len(X), 50, False)]]
    c = pd.read_csv(os.path.join(HERE, '..', 'ore_shell_study', 'data', 'bootu_composites_1m.csv')); rng = np.random.default_rng(43); X = c[['X', 'Y', 'Z']].to_numpy() + rng.normal(0, 1e-3, (len(c), 3)); i = rng.choice(len(X), 2000)
    yield 'Bootu Creek composites', X, c.mn0.to_numpy(), np.r_[X[i] + rng.normal(0, 1, (2000, 3)) * [25, 25, 8], X[rng.choice(len(X), 50, False)]]


def main(src, freeze=False, superblocks=0):
    with tempfile.TemporaryDirectory() as w:
        build(src, w)
        if superblocks:
            A = [(X, v, Q, nug, st, se, nmax, kind, float(v.mean())) for _, X, v, Q in data() for _, nug, st, se in CASES for kind in ('ordinary', 'simple') for nmax in (8, 24, 48)]
            m = sum(int((np.abs(kt3d(w, *a)[0] - kt3d(w, *a, superblocks)[0]) > 1e-6 * a[1].std()).sum()) for a in A); print(f'{superblocks} super blocks a side: {m} of {sum(len(a[2]) for a in A):,} estimates differ from the exhaustive search'); return
        if freeze:
            rng = np.random.default_rng(7); X, v = holes(rng, 12, 25, 150.0); X, v = X.round(4), v.round(4); Q = (X[rng.choice(len(X), 12, False)] + rng.normal(0, 1, (12, 3)) * [15, 15, 5]).round(4); m = 2.0
            ref = dict(source='GSLIB kt3d as distributed with PyGSLIB, commit c26c3bf, compiled in double precision, one super block', X=X.tolist(), v=v.tolist(), Q=Q.tolist(), mean=m, max_data=16, cases=[])
            for nm, nug, st, se in CASES:
                for kind in ('ordinary', 'simple'):
                    e, s = kt3d(w, X, v, Q, nug, st, se, 16, kind, m); ref['cases'].append(dict(name=nm, nugget=nug, structures=st, search=se, kriging=kind, estimate=e.tolist(), variance=s.tolist()))
            p = os.path.join(HERE, '..', '..', 'tests', 'data'); os.makedirs(p, exist_ok=True); json.dump(ref, open(os.path.join(p, 'kt3d_reference.json'), 'w')); print('reference written'); return
        rows, keep = [], {}
        for D, (what, X, v, Q) in enumerate(data()):
            keep.update({f'X{D}': X, f'v{D}': v, f'Q{D}': Q}); est = []
            for nm, nug, st, se in CASES:
                for kind in ('ordinary', 'simple'):
                    for nmax in (8, 24, 48):
                        a = (X, v, Q, nug, st, se, nmax, kind, float(v.mean())); e, s, n = deeprbf(*a); E, S = kt3d(w, *a); ok = n > 1; assert (E[ok] != -999).all() and (E[n == 0] == -999).all()
                        est.append(E); rows.append(dict(data=what, model=nm, kriging=kind, max_data=nmax, compared=int(ok.sum()), one_sample=int((n == 1).sum()), max_diff_estimate_in_sd=np.abs(e - E)[ok].max() / v.std(), max_diff_variance=np.abs(s - S)[ok].max()))
            keep[f'estimates{D}'] = np.array(est)
        np.savez_compressed(os.path.join(HERE, 'kt3d_estimates.npz'), **keep)
        T = pd.DataFrame(rows); T.to_csv(os.path.join(HERE, 'kt3d_check.csv'), index=False); print(T.to_string(float_format=lambda x: f'{x:.1e}'))


def stored():
    f = np.load(os.path.join(HERE, 'kt3d_estimates.npz')); rows = []
    for D, what in enumerate(('synthetic holes', 'Bootu Creek composites')):
        X, v, Q = f[f'X{D}'], f[f'v{D}'], f[f'Q{D}']; it = iter(f[f'estimates{D}'])
        for nm, nug, st, se in CASES:
            for kind in ('ordinary', 'simple'):
                for nmax in (8, 24, 48):
                    E = next(it); e, s, n = deeprbf(X, v, Q, nug, st, se, nmax, kind, float(v.mean())); ok = n > 1; assert (E[ok] != -999).all() and (E[n == 0] == -999).all()
                    rows.append(dict(data=what, model=nm, kriging=kind, max_data=nmax, compared=int(ok.sum()), one_sample=int((n == 1).sum()), max_diff_estimate_in_sd=np.abs(e - E)[ok].max() / v.std()))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    if '--stored' in sys.argv:
        T = stored(); out = os.environ.get('DEEPRBF_BENCH_OUT'); T.to_csv(os.path.join(out, 'kt3d_check.csv'), index=False) if out else None
        print(T.to_string(float_format=lambda x: f'{x:.1e}')); print(f'{len(T)} cases, {T.compared.sum():,} estimates, largest difference {T.max_diff_estimate_in_sd.max():.1e} of the standard deviation'); sys.exit(0)
    if len(sys.argv) < 2: raise SystemExit(__doc__)
    main(sys.argv[1], '--freeze' in sys.argv, int(sys.argv[sys.argv.index('--superblocks') + 1]) if '--superblocks' in sys.argv else 0)
