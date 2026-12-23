# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""The whole path on deposits whose shape and grades are known: drill-hole tables -> shell -> block grades, against the truth.

    python known_deposit.py [SPACING ...] [--cases N]        (default 40 60, five cases each)

A curved lens dips 30 degrees to the east and is 4 to 14 m thick. Its log grade is a Gaussian field with an exponential
covariance (practical range 120 m along the lens, 12 m across it) plus 20% random variation; the mean is 3 g/t inside and
0.05 g/t outside. Holes are drilled to the west at 60 degrees and flatten by 1 degree every 30 m, so the desurvey is tested too. The script writes collar, survey
and assay tables, runs the shell workflow, fits a variogram to the composites inside the shell, kriges 10 x 10 x 4 m blocks and
compares shell and blocks with the truth. Output: results/known_deposit_<version>.jsonl; tables and shells in results/known_deposit/."""
import json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
import deeprbf_recovered as d
from deeprbf.workflow import blocks, mesh, shell
from deeprbf.workflow.anisotropy import axes
sys.path.insert(0, str(Path(__file__).resolve().parent / 'ore_shell_study'))
from grade_inside_shell import variogram

RES = Path(os.environ.get('DEEPRBF_BENCH_OUT') or Path(__file__).resolve().parent / 'results'); WORK = RES / 'known_deposit'; CUT, MEAN, SIG, NUG = .5, 3., .6, .2
R = axes(30., 90., 90.); O = np.array([300., 300., 150.]); SIZE = np.array([10., 10., 4.])


class Deposit:
    def __init__(self, seed):
        r = np.random.default_rng(seed); n = 3000; self.p = r.uniform(0, 2 * np.pi, 4)
        k = r.normal(size=(n, 3)) / np.abs(r.normal(size=(n, 1))); self.k = k * 3 / np.array([120., 120., 12.]); self.w = r.uniform(0, 2 * np.pi, n)      # frequencies of the exponential covariance
    def frame(self, P): return (np.asarray(P, float) - O) @ R.T
    def inside(self, P):
        a, b, c = self.frame(P).T; mid = 7 * np.sin(b / 45 + self.p[0]) + 5 * np.cos(a / 55 + self.p[1]); t = 9 + 5 * np.sin(a / 60 + b / 80 + self.p[2])
        return (np.abs(c - mid) < t / 2) & (np.hypot(a / 130, b / 170) < 1)
    def field(self, P):
        U = self.frame(P)
        return np.concatenate([np.zeros(0)] + [np.cos(U[i:i + 4000] @ self.k.T + self.w).sum(1) for i in range(0, len(U), 4000)]) * np.sqrt(2 / len(self.w))
    def grade(self, P, rng=None):
        """With rng: grades of drill core, ten points a metre, with one random value a metre. Without: their expected value,
        which is what a block average tends to."""
        o = self.inside(P); g = np.full(len(P), .05); s = np.sqrt(1 - NUG) * self.field(np.asarray(P)[o]); e = np.sqrt(NUG) * np.repeat(rng.normal(size=len(P) // 10), 10)[o] if rng is not None else NUG * SIG / 2
        g[o] = MEAN * np.exp(SIG * (s + e) - SIG ** 2 / 2)
        if rng is not None: g[~o] = .05 * np.exp(.8 * np.repeat(rng.normal(size=len(P) // 10), 10)[~o] - .32)
        return g


def drill(dep, spacing, rng):
    C, S, A, M = [], [], [], []
    for i, x in enumerate(np.arange(100 + rng.uniform(0, spacing), 540, spacing)):
        for j, y in enumerate(np.arange(100 + rng.uniform(0, spacing), 500, spacing)):
            h = f'H{i:02d}{j:02d}'; p = np.array([x + rng.normal(0, 3), y + rng.normal(0, 3), 300.]); n = 300; s = np.arange(n * 10) / 10 + .05
            dip = np.radians(60 - s / 30); step = np.c_[-np.cos(dip), 0 * s, -np.sin(dip)] * .1; P = p + np.cumsum(step, 0) - step / 2; U = -dep.frame(P)[:, 2]; m = int(np.searchsorted(-U, 35)) // 10; m0 = max(0, int(np.searchsorted(-U, -45)) // 10)
            if m - m0 < 5: continue
            C.append((h, *p)); S += [(h, k, 60 - k / 30, 270.) for k in range(0, m + 30, 30)]; g = dep.grade(P[m0 * 10:m * 10], rng).reshape(-1, 10).mean(1); A += [(h, m0 + k, m0 + k + 1, v) for k, v in enumerate(g)]; M += [(h, m0 + k, *z) for k, z in enumerate(P[m0 * 10:m * 10].reshape(-1, 10, 3).mean(1))]
    return pd.DataFrame(C, columns=['hole', 'x', 'y', 'z']), pd.DataFrame(S, columns=['hole', 'depth', 'dip', 'azimuth']), pd.DataFrame(A, columns=['hole', 'from', 'to', 'au']), pd.DataFrame(M, columns=['hole', 'from', 'x', 'y', 'z'])


def case(spacing, seed):
    t0 = time.time(); dep = Deposit(seed); rng = np.random.default_rng(1000 + seed); f = WORK / f'{spacing}m_{seed}'; f.mkdir(parents=True, exist_ok=True); T = drill(dep, spacing, rng)
    for t, n in zip(T, ('collar', 'survey', 'assay')): t.round(4).to_csv(f / f'{n}.csv', index=False)
    cfg = dict(name='lens', drillholes=dict(collar='collar.csv', survey='survey.csv', intervals='assay.csv', value='au', columns=dict(hole='hole', x='x', y='y', z='z', depth='depth', dip='dip', azimuth='azimuth', from_='from', to='to'), dip_positive_down=True, composite_length=1.0), cutoff=CUT, method='indicator',
               trend=dict(pitch=90, ranges=[4 * spacing, 4 * spacing, 15], surface=dict(bandwidth=spacing, neighbours=12)), interpolant=dict(kernel='spherical', sill=1., nugget=.2, drift='constant'),
               surface=dict(iso='withheld_share', spacing=[5, 5, 2], min_volume=2000., padding=30., distance_limit=dict(lengths=[spacing / 2, spacing / 2, 15], bridge=.8 * spacing, data='all')), validation=dict(folds=5, seed=0), geometry=dict(enabled=False), output_dir='out')
    json.dump(cfg, open(f / 'settings.json', 'w'), indent=1); rep = shell.run(cfg, str(f)); F = np.load(f / 'out' / 'lens_field.npy'); g = rep['wireframe']['grid']; h = np.broadcast_to(g['spacing'], 3); iso = rep['wireframe']['iso']; ax = [g['lo'][i] + h[i] * np.arange(F.shape[i]) for i in range(3)]; I = RegularGridInterpolator(ax, F, bounds_error=False, fill_value=-1)
    c = pd.read_csv(f / 'out' / 'lens_composites.csv'); z = c.merge(T[3], on=['hole', 'from']); ds = float(np.linalg.norm(z[['X', 'Y', 'Z']].to_numpy() - z[['x', 'y', 'z']].to_numpy(), axis=1).max()); Q = rng.uniform([90, 90, 0], [520, 510, 300], (400000, 3)); t, m = dep.inside(Q), I(Q) >= iso; box = 430 * 420 * 300.
    k = I(c[['X', 'Y', 'Z']]) >= iso; q = c[k].reset_index(drop=True); X, v = q[['X', 'Y', 'Z']].to_numpy(), q.value.to_numpy(); vm, _, _ = variogram(X, v, q.hole.to_numpy(), R); s2 = float(v.var())
    V = d.GSLIBVariogram(vm['nugget'] * s2, [d.GSLIBStructure('spherical', vm['c1'] * s2, vm['along1'], vm['along1'], vm['across1'], 90, 30, 0), d.GSLIBStructure('spherical', vm['c2'] * s2, vm['along2'], vm['along2'], vm['across2'], 90, 30, 0)]); S = d.SearchEllipsoid(3 * spacing, 3 * spacing, 15, 90, 30, 0)
    Vm, Fm = mesh.contour(F, ax, iso); cen = np.stack(np.meshgrid(*[np.arange(l + z / 2, u, z) for l, u, z in zip(Vm.min(0) // SIZE * SIZE, Vm.max(0) + SIZE, SIZE)], indexing='ij'), -1).reshape(-1, 3); cen = cen[cKDTree(Vm).query(cen)[0] <= 25]
    share, _ = blocks.fraction_inside(Vm[Fm], cen, SIZE, (4, 4, 4)); cen, share = cen[share > 0], share[share > 0]; b = blocks.block_ordinary_kriging(X, v, cen, SIZE, V, S, 24, 4); ok = b['status'] == 'ok'
    D = blocks.discretise(cen, SIZE, (5, 5, 4)); n = D.shape[1]; o = dep.inside(D.reshape(-1, 3)).reshape(-1, n); tg = dep.grade(D.reshape(-1, 3)).reshape(-1, n); tm = np.where(o.any(1), (tg * o).sum(1) / np.maximum(o.sum(1), 1), np.nan); u = ok & (share >= .5) & (o.mean(1) >= .5); e = b['estimate']
    pd.DataFrame(dict(X=cen[:, 0], Y=cen[:, 1], Z=cen[:, 2], share=share, estimate=e, true_ore_grade=tm, true_share=o.mean(1))).round(4).to_csv(f / 'blocks.csv', index=False)
    tv, mv = t.mean() * box, rep['wireframe']['volume_m3']; tmean = float(dep.grade(Q[t]).mean()); em = float((share * ok * np.nan_to_num(e)).sum() / (share * ok).sum())
    return dict(spacing=spacing, seed=seed, version=d.__version__, holes=len(T[0]), composites=len(c), ore_share=round(float((c.value >= CUT).mean()), 4), threshold=round(iso, 3), true_volume=round(tv), shell_volume=mv, volume_ratio=round(mv / tv, 3), dice=round(float(2 * (t & m).sum() / (t.sum() + m.sum())), 3), bodies=rep['wireframe']['bodies_kept'], f1_withheld=rep['withheld_holes']['f1'], desurvey_max_error_m=round(ds, 3), composites_located=len(z),
                variogram={a: round(float(z), 2) for a, z in vm.items()}, blocks=len(cen), blocks_compared=int(u.sum()), true_mean=round(tmean, 3), block_mean=round(em, 3), correlation=round(float(np.corrcoef(e[u], tm[u])[0, 1]), 3), slope=round(float(np.polyfit(e[u], tm[u], 1)[0]), 3), rmse=round(float(np.sqrt(np.mean((e[u] - tm[u]) ** 2))), 3), rmse_of_mean=round(float(tm[u].std()), 3), metal_ratio=round(mv * em / (tv * tmean), 3), seconds=round(time.time() - t0, 1))


if __name__ == '__main__':
    a = sys.argv[1:]; N = int(a[a.index('--cases') + 1]) if '--cases' in a else 5; sp = [int(x) for x in (a[:a.index('--cases')] if '--cases' in a else a)] or [40, 60]; out = open(RES / f'known_deposit_{d.__version__}.jsonl', 'w')
    for s in sp:
        for i in range(N): r = case(s, i); out.write(json.dumps(r) + '\n'); out.flush(); print(json.dumps(r), flush=True)
