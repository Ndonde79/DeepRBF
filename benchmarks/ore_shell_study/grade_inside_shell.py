# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Block grades inside the shells of the two Bootu Creek seams, and how well they can be predicted between holes.

    python grade_inside_shell.py

1. Builds the ore shell of each seam from settings/ (collar, survey and interval tables; threshold from withheld holes).
2. Takes the 1 m manganese composites inside the shell and fits a variogram down the hole and along the seam. Unassayed metres
   count as 0% Mn, as in the shell.
3. Kriges 10 x 10 x 2 m blocks inside the shell (ordinary block kriging, 3 x 3 x 3 points a block).
4. Checks the estimate: every composite inside the shell is kriged without its own hole.

Writes run/grade_inside_shell.json and run/blocks_west.csv, run/blocks_east.csv. The result shows how the steps join. It is not a
Mineral Resource: there is no density, and the settings are those of a test."""
import json, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
import deeprbf_recovered as d
from deeprbf.workflow import blocks, mesh, shell
from deeprbf.workflow.anisotropy import axes
from deeprbf.workflow.trend_surface import hole_centres, local_plane

HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; RES.mkdir(exist_ok=True); SIZE = np.array([10., 10., 2.]); MAX_DATA, MIN_DATA, RADIUS = 24, 4, (120., 120., 10.)


def variogram(X, v, hole, R):
    """Semivariance over variance of the capped grade: down the hole by separation, and between holes along the trend plane
    (within 2 m of the same height above the plane). One nugget and two spherical structures are fitted to both."""
    U = X @ R.T; _, h = np.unique(hole, return_inverse=True); s2 = v.var(); D, P = [], []
    for k in np.unique(h):
        i = np.flatnonzero(h == k); a, b = np.triu_indices(len(i), 1); D.append(np.c_[np.linalg.norm(U[i[a]] - U[i[b]], axis=1), .5 * (v[i[a]] - v[i[b]]) ** 2])
    for i in range(len(U)):
        j = np.arange(i + 1, len(U)); j = j[(h[j] != h[i]) & (np.abs(U[j, 2] - U[i, 2]) <= 2)]; P.append(np.c_[np.hypot(*(U[j, :2] - U[i, :2]).T), .5 * (v[j] - v[i]) ** 2])
    def bins(Q, e):
        Q = np.vstack(Q); k = np.digitize(Q[:, 0], e) - 1; return np.array([(Q[k == b, 0].mean(), Q[k == b, 1].mean() / s2, (k == b).sum()) for b in range(len(e) - 1) if (k == b).sum() >= 50])
    down, plane = bins(D, np.arange(.5, 21, 1.)), bins(P, np.r_[5, 15, 25, 35, 50, 70, 90, 120]); sph = lambda x: np.where(x < 1, 1.5 * x - .5 * x ** 3, 1.)
    g = lambda p, across, along: p[0] + p[1] * sph(np.hypot(across / p[2], along / p[4])) + (1 - p[0] - p[1]) * sph(np.hypot(across / p[3], along / p[5]))
    f = lambda p: np.r_[(g(p, down[:, 0], 0) - down[:, 1]) * np.sqrt(down[:, 2] / down[:, 2].max()), (g(p, 0, plane[:, 0]) - plane[:, 1]) * np.sqrt(plane[:, 2] / plane[:, 2].max())]
    p = least_squares(f, [.3, .4, 3., 10., 15., 40.], bounds=([0, 0, 1, 4, 5, 10], [.6, .4, 8, 40, 40, 120])).x
    return dict(nugget=p[0], c1=p[1], c2=1 - p[0] - p[1], across1=p[2], across2=p[3], along1=p[4], along2=p[5]), down, plane


def seam(name):
    t0 = time.time(); cfg = json.load(open(HERE / 'settings' / f'{name}_surface.json')); cfg['output_dir'] = str(RES / f'grade_{name}'); cfg['geometry'] = dict(enabled=False)
    rep = shell.run(cfg, str(HERE / 'settings')); out = RES / f'grade_{name}'; t1 = time.time(); F = np.load(next(out.glob('*_field.npy'))); g = rep['wireframe']['grid']; iso = rep['wireframe']['iso']; h = np.broadcast_to(g['spacing'], 3); ax = [g['lo'][i] + h[i] * np.arange(F.shape[i]) for i in range(3)]
    c = pd.read_csv(HERE / 'data' / 'bootu_composites_1m.csv'); c = c[c.hole.isin(pd.read_csv(HERE / 'settings' / f'{name}_north_collar.csv').HoleID)].reset_index(drop=True); dip, daz = local_plane(hole_centres(c[['X', 'Y', 'Z']], c.o == 1, c.hole))
    c = c[RegularGridInterpolator(ax, F, bounds_error=False, fill_value=-1)(c[['X', 'Y', 'Z']]) >= iso].reset_index(drop=True); X, v = c[['X', 'Y', 'Z']].to_numpy(), c.mn0.to_numpy()
    m, down, plane = variogram(X, v, c.hole.to_numpy(), axes(dip, daz, 90.)); s2 = float(v.var())                       # GSLIB angles: azimuth = dip azimuth, dip positive downwards
    V = d.GSLIBVariogram(m['nugget'] * s2, [d.GSLIBStructure('spherical', m['c1'] * s2, m['along1'], m['along1'], m['across1'], daz, dip, 0), d.GSLIBStructure('spherical', m['c2'] * s2, m['along2'], m['along2'], m['across2'], daz, dip, 0)]); S = d.SearchEllipsoid(*RADIUS, daz, dip, 0)
    Vm, Fm = mesh.contour(F, ax, iso); cen = np.stack(np.meshgrid(*[np.arange(l + z / 2, u, z) for l, u, z in zip(Vm.min(0) // SIZE * SIZE, Vm.max(0) + SIZE, SIZE)], indexing='ij'), -1).reshape(-1, 3)
    near = cKDTree(Vm).query(cen)[0] <= 30; cen = cen[near]; share, _ = blocks.fraction_inside(Vm[Fm], cen, SIZE, (4, 4, 4)); cen, share = cen[share > 0], share[share > 0]
    k = blocks.block_ordinary_kriging(X, v, cen, SIZE, V, S, MAX_DATA, MIN_DATA); ok = k['status'] == 'ok'; t2 = time.time()
    pd.DataFrame(dict(X=cen[:, 0], Y=cen[:, 1], Z=cen[:, 2], share_inside=share, Mn=k['estimate'], variance=k['variance'], samples=k['n_samples'])).round(4).to_csv(RES / f'blocks_{name}.csv', index=False)
    cv = np.full(len(v), np.nan)
    for q in np.unique(c.hole): te = (c.hole == q).to_numpy(); cv[te] = np.asarray(d.kriging_gslib(X[~te].tolist(), v[~te].tolist(), X[te].tolist(), V, S, max_data=MAX_DATA, min_data=MIN_DATA, kriging_type='ordinary')['estimate'])
    q = np.isfinite(cv); w = share * ok; H = pd.DataFrame(dict(h=c.hole, v=v, e=cv))[q].groupby('h').mean(); r = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 3)
    return dict(seam=name, version=d.__version__, shell_volume_m3=rep['wireframe']['volume_m3'], threshold=iso, dip=round(dip, 1), dip_azimuth=round(daz, 1), composites_inside=len(c), assayed_inside=int(c.assayed.sum()), holes_inside=int(c.hole.nunique()), mean_composites=round(float(v.mean()), 2), sd_composites=round(float(v.std()), 2),
                variogram={a: round(float(b), 3) for a, b in m.items()}, blocks=len(cen), blocks_volume_m3=round(float((share * SIZE.prod()).sum())), estimated_share=round(float(w.sum() / share.sum()), 4), mean_blocks=round(float((w * np.nan_to_num(k['estimate'])).sum() / w.sum()), 2), sd_blocks=round(float(k['estimate'][ok].std()), 2), min_block=round(float(k['estimate'][ok].min()), 2),
                left_out=dict(n=int(q.sum()), mean_true=round(float(v[q].mean()), 2), mean_estimate=round(float(cv[q].mean()), 2), correlation=r(v[q], cv[q]), slope=round(float(np.polyfit(cv[q], v[q], 1)[0]), 3), hole_means=dict(holes=len(H), correlation=r(H.v, H.e), slope=round(float(np.polyfit(H.e, H.v, 1)[0]), 3))),
                seconds_shell=round(t1 - t0, 1), seconds_grade=round(t2 - t1, 1), experimental_down_hole=down.round(3).tolist(), experimental_in_plane=plane.round(3).tolist())


if __name__ == '__main__':
    R = [seam(s) for s in ('west', 'east')]; json.dump(R, open(RES / 'grade_inside_shell.json', 'w'), indent=1)
    for r in R: print(json.dumps({a: b for a, b in r.items() if not a.startswith('exper')}, indent=1))
