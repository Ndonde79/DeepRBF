# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Tables 8 and 9: how much does the shell volume move with fewer holes, and how much with the settings?
Every volume is taken on the same grid, under the same topography and inside the same footprint (from all holes), so a thinner
data set changes only what lies between the holes. usage: python fewer_holes.py West|East"""
import sys, os, json, time, copy, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; RES = HERE / 'run'; RES.mkdir(exist_ok=True)
from deeprbf.workflow import shell as sh, mesh as ms, surfaces as sf
S = sys.argv[1]; B = str(HERE / 'settings') + '/'; OUT = RES / f'fewer_holes_{S}.jsonl'; cfg0 = json.load(open(f'{B}{S.lower()}_surface.json'))
comp, _ = sh.prepare(cfg0, B); X = comp[['X', 'Y', 'Z']].to_numpy(); ore = comp.value.to_numpy() >= .5; hole = comp.hole.astype(str).to_numpy(); H = np.array([10., 10., 1.]); lo, hi = X.min(0) - 60, X.max(0) + 60
topo = sf.read_points(B + cfg0['surface']['topography']); m0 = sh.IndicatorModel(cfg0, X.mean(0), X, ore, hole, B); past = ms.footprint_excess(m0.frame.rotate, sh.crossings(X, hole, m0.frame, 25.), [25., 25., 25.], 50., 5.)
E, ax = ms.evaluate(past, lo, hi, H, slab=20); G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); near = E.ravel() <= 40.
def one(cfg, k, tag, **info):
    t = time.time(); c = comp[k].reset_index(drop=True); o = ore[k]; h = hole[k]
    fw = sh.withheld_field(cfg, c, o, 5, 1, B); iso = float(np.quantile(fw, 1 - o.mean())); m = sh.IndicatorModel(cfg, X[k].mean(0), X[k], o, h, B); m.fit(X[k], o.astype(float))
    f = np.full(len(G), 1e6); q = np.flatnonzero(near)
    for a in range(0, len(q), 200000): f[q[a:a+200000]] = m.predict(G[q[a:a+200000]])
    f = ms.soft_cap(ms.soft_topography(f.reshape(E.shape), ax, topo, iso, 5.), E, iso, 20.); f, b = ms.filter_small(f, H, iso, 2000.); V, F = ms.contour(f, ax, iso); ins = f >= iso
    p = fw >= iso; g = m.predict(X[~k]) >= iso if (~k).any() else None; q_ = ore[~k]
    r = dict(seam=S, test=tag, holes=int(len(np.unique(h))), ore_share=round(float(o.mean()), 4), iso=round(iso, 4), volume=round(ms.volume(V, F)), bodies=b['bodies_kept'], f1_left_out=None if g is None else round(float(2*(g & q_).sum()/(g.sum() + q_.sum())), 4), f1_folds=round(float(2*(p & o).sum()/(p.sum() + o.sum())), 4), **info)
    if REF is not None: r['dice'] = round(float(2*(ins & REF).sum()/(ins.sum() + REF.sum())), 4)
    r['seconds'] = round(time.time()-t, 1); open(OUT, 'a').write(json.dumps(r) + '\n'); print(json.dumps(r), flush=True); return ins
open(OUT, 'w').close(); REF = None; al = np.ones(len(X), bool); REF = one(cfg0, al, 'all holes')
V = dict(bandwidth_30=('trend.surface.bandwidth', 30), bandwidth_60=('trend.surface.bandwidth', 60), ranges_160=('trend.ranges', [160, 160, 20]), ranges_320=('trend.ranges', [320, 320, 20]), thickness_range_12=('trend.ranges', [240, 240, 12]), thickness_range_30=('trend.ranges', [240, 240, 30]), nugget_50=('interpolant.nugget', .5), nugget_85=('interpolant.nugget', .85), no_drift=('interpolant.drift', 'none'), cauchy=('interpolant.kernel', 'gen_cauchy'), flat_plane=('trend.surface', None))
for nm, (key, val) in V.items():
    c = copy.deepcopy(cfg0); q = c; ks = key.split('.')
    for a in ks[:-1]: q = q[a]
    q[ks[-1]] = val
    if nm == 'flat_plane': c['trend'].update(dip=m0.frame.dip, dip_azimuth=m0.frame.dip_azimuth)
    one(c, al, 'setting', setting=nm)
u = np.unique(hole)
for fr in (.75, .5, .33):
    for d in range(10): r = np.random.default_rng(1000*int(100*fr) + d); one(cfg0, np.isin(hole, r.choice(u, int(round(fr*len(u))), False)), 'fewer holes', fraction=fr, draw=d)
