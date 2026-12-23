# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Indicator grade-shell workflow: drillhole CSVs + one JSON settings file -> DeepRBF indicator RBF -> closed wireframe
(Surpac .str/.dtm and DXF) clipped to bounds and topography -> report (composites, honouring of the data, volumes,
optional withheld-hole folds, optional comparison with a reference wireframe such as a shell from other software).

    python -m deeprbf.workflow.shell settings.json

Settings (JSON; paths relative to the settings file):
{
  "name": "Kilamongo_Au_0.3",
  "drillholes": {"collar": "collar.csv", "survey": "survey.csv", "intervals": "assay.csv", "value": "AU",
                 "columns": {"hole": "BHID", "x": "XCOLLAR", "y": "YCOLLAR", "z": "ZCOLLAR", "depth": "AT", "dip": "DIP",
                             "azimuth": "BRG", "from_": "FROM", "to": "TO"},
                 "dip_positive_down": true, "composite_length": 1.0, "min_fraction": 0.5},
  "cutoff": 0.3,
  "trend": {"dip": 17.975, "dip_azimuth": 67.69, "pitch": 90, "ranges": [52.63, 43.86, 11.70]},
  "interpolant": {"kernel": "spherical", "range_factor": 1.04, "sill": 12.0, "nugget": 0.309, "drift": "none"},
  "surface": {"iso": 0.25, "spacing": 2.0, "min_volume": 1000.0, "padding": 20.0, "bounds": null, "topography": "topo.dxf"},
  "validation": {"folds": 0, "reference": "Au_Ind_kila_0.3.dtm"},
  "output_dir": "out"
}
Notes: ranges are maximum, intermediate, minimum (common implicit-modelling convention; pitch 90 = maximum down-dip). The nugget is
used as regularization nugget/(sill - nugget). Kernel "spherical" (compact; sparse solver for large data) or
"gen_cauchy[:alpha:power]" (long tail, global; slower for large data) or "exponential". "range_factor" scales the
ranges for the kernel: 1.04 makes a spherical kernel follow a spheroidal alpha 9 curve (fitted, not exact).
4.2: "trend": {"surface": {"bandwidth": 40, "neighbours": 20}, "ranges": [...]} measures the anisotropy from a curved
surface through the ore centre of each hole (one tabular body per run; dip and dip_azimuth optional; "points": a file of
X, Y, Z trend points instead of the hole centres). "iso": "withheld_share" sets the threshold so that the share of
withheld composites called ore equals the logged share (indicator method; needs validation folds >= 2). "spacing" may
be [x, y, z]. "distance_limit": {"lengths": [25, 25, 25], "bridge": 50, "data": "all"} keeps the shell continuous across
gaps of up to twice "bridge" between holes and stops it "lengths" beyond the outermost ones."""
from __future__ import annotations
import json, os, sys, time, numpy as np, pandas as pd
from . import drillholes as dh, mesh as ms, surfaces as sf, distance as dist, contacts as ct
from .trend_surface import make_frame
import deeprbf_recovered as native

def _p(base, path): return None if path in (None, '') else (path if os.path.isabs(path) else os.path.join(base, path))

def prepare(cfg, base='.'):
    d = cfg['drillholes']
    return dh.composites_from_tables(_p(base, d['collar']), _p(base, d['survey']), _p(base, d['intervals']), d['value'], d.get('columns'),
                                     dip_positive_down=d.get('dip_positive_down', True), composite_length=d.get('composite_length', 1.0),
                                     min_fraction=d.get('min_fraction', 0.5), no_data=d.get('no_data'), base=base)

def flag_no_data(itv, spec, base='.'):
    """4.1: intervals treated as no data (value blanked before compositing, so they neither count as ore nor as
    waste), e.g. long mixed intervals that should not steer the shell. spec: {"intervals": "file.csv" or
    [[hole, from, to], ...], "min_overlap": 0.5}; a file needs columns hole, from, to. An assay interval is blanked
    when at least min_overlap of its length lies inside a listed interval."""
    if not spec: return itv, {}
    L = spec.get('intervals', [])
    if isinstance(L, str):
        t = pd.read_csv(_p(base, L)); t.columns = [c.strip().lower() for c in t.columns]
        L = t[['hole', 'from', 'to']].values.tolist()
    mo = float(spec.get('min_overlap', 0.5)); itv = itv.copy(); hit = np.zeros(len(itv), bool)
    a, b = itv['from'].to_numpy(float), itv['to'].to_numpy(float); h = itv['hole'].astype(str).to_numpy(); ln = np.maximum(b - a, 1e-12)
    for hole, f0, t0 in L:
        ov = np.clip(np.minimum(b, float(t0)) - np.maximum(a, float(f0)), 0, None)
        hit |= (h == str(hole)) & (ov >= mo * ln)
    itv.loc[hit, 'value'] = np.nan
    return itv, dict(no_data_intervals_listed=len(L), no_data_assay_intervals=int(hit.sum()), no_data_metres=float((b - a)[hit].sum()))

class IndicatorModel:
    def __init__(self, cfg, origin, xyz=None, ore=None, holes=None, base='.'):
        """xyz, ore, holes: the training composites; a trend surface is built from these holes only (4.2)."""
        t, k = cfg['trend'], cfg['interpolant']
        self.frame = make_frame(t, k.get('range_factor', 1.0), origin, xyz, ore, holes, lambda p: sf.read_points(_p(base, p)))
        sill, nug = float(k.get('sill', 1.0)), float(k.get('nugget', 0.0))
        if not 0 <= nug < sill: raise ValueError('need 0 <= nugget < sill')
        self.kernel, self.reg, self.drift = k.get('kernel', 'spherical'), nug / (sill - nug), k.get('drift', 'none')
    def fit(self, xyz, ind):
        P = self.frame(xyz).round(7); P, inv = np.unique(P, axis=0, return_inverse=True)
        v = np.bincount(inv.ravel(), ind) / np.bincount(inv.ravel())                      # works for any values, not only 0/1                      # duplicates in model space averaged
        self.m = native.NativeExactRBFImplicitModel(self.kernel, 1.0, self.reg); self.m.set_drift(self.drift)
        t = time.time(); self.m.fit(P.tolist(), v.tolist()); self.fit_seconds = time.time() - t
        return self
    def predict(self, xyz):
        return np.asarray(self.m.predict(self.frame(xyz).tolist()))

def constraints(cfg, comp, ore, frame):
    """Points and values the interpolant is fitted to, by method, and the sign that makes the field positive inside:
    indicator: composites with 0/1 (inside where field >= iso); signed_distance: BOUNDSIM codes, ore negative
    (inside where field <= 0); contacts: hole contacts at 0, off-surface points at +/-delta along normals estimated from
    neighbouring holes, and interval mid-points (ore negative)."""
    method = cfg.get('method', 'indicator'); X = comp[['X', 'Y', 'Z']].to_numpy()
    if method == 'indicator': return X, ore.astype(float), 1.0, {}
    if method == 'signed_distance':
        return X, dist.signed_distance_codes(X, ore, frame=frame, holes=comp.hole.to_numpy()), -1.0, {}
    if method == 'contacts':
        c = cfg.get('contacts', {}); L = cfg['drillholes'].get('composite_length', 1.0)
        con = ct.extract_contacts(comp, ore, max_gap=c.get('max_gap', 2.0 * L))
        nrm, info = ct.estimate_normals(con, k=c.get('k', 8), frame=frame, same_kind=c.get('same_kind', True))
        p1, v1 = ct.constraint_points(con, nrm, c.get('delta', 2.0)); p2, v2 = ct.interval_points(con, nrm, c.get('max_half', 10.0))
        return np.vstack([p1, p2]), np.r_[v1, v2], -1.0, dict(contacts=int(len(con)), normals_fallback=int(info.fallback.sum()), median_planarity=round(float(info.planarity.median()), 3))
    raise ValueError(f'unknown method {method}: indicator | signed_distance | contacts')

def crossings(X, hole, frame, reach):
    """Where each hole crosses the trend surface: its composite nearest to the surface, if within `reach` metres of it.
    (All composites would be wrong here: a hole oblique to the body smears along the plane.)"""
    if not hasattr(frame, 'height'): raise ValueError('distance_limit.bridge with data "all" needs trend.surface; use data "ore" with a flat or line trend')
    c = np.abs(frame.rotate(X)[:, 2]); i = pd.Series(c).groupby(hole).idxmin().to_numpy(); return X[i[c[i] <= float(reach)]]

def withheld_field(cfg, comp, ore, folds, seed=0, base='.'):
    """Field at every composite predicted without its own hole: whole holes withheld, and the frame, the constraints
    and the fit rebuilt from the training holes of each fold. Positive inside for every method."""
    X = comp[['X', 'Y', 'Z']].to_numpy(); hole = comp.hole.astype(str).to_numpy(); f = np.full(len(comp), np.nan)
    holes = np.random.default_rng(seed).permutation(comp.hole.unique())
    for i in range(folds):
        te = comp.hole.isin(holes[i::folds]).to_numpy(); tr = ~te
        m = IndicatorModel(cfg, X.mean(0), X[tr], ore[tr], hole[tr], base)
        tx, tv, sign, _ = constraints(cfg, comp[tr].reset_index(drop=True), ore[tr], m.frame); f[te] = sign * m.fit(tx, tv).predict(X[te])
    return f

def _share(val, inside):
    """Share of the total value (sum over composites) inside. gold_inside_share is the name used up to 4.1, whatever
    the element, and is kept for scripts that read it."""
    x = round(float(val[inside].sum() / max(val.sum(), 1e-12)), 4); return dict(value_inside_share=x, gold_inside_share=x)

def _auc(o, s):
    r = pd.Series(s).rank().to_numpy(); n1, n0 = int(o.sum()), int((~o).sum())
    return round(float((r[o].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)), 4) if n1 and n0 else None

def _prf(p, o):
    tp = int((p & o).sum()); pr = tp / max(int(p.sum()), 1); rc = tp / max(int(o.sum()), 1)
    return dict(precision=round(pr, 4), recall=round(rc, 4), f1=round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0)

def run(cfg, base='.'):
    t0 = time.time(); name = cfg.get('name', 'shell'); out = _p(base, cfg.get('output_dir', 'out')); os.makedirs(out, exist_ok=True)
    s = cfg.get('surface', {}); h = np.broadcast_to(np.asarray(s.get('spacing', 2.0), float), 3); rep = dict(name=name, settings=cfg)
    comp, rep['drillholes'] = prepare(cfg, base); X = comp[['X', 'Y', 'Z']].to_numpy(); val = comp.value.to_numpy(); ore = val >= cfg['cutoff']
    rep['drillholes']['share_at_or_above_cutoff'] = round(float(ore.mean()), 4)
    method = cfg.get('method', 'indicator'); hole = comp.hole.astype(str).to_numpy(); model = IndicatorModel(cfg, X.mean(0), X, ore, hole, base)
    v = cfg.get('validation', {}); k = int(v.get('folds', 0)); auto = s.get('iso') == 'withheld_share'
    if auto and (method != 'indicator' or k < 2): raise ValueError('surface.iso "withheld_share" needs the indicator method and validation.folds >= 2')
    if not auto and isinstance(s.get('iso'), str): raise ValueError('surface.iso: a number or "withheld_share"')
    fw = withheld_field(cfg, comp, ore, k, int(v.get('seed', 0)), base) if k > 1 else None   # withheld holes: support for geometry decisions
    iso = float(np.quantile(fw, 1.0 - ore.mean())) if auto else float(s.get('iso', 0.5))
    cx, cv, sign, cinfo = constraints(cfg, comp, ore, model.frame); model.fit(cx, cv)
    rep['model'] = dict(method=method, constraints=int(len(cx)), **cinfo, kernel=model.kernel, regularization=round(model.reg, 6), drift=model.drift, backend=model.m.solver_backend(), fit_seconds=round(model.fit_seconds, 1))
    topo = sf.read_points(_p(base, s['topography'])) if s.get('topography') else None
    if s.get('bounds'): lo, hi = np.asarray(s['bounds'][0], float), np.asarray(s['bounds'][1], float)
    else:
        pad = float(s.get('padding', 20.0)); lo, hi = X.min(0) - pad, X.max(0) + pad
        if topo is not None: hi[2] = max(hi[2], float(topo[:, 2].max()))
    if sign < 0: iso = 0.0                                                         # distance-type fields: boundary at 0, field = -prediction
    tramp, dl = s.get('topography_ramp'), s.get('distance_limit')               # 4.1: smooth limits
    past = None
    if dl and dl.get('bridge'):                                                 # 4.2: extrapolation limit that bridges gaps between holes
        past = ms.footprint_excess(model.frame.rotate, X[ore] if dl.get('data', 'ore') == 'ore' else crossings(X, hole, model.frame, dl['lengths'][2]), dl['lengths'], dl['bridge'], float(h.min() if h.min() >= 2 else min(h.max(), 5.0)))
    u = cfg.get('uncertainty'); ga = ms.grid_axes(lo, hi, h); near = None; t1 = time.time()
    if dl and sign > 0 and not s.get('write_unlimited', False):                 # 4.2: skip nodes well past the distance limit; the limit then sets their value
        src = X[ore] if dl.get('data', 'ore') == 'ore' else X
        near = (lambda P: past(P) <= 2 * float(dl.get('ramp', 20.0))) if past else ms.near_data(model.frame.rotate, src, dl['lengths'], 2 * float(dl.get('ramp', 20.0)))
    pred, ax = ms.evaluate(model.predict, lo, hi, h, slab=max(1, int(400000 // (len(ga[1]) * len(ga[2])))), keep=near, fill=1e6)
    rep['model']['nodes'] = dict(total=int(pred.size), evaluated=int((pred != 1e6).sum())); t_eval = time.time() - t1
    def limits(g):
        if topo is not None:
            g = ms.soft_topography(g, ax, topo, iso, float(tramp)) if tramp else ms.clip_topography(g, ax, topo, iso)
        if dl and past:
            e = ms.evaluate(past, lo, hi, h, slab=max(1, int(400000 // (len(ga[1]) * len(ga[2])))))[0]; g = ms.soft_cap(g, e, iso, float(dl.get('ramp', 20.0)))
        elif dl:
            src = X[ore] if dl.get('data', 'ore') == 'ore' else X
            g = ms.soft_distance_limit(g, ax, model.frame.rotate, src, dl['lengths'], iso, float(dl.get('ramp', 20.0)))
        return g
    def shell_from(shift):
        return ms.filter_small(limits(sign * pred + shift), h, iso, float(s.get('min_volume', 0.0)))
    t1 = time.time(); f, bodies = shell_from(0.0); t_lim = time.time() - t1; t1 = time.time()
    V, F = ms.contour(f, ax, iso); t_con = time.time() - t1
    rep['timing'] = dict(fit=round(model.fit_seconds, 2), field_evaluation=round(t_eval, 2), limits_and_small_bodies=round(t_lim, 2), marching_cubes=round(t_con, 2), grid_megabytes=round(f.nbytes / 1e6, 1))
    stem = os.path.join(out, name); ms.write_surpac(V, F, stem, name); ms.write_dxf(V, F, stem + '.dxf'); np.save(stem + '_field.npy', f)
    if u and sign < 0:                                                            # BOUNDSIM-style shells calibrated on withheld-hole contacts
        def fp(tx, tc, qx): return IndicatorModel(cfg, X.mean(0), X, ore, hole, base).fit(tx, tc).predict(qx)
        def refit(train, qx):                                                     # 4.0.1: the selected method, rebuilt per fold
            tc = comp[train].reset_index(drop=True); m2 = IndicatorModel(cfg, X.mean(0), X[train], ore[train], hole[train], base)
            cx2, cv2, _, _ = constraints(cfg, tc, ore[train], m2.frame); return m2.fit(cx2, cv2).predict(qx)
        cal = dist.calibrate_shift(X, ore, comp.hole.to_numpy(), model.frame, fp, targets=tuple(u.get('quantiles', (0.1, 0.5, 0.9))), folds=int(u.get('folds', 5)), seed=int(u.get('seed', 0)), contact_codes=True, refit=refit)
        rep['uncertainty'] = dict(method='withheld-hole field quantiles at true contacts, selected method refitted per fold', C=cal['C'], label=cal['label'],
                                  coverage=cal['coverage'], coverage_out_of_fold=cal['coverage_out_of_fold'], shells={})
        for q in u.get('quantiles', (0.1, 0.5, 0.9)):
            key = next(kk for kk in cal['C'] if float(kk) == float(q)); C, lab = cal['C'][key], cal['label'][key]
            g, b2 = shell_from(float(C)); Vq, Fq = ms.contour(g, ax, iso); sq = f'{stem}_{lab}'; ms.write_surpac(Vq, Fq, sq, f'{name}_{lab}'); ms.write_dxf(Vq, Fq, sq + '.dxf')
            rep['uncertainty']['shells'][lab] = dict(quantile=q, C=float(C), volume_m3=round(ms.volume(Vq, Fq)), bodies=b2['bodies_kept'], files=[sq + e for e in ('.str', '.dtm', '.dxf')])
    comp.assign(indicator=ore.astype(int)).to_csv(stem + '_composites.csv', index=False)
    from scipy.interpolate import RegularGridInterpolator
    at = RegularGridInterpolator(ax, f, bounds_error=False, fill_value=-1.0)(X) >= iso
    if dl and s.get('write_unlimited', False):                                 # the same shell without the distance limit
        dl_saved = dl; dl = None; gU, bU = shell_from(0.0); dl = dl_saved; VU, FU = ms.contour(gU, ax, iso)
        ms.write_surpac(VU, FU, stem + '_unlimited', name + '_unlimited'); ms.write_dxf(VU, FU, stem + '_unlimited.dxf')
        rep['unlimited'] = dict(volume_m3=round(ms.volume(VU, FU)), bodies=bU['bodies_kept'], files=[stem + '_unlimited' + e for e in ('.str', '.dtm', '.dxf')])
    rep['limits'] = dict(topography=('soft, ramp %g m' % float(tramp)) if (topo is not None and tramp) else ('hard' if topo is not None else None),
                         distance=dict(dl, data=dl.get('data', 'ore')) if dl else None)
    if hasattr(model.frame, 'describe'): rep['model']['frame'] = model.frame.describe()
    gcfg = cfg.get('geometry', {})                                            # 4.1: geometry checks with every shell
    if gcfg.get('enabled', True):
        from .. import geometry as gm
        ic = gm.intercepts(comp, at); wd = gm.true_widths(ic, gm.intercept_normals(f, ax, ic), float(gcfg.get('width_floor', 0.25)),
                                                          gcfg.get('width_axis'))
        wd.to_csv(stem + '_intercepts.csv', index=False)
        rep['geometry'] = dict(widths=gm.width_summary(wd), intercepts_file=stem + '_intercepts.csv',
                               offset_volumes=gm.offset_volumes(f, ax, iso, tuple(gcfg.get('offsets', (-2.0, -1.0, 1.0, 2.0)))))
        if gcfg.get('contact_support', True) and ore.any() and not ore.all():
            try: rep['geometry']['contact_support'] = gm.contact_support_for_shell(X, ore, comp.hole.to_numpy(), model.frame, int(gcfg.get('max_holes', 200)))
            except Exception as e: rep['geometry']['contact_support'] = dict(error=str(e))
    rep['wireframe'] = dict(files=[stem + e for e in ('.str', '.dtm', '.dxf')], points=int(len(V)), triangles=int(len(F)), volume_m3=round(ms.volume(V, F)),
                            grid=dict(lo=lo.tolist(), hi=hi.tolist(), spacing=float(h[0]) if (h == h[0]).all() else h.tolist()), iso=round(iso, 6),
                            iso_source='withheld_share' if auto else 'given' if sign > 0 else 'field boundary', topography=s.get('topography'), **bodies)
    rep['honouring'] = dict(**_prf(at, ore), **_share(val, at),
                            mean_inside=round(float(val[at].mean()), 4) if at.any() else None, mean_outside=round(float(val[~at].mean()), 4))
    if v.get('reference'):
        T = ms.read_wireframe(_p(base, v['reference'])); iR, bR = ms.inside(T, X, return_boundary=True)
        sub = np.stack(np.meshgrid(*[a[::2] for a in ax], indexing='ij'), -1).reshape(-1, 3) + 0.0137
        gR = ms.inside(T, sub); gD = RegularGridInterpolator(ax, f, bounds_error=False, fill_value=-1.0)(sub) >= iso; cell = float(np.prod(2 * h))
        rep['reference'] = dict(file=v['reference'], composites_on_boundary=int(bR.sum()), volume_m3=round(ms.volume(T.reshape(-1, 3), np.arange(len(T) * 3).reshape(-1, 3))),
                                honouring=dict(**_prf(iR, ore), **_share(val, iR)),
                                shared_share_of_reference=round(float((gR & gD).sum() / max(gR.sum(), 1)), 3), shared_share_of_deeprbf=round(float((gR & gD).sum() / max(gD.sum(), 1)), 3),
                                grid_volume_reference_m3=round(float(gR.sum() * cell)), grid_volume_deeprbf_m3=round(float(gD.sum() * cell)))
    if fw is not None:
        predh = fw >= iso; p01 = np.clip(fw, 0, 1)
        rep['withheld_holes'] = dict(folds=k, **_prf(predh, ore), baseline_f1_all_ore=round(float(2 * ore.mean() / (1 + ore.mean())), 4), auc=_auc(ore, fw),
                                     **(dict(brier=round(float(np.mean((p01 - ore) ** 2)), 4), brier_constant_share=round(float(ore.mean() * (1 - ore.mean())), 4)) if sign > 0 else {}),
                                     **_share(val, predh), note='scores the trend and settings on unseen holes; the wireframe itself uses all holes'
                                     + ('; the threshold was set on the same withheld field' if auto else ''))
    rep['seconds'] = round(time.time() - t0, 1); rep['engine'] = dict(native_version=getattr(native, '__version__', None))
    json.dump(rep, open(stem + '_report.json', 'w'), indent=1, default=str); return rep

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1: print(__doc__); return 2
    path = os.path.abspath(argv[0]); rep = run(json.load(open(path)), os.path.dirname(path))
    w, hn = rep['wireframe'], rep['honouring']
    print(f"{rep['name']}: {rep['drillholes']['composites']} composites, {w['bodies_kept']} bodies, {w['volume_m3']/1e6:.2f} Mm3, F1 {hn['f1']}, {rep['settings']['drillholes']['value']} inside {hn['value_inside_share']:.1%}, {rep['seconds']} s")
    if 'reference' in rep: r = rep['reference']; print(f"reference: F1 {r['honouring']['f1']}, shared {r['shared_share_of_reference']:.0%} of reference volume")
    if 'withheld_holes' in rep: print(f"withheld holes ({rep['withheld_holes']['folds']} folds): F1 {rep['withheld_holes']['f1']} vs all-ore {rep['withheld_holes']['baseline_f1_all_ore']}")
    print('outputs:', ', '.join(w['files'])); return 0

if __name__ == '__main__':
    raise SystemExit(main())
