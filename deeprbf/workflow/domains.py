# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Multi-domain categorical model in one solve (4.1).

Logged domain codes along the holes -> one indicator field per domain, all from ONE factorisation of the RBF matrix
(same points, frame, kernel and settings; deeprbf_recovered.NativeExactRBFImplicitModel.fit_predict_multi) -> the
domain at each node is the one with the largest field. Domain k's boundary is the zero level of
g_k = f_k - max_{j != k} f_j, so the wireframes of all domains share their contacts exactly: no overlaps, no gaps.
The block model is then derived from those same surfaces (block fractions by sub-block discretisation of g_k), never
the reverse.

    python -m deeprbf.workflow.domains settings.json

Settings (JSON; paths relative to the settings file) as the shell workflow, with "domain": the categorical column of
the interval table, optional "domains": [codes to model] (others are grouped as "other"), and "blocks":
{"size": [x, y, z], "subcells": [4, 4, 4]} for the block model. Kernel defaults to spherical without drift.
"""
from __future__ import annotations
import json, os, sys, time
import numpy as np, pandas as pd
from . import drillholes as dh, mesh as ms, surfaces as sf
from .anisotropy import Frame
from .trend_frame import TrendFrame
import deeprbf_recovered as native

M = native.NativeExactRBFImplicitModel


def _p(base, path): return None if path in (None, '') else (path if os.path.isabs(path) else os.path.join(base, path))


def categorical_composites(intervals, length=2.0, min_fraction=0.5):
    """Fixed-length composites carrying the code that covers the largest share of each composite (ties: first)."""
    rows = []
    for hole, g in intervals.dropna(subset=['code']).sort_values(['hole', 'from']).groupby('hole', sort=False):
        a, b, v = g['from'].to_numpy(float), g['to'].to_numpy(float), g['code'].astype(str).to_numpy(); ok = b > a; a, b, v = a[ok], b[ok], v[ok]
        if not len(a): continue
        edges = np.arange(a.min(), b.max() + 1e-9, length)
        if edges[-1] < b.max() - 1e-9: edges = np.r_[edges, edges[-1] + length]
        for lo, hi in zip(edges[:-1], edges[1:]):
            ov = np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0, None)
            if ov.sum() < min_fraction * (hi - lo): continue
            s = pd.Series(ov).groupby(v).sum(); rows.append((hole, lo, hi, s.idxmax(), float(ov.sum())))
    return pd.DataFrame(rows, columns=['hole', 'from', 'to', 'code', 'sampled'])


class DomainModel:
    """K indicator fields from one factorisation; predict returns (fields (m, K), domain index (m,))."""
    def __init__(self, frame, kernel='spherical', regularization=0.1, drift='none', epsilon=1.0):
        self.frame, self.kernel, self.reg, self.drift, self.eps = frame, kernel, float(regularization), drift, float(epsilon)

    def fit(self, xyz, codes, domains=None):
        c = np.asarray(codes).astype(str); self.domains = list(domains) if domains is not None else sorted(set(c))
        lab = np.array([self.domains.index(v) if v in self.domains else -1 for v in c])
        K = len(self.domains) + (1 if (lab < 0).any() else 0)
        if (lab < 0).any(): self.domains = self.domains + ['other']; lab[lab < 0] = K - 1
        if K < 2: raise ValueError('need at least two domains')
        P = self.frame(np.asarray(xyz, float)).round(7); P, inv = np.unique(P, axis=0, return_inverse=True); inv = inv.ravel()
        Y = np.zeros((len(P), K)); np.add.at(Y, (inv, lab), 1.0); Y /= Y.sum(1, keepdims=True)
        self.P, self.Y, self.K = P, Y, K; return self

    def predict(self, xyz):
        Q = self.frame(np.asarray(xyz, float))
        if len(self.P) <= 8000:                                                   # one factorisation, K right-hand sides
            F = np.asarray(M.fit_predict_multi(self.kernel, self.eps, self.reg, self.drift, self.P.tolist(),
                                               self.Y.ravel().tolist(), self.K, Q.tolist()), float).reshape(len(Q), self.K)
            self.backend = 'dense_one_factorisation_multi_rhs'
        else:                                                                     # large data: one fit per domain
            F = np.empty((len(Q), self.K))
            for k in range(self.K):
                m = M(self.kernel, self.eps, self.reg); m.set_drift(self.drift); m.fit(self.P.tolist(), self.Y[:, k].tolist())
                F[:, k] = m.predict(Q.tolist())
            self.backend = 'per_domain_fits_large_data'
        return F, F.argmax(1)


def boundary_fields(F):
    """g_k = f_k - max_{j != k} f_j for every domain: g_k >= 0 exactly where domain k wins."""
    top2 = np.sort(F, axis=-1)[..., -2:]; G = np.empty_like(F)
    for k in range(F.shape[-1]):
        other = np.where(F[..., k] >= top2[..., 1], top2[..., 0], top2[..., 1]); G[..., k] = F[..., k] - other
    return G


def block_model(G, ax, lo, hi, size, subcells=(4, 4, 4), names=None):
    """Blocks of `size` over [lo, hi]; fraction of each block in each domain from sub-block points of the boundary
    fields (the surfaces the wireframes are contoured from). Returns a DataFrame: X, Y, Z (centres), DX, DY, DZ,
    frac_<domain>, DOMAIN (largest fraction)."""
    from scipy.interpolate import RegularGridInterpolator
    size = np.asarray(size, float); nb = np.maximum(1, np.ceil((np.asarray(hi) - np.asarray(lo)) / size).astype(int))
    C = np.stack(np.meshgrid(*[lo[i] + size[i] * (np.arange(nb[i]) + 0.5) for i in range(3)], indexing='ij'), -1).reshape(-1, 3)
    off = np.stack(np.meshgrid(*[((np.arange(s) + 0.5) / s - 0.5) * size[i] for i, s in enumerate(subcells)], indexing='ij'), -1).reshape(-1, 3)
    K = G.shape[-1]; names = names or [str(k) for k in range(K)]
    interp = [RegularGridInterpolator(ax, G[..., k], bounds_error=False, fill_value=None) for k in range(K)]
    frac = np.zeros((len(C), K))
    for s in range(0, len(C), max(1, 400000 // len(off))):
        pts = (C[s:s + 400000 // len(off), None, :] + off[None]).reshape(-1, 3); n = len(pts) // len(off)
        g = np.stack([f(pts) for f in interp], -1).reshape(n, len(off), K)
        frac[s:s + n] = (g.argmax(-1)[..., None] == np.arange(K)).mean(1)
    df = pd.DataFrame(C, columns=['X', 'Y', 'Z']); df['DX'], df['DY'], df['DZ'] = size
    for k, nm in enumerate(names): df[f'frac_{nm}'] = frac[:, k]
    df['DOMAIN'] = np.array(names)[frac.argmax(1)]
    return df


def run(cfg, base='.'):
    t0 = time.time(); name = cfg.get('name', 'domains'); out = _p(base, cfg.get('output_dir', 'out')); os.makedirs(out, exist_ok=True)
    d = cfg['drillholes']; cmap = {**dh.DEFAULT_COLUMNS, **(d.get('columns') or {})}
    col = dh.read_table(_p(base, d['collar'])).rename(columns={cmap['hole']: 'hole', cmap['x']: 'x', cmap['y']: 'y', cmap['z']: 'z'})
    sur = dh.read_table(_p(base, d['survey'])).rename(columns={cmap['hole']: 'hole', cmap['depth']: 'depth', cmap['dip']: 'dip', cmap['azimuth']: 'azimuth'})
    itv = dh.read_table(_p(base, d['intervals'])).rename(columns={cmap['hole']: 'hole', cmap['from_']: 'from', cmap['to']: 'to', cfg['domain']: 'code'})
    for t in (col, sur, itv): t['hole'] = t['hole'].astype(str)
    if not d.get('dip_positive_down', True): sur = sur.assign(dip=-sur.dip)
    comp = categorical_composites(itv[['hole', 'from', 'to', 'code']], d.get('composite_length', 2.0), d.get('min_fraction', 0.5))
    comp = comp.rename(columns={'code': 'value'}); comp, skipped = dh.desurvey(col[['hole', 'x', 'y', 'z']], sur[['hole', 'depth', 'dip', 'azimuth']], comp)
    comp = comp.rename(columns={'value': 'code'}); X = comp[['X', 'Y', 'Z']].to_numpy()
    t, k = cfg['trend'], cfg.get('interpolant', {}); f = k.get('range_factor', 1.0); o = X.mean(0)
    frame = (TrendFrame(t['line']['points'], np.asarray(t['ranges'], float) * f, t['line'].get('plane', 'xz'), t['line'].get('smooth', 40.0), t['line'].get('step', 1.0), o)
             if t.get('line') else Frame(t['dip'], t['dip_azimuth'], t.get('pitch', 90.0), np.asarray(t['ranges'], float) * f, o))
    sill, nug = float(k.get('sill', 1.0)), float(k.get('nugget', 0.1))
    model = DomainModel(frame, k.get('kernel', 'spherical'), nug / (sill - nug), k.get('drift', 'none')).fit(X, comp.code, cfg.get('domains'))
    s = cfg.get('surface', {}); h = float(s.get('spacing', 5.0))
    if s.get('bounds'): lo, hi = np.asarray(s['bounds'][0], float), np.asarray(s['bounds'][1], float)
    else: pad = float(s.get('padding', 20.0)); lo, hi = X.min(0) - pad, X.max(0) + pad
    ax = ms.grid_axes(lo, hi, h); Gp = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    F, lab = model.predict(Gp); F = F.reshape(*[len(a) for a in ax], model.K); G = boundary_fields(F)
    rep = dict(name=name, settings=cfg, drillholes=dict(holes=int(comp.hole.nunique()), composites=int(len(comp)), holes_skipped=skipped,
                                                       codes=comp.code.value_counts().to_dict()),
               model=dict(domains=model.domains, backend=model.backend, points=int(len(model.P)), kernel=model.kernel, regularization=round(model.reg, 6)),
               wireframes={})
    stem = os.path.join(out, name); vol_sum = 0.0
    for kk, dn in enumerate(model.domains):
        if dn == 'other': continue
        g = G[..., kk]
        if not (g >= 0).any(): rep['wireframes'][dn] = dict(volume_m3=0); continue
        V, Fc = ms.contour(g, ax, 0.0); sd = f'{stem}_{dn}'; ms.write_surpac(V, Fc, sd, f'{name}_{dn}'); ms.write_dxf(V, Fc, sd + '.dxf')
        v = ms.volume(V, Fc); vol_sum += v; rep['wireframes'][dn] = dict(volume_m3=round(v), files=[sd + e for e in ('.str', '.dtm', '.dxf')])
    from scipy.interpolate import RegularGridInterpolator
    at = np.array(model.domains)[np.stack([RegularGridInterpolator(ax, G[..., j], bounds_error=False, fill_value=None)(X) for j in range(model.K)], -1).argmax(1)]
    lc = comp.code.astype(str).where(comp.code.astype(str).isin(model.domains), 'other').to_numpy()
    rep['honouring'] = dict(composites_in_logged_domain=round(float((at == lc).mean()), 4),
                            by_domain={dn: round(float((at[lc == dn] == dn).mean()), 4) for dn in model.domains if (lc == dn).any()})
    b = cfg.get('blocks')
    if b:
        glo, ghi = np.array([a[0] for a in ax]), np.array([a[-1] for a in ax])        # same extent as the wireframe grid
        bm = block_model(G, ax, glo, ghi, b['size'], tuple(b.get('subcells', (4, 4, 4))), model.domains)
        bm.to_csv(stem + '_blocks.csv', index=False)
        cell = float(np.prod(b['size']))
        rep['blocks'] = dict(file=stem + '_blocks.csv', blocks=int(len(bm)), size=b['size'],
                             volume_m3_by_domain={dn: round(float(bm[f'frac_{dn}'].sum() * cell)) for dn in model.domains},
                             note='block fractions from the same boundary fields as the wireframes')
    rep['seconds'] = round(time.time() - t0, 1)
    json.dump(rep, open(stem + '_report.json', 'w'), indent=1, default=str); return rep


def main(argv=None):
    a = sys.argv[1:] if argv is None else argv
    if len(a) != 1: print(__doc__); return 2
    p = os.path.abspath(a[0]); r = run(json.load(open(p)), os.path.dirname(p))
    print(json.dumps({k: r[k] for k in ('model', 'wireframes', 'honouring')}, indent=1, default=str)); return 0


if __name__ == '__main__':
    raise SystemExit(main())
