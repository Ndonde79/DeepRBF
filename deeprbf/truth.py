# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Synthetic truth benchmark (4.1): a deposit known everywhere, built inside a shell, drilled along real holes and
used to score any model between the holes.

    T = truth.build(ax, inside, frame, structures=[(0.66, (80, 25, 20)), (0.34, (100, 100, 95))],
                    target_mean=0.38, target_cv=1.05, trend_xyz=..., trend_values=...)
    S = truth.drill(T, collar, survey, intervals, noise_logsd=0.4)      # samples at the real sample intervals
    truth.score(T, predicted, p10, p90, samples_xyz=S[['X','Y','Z']])   # all blocks, and blocks far from holes

The result is SYNTHETIC: it tests a method's skill between holes and its uncertainty calibration under conditions
like the real data (support, spacing, structures). It is not a model of the real deposit.
"""
import json
import numpy as np
import pandas as pd


class Truth:
    def __init__(self, ax, values, inside, info):
        self.ax, self.values, self.inside, self.info = [np.asarray(a, float) for a in ax], np.asarray(values, float), np.asarray(inside, bool), info

    def nodes(self, inside_only=True):
        G = np.stack(np.meshgrid(*self.ax, indexing='ij'), -1).reshape(-1, 3)
        i = np.flatnonzero(self.inside.reshape(-1)) if inside_only else np.arange(len(G))
        return i, G[i]

    def at(self, xyz):
        """True value at points, domain-aware: a point inside the shell (interpolated indicator >= 0.5) is interpolated
        (trilinear, so sample means are unbiased) from inside nodes only, a point outside from outside nodes only, so samples next to the boundary
        are not diluted by the other domain."""
        from scipy.interpolate import RegularGridInterpolator
        from scipy.ndimage import distance_transform_edt
        if not hasattr(self, '_f'):
            lv = self.values; f = {}
            for dom, m in (('in', self.inside), ('out', ~self.inside)):
                if m.any():
                    j = distance_transform_edt(~m, return_distances=False, return_indices=True); filled = lv[tuple(j)]
                else:
                    filled = lv
                f[dom] = RegularGridInterpolator(self.ax, filled, bounds_error=False, fill_value=None)
            f['ind'] = RegularGridInterpolator(self.ax, self.inside.astype(float), bounds_error=False, fill_value=0.0)
            self._f = f
        P = np.asarray(xyz, float); ins = self._f['ind'](P) >= 0.5
        return np.where(ins, self._f['in'](P), self._f['out'](P))

    def save(self, path):
        np.savez_compressed(path, x=self.ax[0], y=self.ax[1], z=self.ax[2], values=self.values.astype(np.float32),
                            inside=self.inside, info=json.dumps(self.info))

    @staticmethod
    def load(path):
        z = np.load(path); return Truth([z['x'], z['y'], z['z']], z['values'].astype(float), z['inside'], json.loads(str(z['info'])))


def _rff(U, ranges, rng, n=1200, chunk=100000):
    """Unit-variance Gaussian random field with exponential covariance (practical ranges, anisotropic), by random
    Fourier features (Student-t frequencies with 1 degree of freedom)."""
    L = np.asarray(ranges, float) / 3.0; w = rng.standard_normal((n, 3)) / np.sqrt(rng.chisquare(1, (n, 1))); ph = rng.uniform(0, 2 * np.pi, n)
    out = np.empty(len(U))
    for s in range(0, len(U), chunk): out[s:s + chunk] = np.sqrt(2.0 / n) * np.cos((U[s:s + chunk] / L) @ w.T + ph).sum(1)
    return out


def build(ax, inside, frame, structures, target_mean, target_cv, trend_xyz=None, trend_values=None, trend_ranges=None,
          outside=(0.02, 0.5, 0.002, 0.06), seed=0, n_features=1200):
    """Truth on the grid `ax` (three axes). Inside: lognormal = exp(trend + s * residual), residual a sum of
    exponential structures [(sill, (range along, middle, across))] in the frame's axes (frame.rotate, metres); s is
    found so the block CV equals target_cv, then values are scaled to target_mean. Trend: optional smooth interpolation
    of log(trend_values) at trend_xyz (spherical kernel, trend_ranges in the frame's axes, regularised). Outside:
    lognormal traces (median, log sd, clip low, clip high)."""
    import deeprbf_recovered as native
    rng = np.random.default_rng(seed); IN = np.asarray(inside, bool); G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3)
    inn = IN.reshape(-1); U = frame.rotate(G[inn])
    if not inn.any(): raise ValueError('inside is empty')
    r = sum(np.sqrt(float(c)) * _rff(U, rg, rng, n_features) for c, rg in structures)
    r = (r - r.mean()) / r.std()
    trend = np.zeros(len(U))
    if trend_xyz is not None and len(trend_xyz):
        tr = np.asarray(trend_ranges if trend_ranges is not None else [max(rg) for _, rg in structures] * 3, float)[:3]
        P = frame.rotate(np.asarray(trend_xyz, float)) / tr; lv = np.log(np.maximum(np.asarray(trend_values, float), 1e-9)); mu = lv.mean()
        P, inv = np.unique(P.round(7), axis=0, return_inverse=True); v = np.bincount(inv.ravel(), lv - mu) / np.bincount(inv.ravel())
        m = native.NativeExactRBFImplicitModel('spherical', 1.0, 1.0); m.set_drift('none'); m.fit(P.tolist(), v.tolist())
        trend = np.concatenate([np.asarray(m.predict((U[s:s + 200000] / tr).tolist())) for s in range(0, len(U), 200000)])
    cv = lambda s: (lambda y: y.std() / y.mean())(np.exp(trend + s * r))
    lo, hi = 1e-3, 5.0
    if cv(hi) < target_cv: raise ValueError(f'target_cv {target_cv} not reachable with this trend')
    for _ in range(50):
        s = (lo + hi) / 2; lo, hi = (s, hi) if cv(s) < target_cv else (lo, s)
    y = np.exp(trend + s * r); y *= target_mean / y.mean()
    med, lsd, clo, chi = outside
    vals = np.clip(med * np.exp(lsd * rng.standard_normal(len(G))), clo, chi); vals[inn] = y
    info = dict(structures=[[float(c), list(map(float, rg))] for c, rg in structures], target_mean=target_mean, target_cv=target_cv,
                residual_scale=round(float(s), 4), trend_points=int(0 if trend_xyz is None else len(trend_xyz)), seed=seed,
                frame=frame.describe() if hasattr(frame, 'describe') else type(frame).__name__,
                inside=dict(nodes=int(inn.sum()), mean=round(float(y.mean()), 4), cv=round(float(y.std() / y.mean()), 4),
                            median=round(float(np.median(y)), 4)), outside=dict(median=med, max=float(vals[~inn].max()) if (~inn).any() else None),
                note='SYNTHETIC truth deposit for benchmarking; not a model of the real deposit')
    return Truth(ax, vals.reshape(IN.shape), IN, info)


def drill(T, collar, survey, intervals, columns=None, dip_positive_down=True, noise_logsd=0.4, points_per_sample=3, seed=1):
    """Sample the truth at real sample intervals: each interval is the mean of the truth at `points_per_sample`
    points along it, times mean-preserving lognormal noise (assay + nugget). Tables as in workflow.drillholes
    (paths or DataFrames with hole/from/to columns after the column map). Returns hole, from, to, value, X, Y, Z."""
    from .workflow import drillholes as dh
    rd = lambda t: dh.read_table(t) if isinstance(t, str) else t.copy()
    c = {**dh.DEFAULT_COLUMNS, **(columns or {})}
    col = rd(collar).rename(columns={c['hole']: 'hole', c['x']: 'x', c['y']: 'y', c['z']: 'z'})[['hole', 'x', 'y', 'z']]
    sur = rd(survey).rename(columns={c['hole']: 'hole', c['depth']: 'depth', c['dip']: 'dip', c['azimuth']: 'azimuth'})[['hole', 'depth', 'dip', 'azimuth']]
    itv = rd(intervals).rename(columns={c['hole']: 'hole', c['from_']: 'from', c['to']: 'to'})[['hole', 'from', 'to']]
    for t in (col, sur, itv): t['hole'] = t['hole'].astype(str)
    if not dip_positive_down: sur = sur.assign(dip=-sur.dip)
    itv = itv[itv.to > itv['from']].reset_index(drop=True); k = points_per_sample
    q = (np.arange(k) + 0.5) / k; L = (itv.to - itv['from']).to_numpy()
    sub = pd.DataFrame(dict(hole=np.repeat(itv.hole.to_numpy(), k), row=np.repeat(np.arange(len(itv)), k),
                            mid=np.repeat(itv['from'].to_numpy(), k) + np.tile(q, len(itv)) * np.repeat(L, k)))
    sub['from'] = sub.mid - 1e-3; sub['to'] = sub.mid + 1e-3; sub['value'] = 0.0
    pos, _ = dh.desurvey(col, sur, sub[['hole', 'from', 'to', 'value', 'row']])
    tv = T.at(pos[['X', 'Y', 'Z']].to_numpy()); m = pd.Series(tv).groupby(pos.row.to_numpy()).mean()
    xyz = pos.groupby('row')[['X', 'Y', 'Z']].mean()
    rng = np.random.default_rng(seed); out = itv.loc[m.index].copy()
    out['value'] = m.to_numpy() * np.exp(noise_logsd * rng.standard_normal(len(m)) - noise_logsd ** 2 / 2)
    out[['X', 'Y', 'Z']] = xyz.loc[m.index].to_numpy(); out['SYNTHETIC'] = 1
    return out.reset_index(drop=True)


def score(T, predicted, p10=None, p90=None, samples_xyz=None, far_distance=50.0, cutoff=None):
    """Scores predictions at the truth's inside nodes (same order as T.nodes()): all blocks, and blocks further than
    far_distance from any sample. MAE, RMSE, bias, correlation, P10-P90 coverage, and (with a cut-off) the share of
    true blocks above it that are predicted above it."""
    from scipy.spatial import cKDTree
    idx, P = T.nodes(); t = T.values.reshape(-1)[idx]; y = np.asarray(predicted, float)
    if y.shape != t.shape: raise ValueError(f'predicted must have one value per inside node ({len(t)})')
    groups = dict(all_blocks=np.ones(len(t), bool))
    if samples_xyz is not None:
        groups[f'blocks_over_{far_distance:g}m_from_samples'] = cKDTree(np.asarray(samples_xyz, float)).query(P, distance_upper_bound=far_distance)[0] == np.inf
    out = {}
    for k, m in groups.items():
        if not m.any(): out[k] = dict(n=0); continue
        e = y[m] - t[m]; r = dict(n=int(m.sum()), MAE=float(np.abs(e).mean()), RMSE=float(np.sqrt((e ** 2).mean())), bias=float(e.mean()),
                                  corr=float(np.corrcoef(y[m], t[m])[0, 1]) if y[m].std() > 0 else 0.0)
        if p10 is not None and p90 is not None:
            a, b = np.asarray(p10, float)[m], np.asarray(p90, float)[m]; r['P10_P90_coverage'] = float(((t[m] >= a) & (t[m] <= b)).mean())
        if cutoff is not None:
            hit = t[m] >= cutoff; r['true_above_cutoff_predicted_above'] = float(((y[m] >= cutoff) & hit).sum() / max(hit.sum(), 1))
        out[k] = {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in r.items()}
    return out


def baselines(T, samples, frame, far_distance=50.0, cutoff=None, idw_power=2.0, k=16, qrf=True, seed=0):
    """Reference scores: global mean, inverse distance in the frame (range-normalised), and a quantile regression
    forest on coordinates (if quantile-forest is installed). Samples: DataFrame with X, Y, Z, value (inside only)."""
    from scipy.spatial import cKDTree
    idx, P = T.nodes(); S = samples[['X', 'Y', 'Z']].to_numpy(float); v = samples.value.to_numpy(float); res = {}
    res['global_mean'] = score(T, np.full(len(P), v.mean()), samples_xyz=S, far_distance=far_distance, cutoff=cutoff)
    FS, FP = frame(S), frame(P); d, j = cKDTree(FS).query(FP, k=min(k, len(S))); w = 1 / np.maximum(d, 1e-6) ** idw_power
    res['idw_frame'] = score(T, (w * v[j]).sum(1) / w.sum(1), samples_xyz=S, far_distance=far_distance, cutoff=cutoff)
    if qrf:
        try:
            from quantile_forest import RandomForestQuantileRegressor
            Xf = np.c_[S, FS]; q = RandomForestQuantileRegressor(n_estimators=200, min_samples_leaf=5, random_state=seed, n_jobs=-1).fit(Xf, v)
            Pf = np.c_[P, FP]; pq = np.vstack([q.predict(Pf[s:s + 50000], quantiles=[0.1, 0.5, 0.9]) for s in range(0, len(Pf), 50000)])
            res['qrf'] = score(T, pq[:, 1], pq[:, 0], pq[:, 2], samples_xyz=S, far_distance=far_distance, cutoff=cutoff)
        except ImportError:
            res['qrf'] = 'skipped: quantile-forest not installed'
    return res
