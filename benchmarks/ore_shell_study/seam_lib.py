# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Bootu Creek, northern block only. Copyright (c) 2026, DeepFusion Geoscience Limited. BSD 3-Clause.
Data: NTGS DIP001, CC BY 4.0, Northern Territory Geological Survey.
Southern holes are dropped here, by hole, before any frame, variogram, ore share, fold, fit or shell is made."""
import os, sys, time, numpy as np, pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree
import deeprbf_recovered as nat
Mdl = nat.NativeExactRBFImplicitModel; CUT = 15.; METH = ['NN', 'IK', 'SciPy', 'DeepRBF']
LINE = (406950., 7932416., 94/780.)                                              # dividing line: a point on it and its slope (northing per metre of easting)
def side(x, y): return np.asarray(y) - (LINE[1] + LINE[2]*(np.asarray(x) - LINE[0]))     # > 0 north of the line
def load(which=os.environ.get('BOOTU_BLOCK', 'north'), cut=CUT):                       # 'all' is used once, to compare with the full set
    d = pd.read_csv(os.environ.get('BOOTU_COMPOSITES', os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'bootu_composites_1m.csv'))); c = d.groupby('hole')[['X', 'Y']].first(); s = side(c.X, c.Y)
    keep = c.index[dict(north=s > 0, south=s <= 0, all=s == s)[which]]; d = d[d.hole.isin(keep)].reset_index(drop=True)
    d['o'] = (d.mn0 >= cut).astype(float); return d
def frame(az, dip):
    a, d = np.radians(az), np.radians(dip); u = np.array([np.sin(a)*np.cos(d), np.cos(a)*np.cos(d), -np.sin(d)])
    s = np.array([np.cos(a), -np.sin(a), 0]); w = np.cross(u, s); return np.array([u, s, w*np.sign(w[2])])
def centres(d): return d[d.o == 1].groupby('hole').agg(seam=('seam', 'first'), X=('X', 'mean'), Y=('Y', 'mean'), Z=('Z', 'mean')).reset_index()
def seam_frame(c, k=20):
    """Dip azimuth and dip of one seam: the median of the local planes through each ore centre and its k nearest neighbours.
    (One plane for the whole seam would be too flat: the drilling is a narrow strip along a seam that wanders in plan.)"""
    c = np.asarray(c); j = cKDTree(c[:, :2]).query(c[:, :2], min(k, len(c)))[1]; g = []
    for r in j:
        q = c[r]; G = np.c_[np.ones(len(q)), q[:, :2] - q[:, :2].mean(0)]; w = np.ones(len(q))
        for _ in range(15):
            s = np.sqrt(w)[:, None]; b = np.linalg.lstsq(G*s, q[:, 2]*s[:, 0], rcond=None)[0]; e = np.abs(q[:, 2] - G@b); m = max(1.5*1.4826*np.median(e), .5); w = np.minimum(1, m/np.maximum(e, 1e-9))
        g.append(b[1:])
    g = np.median(g, 0); return float(np.degrees(np.arctan2(-g[0], -g[1])) % 360), float(np.degrees(np.arctan(np.hypot(*g))))
class Unfold:
    """One seam: own frame and own curved surface, both from the holes given. Returns metres along dip, along strike, above the seam."""
    def __init__(self, X, o1, h, bw, bend=True):
        c = pd.DataFrame(X[o1]).groupby(h[o1]).mean().to_numpy(); self.az, self.dip = seam_frame(c); self.W = frame(self.az, self.dip); self.f = surf_c(c @ self.W.T, bw) if bend else None
    def __call__(self, Y):
        U = Y @ self.W.T
        if self.f is not None: U[:, 2] -= self.f(U[:, :2])
        return U
def best_bw(X, o1, h, grid=(20, 30, 40, 60, 80, 120)):
    """Neighbourhood of the curved surface: smallest median error at ore centres left out one hole at a time."""
    c = pd.DataFrame(X[o1]).groupby(h[o1]).mean().to_numpy(); W = frame(*seam_frame(c)); c = c @ W.T
    e = {b: float(np.median([abs(surf_c(np.delete(c, i, 0), b)(c[i:i+1, :2])[0] - c[i, 2]) for i in range(len(c))])) for b in grid}; return min(e, key=e.get), e
def predict(A, y, Q, R, T, nug, meth):
    k = np.array([1, 1, R/T]); A = A*k; Q = Q*k
    if meth == 'NN': return y[cKDTree(A).query(Q)[1]]
    if meth == 'IK':
        V = nat.GSLIBVariogram(nug, [nat.GSLIBStructure('spherical', 1-nug, R, R, R)]); SE = nat.SearchEllipsoid(3*R, 3*R, 3*R)
        return np.nan_to_num(np.asarray(nat.kriging_gslib(A.tolist(), y.tolist(), Q.tolist(), V, SE, max_data=24)['estimate']), nan=y.mean())
    if meth == 'SciPy': return RBFInterpolator(A, y, neighbors=50, kernel='linear', smoothing=nug/(1-nug)*R)(Q)
    Mdl.set_sparse_solver(True); m = Mdl('gen_cauchy' if meth == 'Cauchy' else 'spherical', R, nug/(1-nug)); m.set_drift('constant'); m.fit(A.tolist(), y.tolist()); return np.asarray(m.predict(Q.tolist()))
def surf_c(c, bw, k=20, ridge=.005):
    t = cKDTree(c[:, :2]); k = min(k, len(c))
    def f(q):
        q = np.atleast_2d(q); out = np.empty(len(q))
        for a in range(0, len(q), 50000):
            Q = q[a:a+50000]; d, j = t.query(Q, k); w = np.exp(-.5*((d - d[:, :1])/bw)**2); w /= w.sum(1, keepdims=True)
            X = (c[j, :2] - Q[:, None, :])/100.; z = c[j, 2]; mx = (w[..., None]*X).sum(1); mz = (w*z).sum(1); X = X - mx[:, None]; zc = z - mz[:, None]
            A = np.einsum('ij,ijk,ijl->ikl', w, X, X) + ridge*np.eye(2); b = np.linalg.solve(A, np.einsum('ij,ijk,ij->ik', w, X, zc)[..., None])[..., 0]
            out[a:a+50000] = mz - (b*mx).sum(1)
        return out
    return f
def auc(y, s): r = pd.Series(s).rank().to_numpy(); n1 = y.sum(); return (r[y == 1].sum() - n1*(n1+1)/2)/(n1*(len(y)-n1))
def f1(y, b): return 2*(y*b).sum()/(y.sum()+b.sum())
def brier(y, p): return float(np.mean((np.clip(p, 0, 1) - y)**2))
def folds(h, k, seed): u = np.unique(h); f = np.random.default_rng(seed).permutation(np.arange(len(u)) % k); return f[np.searchsorted(u, h)]
