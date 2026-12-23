# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Trend-surface unfolding frame (4.2).

For a tabular body whose position wanders about its mean plane (a folded or warped seam, reef or vein), one flat plane
of anisotropy cuts across the body between holes. SurfaceFrame measures the anisotropy from a curved reference surface
instead:

    a, b = in-plane axes (maximum and intermediate, set by dip, dip azimuth and pitch as in anisotropy.Frame),
    c    = distance along the plane normal from the curved surface, not from the plane.

The surface is a height c0(a, b) over the plane: at each point a weighted plane is fitted through the k nearest trend
points with Gaussian weights exp(-0.5 ((d - d_min) / bandwidth)^2) and a small ridge on the slopes, so the surface
follows the points where they are close and continues with the local slope beyond them. Trend points are either the
centre of the ore composites of each hole (one tabular body per model) or points supplied by the user.

The surface is a height over a plane, so it cannot describe overturned or recumbent folds; use the trend-line frame or
split the body. When it is built from the ore composites it must be rebuilt from the training holes in every
withheld-hole fold (the shell workflow does this), otherwise the withheld holes leak into the frame.
"""
import numpy as np
from scipy.spatial import cKDTree
from .anisotropy import axes


def hole_centres(xyz, ore, holes):
    """Mean position of the ore composites of each hole: one trend point per hole with ore."""
    X = np.asarray(xyz, float); o = np.asarray(ore).astype(bool); h = np.asarray(holes).astype(str)
    if not o.any(): raise ValueError('trend surface: no composite at or above the cut-off')
    u, i = np.unique(h[o], return_inverse=True); n = np.bincount(i)
    return np.stack([np.bincount(i, X[o, j]) / n for j in range(3)], 1)


def local_plane(points, k=20):
    """(dip, dip azimuth) in degrees of the median of the planes fitted through each point and its k nearest
    neighbours in plan (robust weights). One plane through all points is misleading for a long narrow strip of holes
    along a body that wanders in plan: the wander is read as dip."""
    c = np.asarray(points, float)
    if len(c) < 4: raise ValueError('trend surface: at least four trend points are needed to estimate the plane')
    j = cKDTree(c[:, :2]).query(c[:, :2], min(k, len(c)))[1]; g = []
    for r in j:
        q = c[r]; G = np.c_[np.ones(len(q)), q[:, :2] - q[:, :2].mean(0)]; w = np.ones(len(q))
        for _ in range(15):
            s = np.sqrt(w)[:, None]; b = np.linalg.lstsq(G * s, q[:, 2] * s[:, 0], rcond=None)[0]
            e = np.abs(q[:, 2] - G @ b); m = max(1.5 * 1.4826 * np.median(e), 0.5); w = np.minimum(1.0, m / np.maximum(e, 1e-9))
        g.append(b[1:])
    g = np.median(g, 0)
    return float(np.degrees(np.arctan(np.hypot(*g)))), float(np.degrees(np.arctan2(-g[0], -g[1])) % 360.0)


def local_linear(points, bandwidth, k=20, ridge=0.005, length=100.0, chunk=50000):
    """Height function c0(a, b) of the curved surface. points: (n, 3) in the rotated axes (a, b, c), metres.
    The ridge is relative to in-plane distances in units of `length` metres."""
    c = np.asarray(points, float); t = cKDTree(c[:, :2]); k = min(int(k), len(c))
    def f(q):
        q = np.atleast_2d(np.asarray(q, float)); out = np.empty(len(q))
        for s in range(0, len(q), chunk):
            Q = q[s:s + chunk]; d, j = t.query(Q, k); d = d.reshape(len(Q), k); j = j.reshape(len(Q), k)
            w = np.exp(-0.5 * ((d - d[:, :1]) / bandwidth) ** 2); w /= w.sum(1, keepdims=True)
            X = (c[j, :2] - Q[:, None, :]) / length; z = c[j, 2]
            mx = (w[..., None] * X).sum(1); mz = (w * z).sum(1); X = X - mx[:, None]; zc = z - mz[:, None]
            A = np.einsum('ij,ijk,ijl->ikl', w, X, X) + ridge * np.eye(2)
            b = np.linalg.solve(A, np.einsum('ij,ijk,ij->ik', w, X, zc)[..., None])[..., 0]
            out[s:s + chunk] = mz - (b * mx).sum(1)
        return out
    return f


class SurfaceFrame:
    """Drop-in for anisotropy.Frame with a curved reference surface.

    points: (n, 3) trend points in world coordinates; ranges: maximum, intermediate, minimum; dip and dip_azimuth:
    the mean plane (None: estimated by local_plane); bandwidth: metres, or "auto" (smallest median error at trend
    points left out one at a time, from `bandwidths`)."""
    BANDWIDTHS = (20.0, 30.0, 40.0, 60.0, 80.0, 120.0)

    def __init__(self, points, ranges, dip=None, dip_azimuth=None, pitch=90.0, bandwidth=40.0, neighbours=20,
                 ridge=0.005, origin=None, bandwidths=None):
        P = np.asarray(points, float)
        if P.ndim != 2 or P.shape[1] != 3 or len(P) < 3 or not np.isfinite(P).all():
            raise ValueError('trend surface: at least three finite (X, Y, Z) trend points are needed')
        self.r = np.asarray(ranges, float)
        if self.r.shape != (3,) or (self.r <= 0).any(): raise ValueError('ranges must be three positive lengths (max, int, min)')
        if (dip is None) != (dip_azimuth is None): raise ValueError('give both dip and dip_azimuth, or neither')
        if ridge < 0 or neighbours < 3: raise ValueError('ridge must be non-negative and neighbours at least 3')
        self.estimated_plane = dip is None
        if dip is None: dip, dip_azimuth = local_plane(P, neighbours)
        self.dip, self.dip_azimuth, self.pitch = float(dip), float(dip_azimuth), float(pitch)
        self.A = axes(self.dip, self.dip_azimuth, self.pitch); self.c = P.mean(0)
        self.k, self.ridge, self.points = int(neighbours), float(ridge), P; C = (P - self.c) @ self.A.T
        self.bandwidth_errors = None
        if bandwidth == 'auto':
            self.bandwidth_errors = {float(b): self._left_out_error(C, float(b)) for b in (bandwidths or self.BANDWIDTHS)}
            bandwidth = min(self.bandwidth_errors, key=self.bandwidth_errors.get)
        self.bandwidth = float(bandwidth)
        if not self.bandwidth > 0: raise ValueError('bandwidth must be positive')
        self.height = local_linear(C, self.bandwidth, self.k, self.ridge)
        self.o = self.rotate((self.c if origin is None else np.asarray(origin, float))[None])[0]

    def _left_out_error(self, C, b):
        return float(np.median([abs(local_linear(np.delete(C, i, 0), b, self.k, self.ridge)(C[i:i + 1, :2])[0] - C[i, 2])
                                for i in range(len(C))]))

    def rotate(self, xyz):
        """World XYZ -> (maximum, intermediate, distance from the curved surface along the normal) in metres."""
        U = (np.asarray(xyz, float) - self.c) @ self.A.T
        U[:, 2] -= self.height(U[:, :2]); return U

    def __call__(self, xyz):
        return (self.rotate(xyz) - self.o) / self.r

    def describe(self):
        d = dict(type='trend_surface', trend_points=int(len(self.points)), dip=round(self.dip, 2),
                 dip_azimuth=round(self.dip_azimuth, 2), plane='estimated' if self.estimated_plane else 'given',
                 pitch=self.pitch, bandwidth=self.bandwidth, neighbours=self.k, ridge=self.ridge, ranges=self.r.tolist())
        if self.bandwidth_errors: d['left_out_error_by_bandwidth'] = {str(k): round(v, 3) for k, v in self.bandwidth_errors.items()}
        return d


def make_frame(trend, factor=1.0, origin=None, xyz=None, ore=None, holes=None, read_points=None):
    """The frame a "trend" settings block asks for: trend.surface, trend.line or a flat plane."""
    from .anisotropy import Frame
    from .trend_frame import TrendFrame
    r = np.asarray(trend['ranges'], float) * factor
    surf = trend.get('surface'); surf = {} if surf is True else surf
    if trend.get('line') and surf is not None and surf is not False: raise ValueError('trend: give "line" or "surface", not both')
    if trend.get('line'):
        ln = trend['line']; return TrendFrame(ln['points'], r, ln.get('plane', 'xz'), ln.get('smooth', 40.0), ln.get('step', 1.0), origin)
    if surf is not None and surf is not False:
        s = surf; p = s.get('points')
        if isinstance(p, str): p = read_points(p)
        elif p is None:
            if xyz is None or ore is None or holes is None:
                raise ValueError('trend.surface: this workflow needs "points" (a file or a list of X, Y, Z)')
            p = hole_centres(xyz, ore, holes)
        return SurfaceFrame(p, r, trend.get('dip'), trend.get('dip_azimuth'), trend.get('pitch', 90.0), s.get('bandwidth', 40.0),
                            s.get('neighbours', 20), s.get('ridge', 0.005), origin)
    return Frame(trend['dip'], trend['dip_azimuth'], trend.get('pitch', 90.0), r, origin)
