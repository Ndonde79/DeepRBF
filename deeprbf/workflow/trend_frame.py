# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
# Founder and CEO: Ramadhani W. Ndonde.
"""Trend-line unfolding frame (4.1).

For mineralisation that bends (an arch, a fold hinge, a curved vein), a single plane of anisotropy joins the limbs
through the core of the bend. TrendFrame unfolds space along a digitised trend line drawn in one plane (for example an
east-elevation section, plane "xz") and measures the anisotropy along and across that line instead:

    a = distance along the (smoothed) trend line, d = distance across it (left of the direction of travel, i.e.
    "up" for a line drawn west to east in an "xz" section), t = the remaining world axis.

Ranges are given as (along, third axis, across). The frame is a drop-in for anisotropy.Frame: calling it returns
range-normalised coordinates; rotate() returns the unfolded coordinates in metres.
"""
import numpy as np
from scipy.spatial import cKDTree

_PLANES = {'xz': (0, 2, 1), 'xy': (0, 1, 2), 'yz': (1, 2, 0)}


class TrendFrame:
    def __init__(self, points, ranges, plane='xz', smooth=40.0, step=1.0, origin=None):
        if plane not in _PLANES: raise ValueError(f'plane must be one of {sorted(_PLANES)}')
        P = np.asarray(points, float)
        if P.ndim != 2 or P.shape[1] != 2 or len(P) < 2: raise ValueError('points: at least two (u, v) vertices in the plane')
        self.r = np.asarray(ranges, float)
        if self.r.shape != (3,) or (self.r <= 0).any(): raise ValueError('ranges must be three positive lengths (along, third axis, across)')
        if step <= 0 or smooth < 0: raise ValueError('step must be positive and smooth non-negative')
        self.plane, self.ctrl, self.smooth, self.step = plane, P, float(smooth), float(step)
        self.iu, self.iv, self.it = _PLANES[plane]
        seg = np.cumsum(np.r_[0, np.hypot(*np.diff(P, axis=0).T)])
        if seg[-1] <= 0: raise ValueError('trend line has zero length')
        a = np.arange(0, seg[-1] + 1e-9, step); line = np.c_[np.interp(a, seg, P[:, 0]), np.interp(a, seg, P[:, 1])]
        k = int(round(smooth / step)) | 1                                    # odd moving-average window
        if k > 1 and k < len(line):
            ker = np.ones(k) / k
            line = np.c_[np.convolve(np.pad(line[:, 0], k // 2, 'edge'), ker, 'valid'),
                         np.convolve(np.pad(line[:, 1], k // 2, 'edge'), ker, 'valid')]
        tang = np.gradient(line, axis=0); tang /= np.linalg.norm(tang, axis=1, keepdims=True)
        self.a, self.line, self.tang, self.nrm = a, line, tang, np.c_[-tang[:, 1], tang[:, 0]]
        self._tree = cKDTree(line)
        self.o = np.zeros(3) if origin is None else np.asarray(origin, float)

    def rotate(self, xyz):
        """World XYZ -> unfolded (along, third axis, across) in metres. Points beyond the line ends extend along the
        end tangent."""
        X = np.asarray(xyz, float); uv = X[:, [self.iu, self.iv]]
        j = self._tree.query(uv)[1]; dv = uv - self.line[j]
        return np.c_[self.a[j] + (dv * self.tang[j]).sum(1), X[:, self.it], (dv * self.nrm[j]).sum(1)]

    def __call__(self, xyz):
        return (self.rotate(xyz) - self.rotate(self.o[None])[0]) / self.r

    def describe(self):
        return dict(type='trend_line', plane=self.plane, points=self.ctrl.tolist(), smooth=self.smooth, step=self.step,
                    ranges_along_third_across=self.r.tolist(), length=float(self.a[-1]))
