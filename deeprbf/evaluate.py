# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Anisotropic, tiled evaluation of the implicit field on large node sets.

The implicit model is the DeepRBF 4.0 one (kernel ``-r``, linear drift, nugget ratio ``tau``).
:func:`evaluate_tiled` fits it tile by tile: each tile of nodes uses the data inside the tile
plus a margin, capped at ``max_points`` by thinning the outside data on a voxel grid (inside
and contact points are kept first). With a tile larger than the model it is one global solve.

:class:`Anisotropy` turns a geological orientation (strike, dip, plunge) and range ratios into
the scaled coordinates in which the isotropic kernel acts.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from .uncertainty import interpolate

__all__ = ["Anisotropy", "evaluate_tiled", "thin_voxel"]


def _unit(az_deg: float, plunge_deg: float) -> np.ndarray:
    a, p = np.radians(az_deg), np.radians(plunge_deg)
    return np.array([np.sin(a) * np.cos(p), np.cos(a) * np.cos(p), -np.sin(p)])


@dataclass(frozen=True)
class Anisotropy:
    """Orientation and range ratios of continuity.

    ``strike`` (degrees from north, right-hand rule: the plane dips to ``strike + 90``),
    ``dip`` (0-90), ``plunge`` (rake of the major axis within the plane, measured from the
    strike line, positive down) and ``ratios`` = (major, semi-major, minor) ranges (any scale;
    only ratios matter). Axes: major in the plane along the plunge; semi in the plane normal to
    it; minor normal to the plane.
    """
    strike: float = 90.0
    dip: float = 90.0
    plunge: float = 0.0
    ratios: tuple = (1.0, 1.0, 1.0)

    def axes(self) -> np.ndarray:
        s = _unit(self.strike, 0.0)
        d = _unit(self.strike + 90.0, self.dip)                  # down-dip
        r = np.radians(self.plunge)
        major = np.cos(r) * s + np.sin(r) * d
        normal = np.cross(s, d); normal /= np.linalg.norm(normal)
        semi = np.cross(normal, major); semi /= np.linalg.norm(semi)
        return np.vstack([major, semi, normal])

    def transform(self, P, centre=None) -> np.ndarray:
        """Points in scaled anisotropic coordinates (distances there are isotropic)."""
        P = np.asarray(P, float)
        c = np.zeros(3) if centre is None else np.asarray(centre, float)
        A = self.axes() / np.asarray(self.ratios, float)[:, None]
        return (P - c) @ A.T


def thin_voxel(P: np.ndarray, cell: float) -> np.ndarray:
    """Indices of one point per occupied voxel of size ``cell`` (first point kept)."""
    k = np.floor(np.asarray(P, float) / cell).astype(np.int64)
    k -= k.min(0)
    key = (k[:, 0] * (k[:, 1].max() + 1) + k[:, 1]) * (k[:, 2].max() + 1) + k[:, 2]
    _, first = np.unique(key, return_index=True)
    return np.sort(first)


def evaluate_tiled(X, f, nodes, tau: float = 0.0, anisotropy: Optional[Anisotropy] = None,
                   tile: float = 60.0, margin: float = 30.0, max_points: int = 7000,
                   thin_cell: float = 2.5, fill: float = np.nan,
                   factor_once_limit: int = 8000) -> np.ndarray:
    """Deterministic implicit field at ``nodes``, solved in plan-view tiles.

    Parameters
    ----------
    X, f : data points (n, 3) and signed values (negative inside, 0 on contacts).
    nodes : (m, 3) evaluation points.
    tau : nugget ratio.
    anisotropy : optional :class:`Anisotropy`; data and nodes are transformed together.
    tile, margin : tile size and data margin in metres (plan view).
    max_points : cap on data per tile; outside points are thinned first, then inside ones.
    fill : value for nodes whose tile has no data.

    Returns the field at each node (``fill`` where a tile has no data).
    """
    X = np.asarray(X, float); f = np.asarray(f, float).ravel(); N = np.asarray(nodes, float)
    if X.ndim != 2 or X.shape[1] != 3 or N.ndim != 2 or N.shape[1] != 3:
        raise ValueError("X and nodes must be (n, 3) arrays")
    if f.size != len(X):
        raise ValueError("f needs one value per data point")
    out = np.full(len(N), fill, dtype=float)
    if len(N) == 0 or len(X) == 0:
        return out
    centre = X.mean(0)
    T = (lambda P: anisotropy.transform(P, centre)) if anisotropy is not None else (lambda P: P - centre)
    x0, y0 = min(X[:, 0].min(), N[:, 0].min()), min(X[:, 1].min(), N[:, 1].min())
    ix = np.floor((N[:, 0] - x0) / tile).astype(np.int64)
    iy = np.floor((N[:, 1] - y0) / tile).astype(np.int64)
    order = np.lexsort((iy, ix)); keys = np.c_[ix[order], iy[order]]
    starts = np.r_[0, np.flatnonzero(np.any(np.diff(keys, axis=0) != 0, axis=1)) + 1, len(order)]
    for s0, s1 in zip(starts[:-1], starts[1:]):
        sel = order[s0:s1]
        a, b = keys[s0]
        lo_x, lo_y = x0 + a * tile - margin, y0 + b * tile - margin
        hi_x, hi_y = x0 + (a + 1) * tile + margin, y0 + (b + 1) * tile + margin
        w = np.flatnonzero((X[:, 0] >= lo_x) & (X[:, 0] < hi_x) & (X[:, 1] >= lo_y) & (X[:, 1] < hi_y))
        cell = thin_cell
        while len(w) > max_points:
            ins = w[f[w] <= 0]; ots = w[f[w] > 0]
            ots = ots[thin_voxel(X[ots], cell)]
            if len(ins) > 0.65 * max_points:
                ins = ins[thin_voxel(X[ins], cell)]
            w = np.r_[ins, ots]; cell *= 1.3
        if len(w) < 5:
            continue
        out[sel] = interpolate(T(X[w]), f[w], T(N[sel]), tau, factor_once_limit)
    return out
