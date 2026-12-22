# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Block support (4.0.1): explicit discretisation, ordinary block kriging in the GSLIB frame, block fractions
inside a solid.

A point estimate at a block centroid is not a block estimate: the 4.0.0 worked example kriged centroids and
reported them as blocks. Here every block is represented by an explicit nx x ny x nz grid of discretisation points;
the block estimate is ordinary kriging of the block average, with point-to-block covariances averaged over those
points and the block variance from the block-block average covariance. The nugget is a point-support component and
is excluded from the block averages (as kt3d with discretisation). Tonnes and metal should be aggregated from
block estimates times the block volume inside the domain (``fraction_inside``), never from centroid flags.
"""
from __future__ import annotations

import numpy as np

__all__ = ["gslib_covariance", "discretise", "fraction_inside", "block_ordinary_kriging"]


def _rot(azimuth, dip, rake, r1, r2, r3):
    import deeprbf_recovered as n
    return np.asarray(n.gslib_rotation(azimuth, dip, rake, r1, r2, r3), float).reshape(3, 3)


def gslib_covariance(vario, A, B, nugget_at_zero=True):
    """Covariance matrix between point sets A (n,3) and B (m,3) for a ``deeprbf_recovered.GSLIBVariogram``.
    Same model as the native GSLIB estimators (spherical, exponential, gaussian structures)."""
    A = np.atleast_2d(np.asarray(A, float)); B = np.atleast_2d(np.asarray(B, float))
    D = A[:, None, :] - B[None, :, :]; C = np.zeros(D.shape[:2])
    for s in vario.structures:
        h = np.linalg.norm(D @ _rot(s.azimuth, s.dip, s.rake, s.range_major, s.range_minor, s.range_vertical).T, axis=2)
        if s.type == "spherical": r = np.where(h < 1.0, 1.0 - h * (1.5 - 0.5 * h * h), 0.0)
        elif s.type == "exponential": r = np.exp(-3.0 * h)
        elif s.type == "gaussian": r = np.exp(-3.0 * h * h)
        else: raise ValueError(f"unsupported structure type {s.type}")
        C += s.cc * r
    if nugget_at_zero:
        C[np.all(D == 0.0, axis=2)] = vario.sill()
    return C


def discretise(centres, sizes, nd=(3, 3, 3)):
    """(nb, prod(nd), 3) discretisation points: cell centres of an nd grid inside each block."""
    c = np.atleast_2d(np.asarray(centres, float)); s = np.broadcast_to(np.asarray(sizes, float), c.shape)
    nd = tuple(int(k) for k in nd)
    if len(nd) != 3 or min(nd) < 1: raise ValueError("nd must be three positive integers")
    if (s <= 0).any() or not np.isfinite(s).all() or not np.isfinite(c).all(): raise ValueError("finite centres and positive sizes required")
    u = [(np.arange(k) + 0.5) / k - 0.5 for k in nd]
    off = np.stack(np.meshgrid(*u, indexing="ij"), -1).reshape(-1, 3)
    return c[:, None, :] + off[None] * s[:, None, :]


def fraction_inside(triangles, centres, sizes, nd=(4, 4, 4)):
    """Share of each block inside a closed solid, from the discretisation points (exact edge rule of mesh.inside).
    Returns (fraction, boundary_points) per block."""
    from .mesh import inside
    P = discretise(centres, sizes, nd); nb, k, _ = P.shape
    flag, bnd = inside(triangles, P.reshape(-1, 3), return_boundary=True)
    return flag.reshape(nb, k).mean(1), bnd.reshape(nb, k).sum(1)


def _cov_batch(vario, D, nugget_mask=None):
    """Covariance for lag arrays D (..., 3); nugget added where nugget_mask is True."""
    C = np.zeros(D.shape[:-1])
    for s in vario.structures:
        h = np.linalg.norm(D @ _rot(s.azimuth, s.dip, s.rake, s.range_major, s.range_minor, s.range_vertical).T, axis=-1)
        if s.type == "spherical": r = np.where(h < 1.0, 1.0 - h * (1.5 - 0.5 * h * h), 0.0)
        elif s.type == "exponential": r = np.exp(-3.0 * h)
        elif s.type == "gaussian": r = np.exp(-3.0 * h * h)
        else: raise ValueError(f"unsupported structure type {s.type}")
        C += s.cc * r
    if nugget_mask is not None:
        C = C + vario.nugget * nugget_mask
    return C


def block_ordinary_kriging(X, v, centres, sizes, vario, search, max_data=24, min_data=4, nd=(3, 3, 3), batch=2000):
    """Ordinary block kriging with an explicit discretisation.

    Neighbours: data inside the GSLIB search ellipsoid of the block centre, nearest ``max_data`` in the search
    metric (one neighbourhood per block, as kt3d). Returns dict(estimate, variance, n_samples, n_available,
    status) per block; status is 'ok', 'too_few_data' or 'singular' and the estimate is NaN unless 'ok'.
    Exact duplicate locations raise."""
    from scipy.spatial import cKDTree
    X = np.asarray(X, float); v = np.asarray(v, float); C = np.atleast_2d(np.asarray(centres, float))
    if X.ndim != 2 or X.shape[1] != 3 or len(v) != len(X) or not (np.isfinite(X).all() and np.isfinite(v).all()):
        raise ValueError("finite (n,3) data and n values required")
    if not (1 <= min_data <= max_data <= 128): raise ValueError("need 1 <= min_data <= max_data <= 128")
    if len(np.unique(X, axis=0)) != len(X): raise ValueError("exact duplicate sample locations: resolve them first")
    S = np.broadcast_to(np.asarray(sizes, float), C.shape)
    Dz = discretise(C[:1], S[:1], nd)[0] - C[0]                     # offsets (uniform sizes) or per block below
    uniform = np.allclose(S, S[0])
    Rs = _rot(search.azimuth, search.dip, search.rake, search.radius_major, search.radius_minor, search.radius_vertical)
    tree = cKDTree(X @ Rs.T); q = C @ Rs.T
    nb = len(C); k = int(np.prod(nd))
    out = dict(estimate=np.full(nb, np.nan), variance=np.full(nb, np.nan), n_samples=np.zeros(nb, int),
               n_available=np.asarray(tree.query_ball_point(q, 1.0 + 1e-12, return_length=True), int),
               status=np.array(["too_few_data"] * nb, dtype=object))
    dist, idx = tree.query(q, k=min(max_data, len(X)), distance_upper_bound=1.0 + 1e-12)
    dist = dist.reshape(nb, -1); idx = idx.reshape(nb, -1)
    m_all = np.isfinite(dist).sum(1)
    # block-block average covariance: one value for uniform blocks
    def cbb_of(off):
        Dd = off[:, None, :] - off[None, :, :]
        return _cov_batch(vario, Dd, None if k > 1 else np.ones((1, 1))).mean()
    cbb_u = cbb_of(Dz) if uniform else None
    for m in np.unique(m_all):
        if m < min_data: continue
        rows = np.flatnonzero(m_all == m)
        for r0 in range(0, len(rows), batch):
            b = rows[r0:r0 + batch]; sel = idx[b, :m]; P = X[sel]                     # (B, m, 3)
            A = np.ones((len(b), m + 1, m + 1)); A[:, m, m] = 0.0
            Dpp = P[:, :, None, :] - P[:, None, :, :]
            A[:, :m, :m] = _cov_batch(vario, Dpp, np.eye(m)[None])
            off = Dz[None] if uniform else np.stack([discretise(C[j], S[j], nd)[0] - C[j] for j in b])
            Dpb = P[:, :, None, :] - (C[b][:, None, None, :] + off[:, None, :, :])   # (B, m, k, 3)
            cpb = _cov_batch(vario, Dpb).mean(2)
            rhs = np.concatenate([cpb, np.ones((len(b), 1))], 1)
            with np.errstate(all="ignore"):
                try:
                    w = np.linalg.solve(A, rhs[..., None])[..., 0]
                except np.linalg.LinAlgError:
                    w = np.stack([np.linalg.lstsq(a, r, rcond=None)[0] for a, r in zip(A, rhs)])
                res = np.linalg.norm(np.einsum('bij,bj->bi', A, w) - rhs, axis=1)
            good = np.isfinite(w).all(1) & (res <= 1e-8 * np.maximum(1.0, np.linalg.norm(rhs, axis=1)))
            cbb = cbb_u if uniform else np.array([cbb_of(o) for o in off])
            est = np.einsum('bi,bi->b', w[:, :m], v[sel]); var = cbb - np.einsum('bi,bi->b', w[:, :m], cpb) - w[:, m]
            out["estimate"][b[good]] = est[good]; out["variance"][b[good]] = np.maximum(var, 0.0)[good]
            out["n_samples"][b[good]] = m; out["status"][b[good]] = "ok"; out["status"][b[~good]] = "singular"
    return out
