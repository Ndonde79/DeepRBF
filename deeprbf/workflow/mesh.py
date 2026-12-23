# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Field grids to closed wireframes. Small bodies are removed on the voxel grid BEFORE contouring (removing mesh pieces
afterwards cuts holes in closed surfaces). Clipping by box and by a topography surface is applied to the field, so
surfaces close against the clip. Readers/writers: Surpac .str/.dtm, DXF 3DFACE. Point-in-mesh by vertical ray parity with an exact
shared-edge/vertex rule (each crossing counted once, independent of mesh orientation)."""
from __future__ import annotations
import numpy as np
from scipy.ndimage import label, generate_binary_structure

def grid_axes(lo, hi, spacing):
    """Node coordinates per axis; spacing is one length or one per axis (4.2)."""
    return [np.arange(l, h + 1e-9, s) for l, h, s in zip(lo, hi, np.broadcast_to(np.asarray(spacing, float), 3))]

def evaluate(predict, lo, hi, spacing, slab=1, keep=None, fill=0.0):
    """predict: function (n,3 world) -> (n,) values. Evaluated one x-slab at a time to bound memory. keep (4.2):
    function (n,3) -> bool; nodes it rejects are not evaluated and get `fill`."""
    ax = grid_axes(lo, hi, spacing); f = np.empty([len(a) for a in ax])
    for i in range(0, len(ax[0]), slab):
        G = np.stack(np.meshgrid(ax[0][i:i + slab], ax[1], ax[2], indexing='ij'), -1)
        P = G.reshape(-1, 3); k = np.ones(len(P), bool) if keep is None else keep(P); v = np.full(len(P), float(fill))
        if k.any(): v[k] = np.asarray(predict(P[k]))
        f[i:i + slab] = v.reshape(G.shape[:3])
    return f, ax

def clip_topography(f, ax, topo_xyz, iso):
    """Set the field below iso above a topography given as scattered XYZ points (linear interpolation, nearest outside)."""
    from scipy.interpolate import griddata
    gx, gy = np.meshgrid(ax[0], ax[1], indexing='ij'); xy = np.c_[gx.ravel(), gy.ravel()]; t = np.asarray(topo_xyz, float)
    z = griddata(t[:, :2], t[:, 2], xy, 'linear'); bad = np.isnan(z)
    if bad.any(): z[bad] = griddata(t[:, :2], t[:, 2], xy[bad], 'nearest')
    above = ax[2][None, None, :] > z.reshape(gx.shape)[..., None]
    return np.where(above, np.minimum(f, iso - 1.0), f)

def topography_heights(ax, topo_xyz):
    """Topography elevation on the grid's XY nodes (linear interpolation, nearest outside the points' hull)."""
    from scipy.interpolate import griddata
    gx, gy = np.meshgrid(ax[0], ax[1], indexing='ij'); xy = np.c_[gx.ravel(), gy.ravel()]; t = np.asarray(topo_xyz, float)
    z = griddata(t[:, :2], t[:, 2], xy, 'linear'); bad = np.isnan(z)
    if bad.any(): z[bad] = griddata(t[:, :2], t[:, 2], xy[bad], 'nearest')
    return z.reshape(gx.shape)

def soft_cap(f, excess, iso, ramp):
    """4.1: smooth limit. Where `excess` (metres past a limit: height above topography, distance beyond the
    extrapolation limit) is positive the field is capped at iso - excess / ramp, so the boundary sits on the limit and
    the field falls by one unit every `ramp` metres past it. Unlike a hard cut, this leaves no stepped faces."""
    if ramp <= 0: raise ValueError('ramp must be positive')
    return np.minimum(f, iso - np.asarray(excess, float) / float(ramp))

def soft_topography(f, ax, topo_xyz, iso, ramp):
    """Smooth topography limit: the shell meets the topography surface instead of stopping at the grid cell below it."""
    z = topography_heights(ax, topo_xyz)
    return soft_cap(f, ax[2][None, None, :] - z[..., None], iso, ramp)

def soft_distance_limit(f, ax, frame_rotate, data_xyz, lengths, iso, ramp, slab=200000):
    """Smooth extrapolation limit: distance to the nearest data point measured in the frame's axes (metres, via
    frame_rotate), scaled so that `lengths` (one per axis) all count as the limit; beyond it the field ramps down."""
    from scipy.spatial import cKDTree
    L = np.asarray(lengths, float)
    if L.shape != (3,) or (L <= 0).any(): raise ValueError('lengths must be three positive distances')
    s = L[0] / L; tree = cKDTree(frame_rotate(np.asarray(data_xyz, float)) * s)
    G = np.stack(np.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); d = np.empty(len(G))
    for i in range(0, len(G), slab):
        d[i:i + slab] = tree.query(frame_rotate(G[i:i + slab]) * s, distance_upper_bound=L[0] + 20 * ramp)[0]
    d = np.minimum(d, L[0] + 20 * ramp).reshape(f.shape)
    return soft_cap(f, d - L[0], iso, ramp)

def near_data(frame_rotate, data_xyz, lengths, margin):
    """Function (n,3) -> bool: points within the distance limit plus `margin` metres (metric of soft_distance_limit)."""
    from scipy.spatial import cKDTree
    L = np.asarray(lengths, float)
    if L.shape != (3,) or (L <= 0).any(): raise ValueError('lengths must be three positive distances')
    s = L[0] / L; tree = cKDTree(frame_rotate(np.asarray(data_xyz, float)) * s)
    return lambda P: np.isfinite(tree.query(frame_rotate(P) * s, distance_upper_bound=L[0] + margin)[0])

def footprint_excess(frame_rotate, data_xyz, lengths, bridge, resolution):
    """Extrapolation limit with bridging (4.2), measured in the plane of the model frame. Returns a function (n,3) ->
    metres past the limit (negative inside). The footprint is every in-plane position within `bridge` of a data point,
    trimmed back by (bridge - lengths[0]): a gap between holes is kept when all of it lies within `bridge` of a hole,
    while the outer edge stops lengths[0] beyond the last holes."""
    from scipy.ndimage import distance_transform_edt, map_coordinates
    from scipy.spatial import cKDTree
    L = np.asarray(lengths, float); bridge, r = float(bridge), float(resolution)
    if L.shape != (3,) or (L <= 0).any(): raise ValueError('lengths must be three positive distances')
    if bridge < L[0] or r <= 0: raise ValueError('bridge must be at least lengths[0]')
    s = L[0] / L[:2]; D = frame_rotate(np.asarray(data_xyz, float))[:, :2] * s; D = np.unique((D / (0.1 * r)).round(), axis=0) * 0.1 * r
    lo = D.min(0) - bridge - 4 * r; n = np.ceil((D.max(0) + bridge + 4 * r - lo) / r).astype(int) + 1
    g = np.stack(np.meshgrid(*[lo[i] + r * np.arange(n[i]) for i in range(2)], indexing='ij'), -1).reshape(-1, 2)
    d = cKDTree(D).query(g)[0].reshape(n); e = np.where(d <= bridge, -distance_transform_edt(d <= bridge) * r, d - bridge) + (bridge - L[0])
    def excess(P):
        q = frame_rotate(P)[:, :2] * s; c = (q - lo) / r; v = map_coordinates(e, c.T, order=1, mode='nearest')
        return v + r * np.linalg.norm(c - np.clip(c, 0, n - 1), axis=1)                        # beyond the raster: add the distance to it
    return excess

def filter_small(f, spacing, iso, min_volume):
    inside = f >= iso; lab, nb = label(inside, generate_binary_structure(3, 3))
    vol = np.bincount(lab.ravel()) * float(np.prod(np.broadcast_to(spacing, 3))); vol[0] = 0; keep = vol >= min_volume
    g = np.where(keep[lab] | ~inside, f, np.minimum(f, iso - 1e-3))
    return g, dict(bodies_found=int(nb), bodies_kept=int(keep[1:].sum()), bodies_removed=int(nb - keep[1:].sum()), body_volumes_m3=sorted(vol[1:][keep[1:]].round(1).tolist(), reverse=True))

def contour(f, ax, iso):
    try:
        from skimage.measure import marching_cubes
    except ImportError as e:
        raise ImportError('Contouring needs scikit-image (pip install scikit-image)') from e
    h = ax[0][1] - ax[0][0]; fp = np.pad(f, 1, constant_values=min(float(np.nanmin(f)), iso) - 1.0)   # closes surfaces at the grid faces
    V, F, _, _ = marching_cubes(fp, iso, spacing=(h, ax[1][1] - ax[1][0], ax[2][1] - ax[2][0]))
    V = V + np.array([a[0] for a in ax]) - np.array([h, ax[1][1] - ax[1][0], ax[2][1] - ax[2][0]])
    # 4.1: the padding closes a body that reaches the grid's edge slightly beyond it; clamp those vertices onto the
    # grid faces so the closed surface (and its volume) ends exactly at the model limits.
    return np.clip(V, [a[0] for a in ax], [a[-1] for a in ax]), F

def volume(V, F):
    T = V[F]; return float(abs(np.einsum('ij,ij->i', T[:, 0], np.cross(T[:, 1], T[:, 2])).sum() / 6))

def write_surpac(V, F, path_stem, name='deeprbf'):
    with open(path_stem + '.str', 'w') as s:
        s.write(f'{name},,,\n0, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000\n')
        for x, y, z in V: s.write(f'1,{y:.3f},{x:.3f},{z:.3f},\n')                 # Surpac: Y, X, Z
        s.write('0, 0.000, 0.000, 0.000,\n0, 0.000, 0.000, 0.000, END\n')
    stem = path_stem.replace('\\', '/').split('/')[-1]
    with open(path_stem + '.dtm', 'w') as d:
        d.write(f'{stem}.str,\n0, 0.000, 0.000, 0.000, END\nOBJECT, 1,\nTRISOLATION, 1,\n')
        for i, (a, b, c) in enumerate(F, 1): d.write(f'{i}, {a + 1}, {b + 1}, {c + 1}, 0, 0, 0,\n')
        d.write('END\n')

def write_dxf(V, F, path, layer='SHELL'):
    with open(path, 'w') as d:
        d.write('0\nSECTION\n2\nENTITIES\n')
        for t in V[F]:
            d.write(f'0\n3DFACE\n8\n{layer}\n')
            for k, (x, y, z) in enumerate([t[0], t[1], t[2], t[2]]): d.write(f'1{k}\n{x:.3f}\n2{k}\n{y:.3f}\n3{k}\n{z:.3f}\n')
        d.write('0\nENDSEC\n0\nEOF\n')

def read_surpac(dtm, strf):
    P = []
    for line in open(strf, errors='ignore').read().splitlines()[2:]:
        f = line.split(',')
        if len(f) >= 4 and f[0].strip() not in ('0', ''): P.append((float(f[2]), float(f[1]), float(f[3])))
    T = [tuple(int(x) for x in f[1:4]) for f in ([v.strip() for v in l.split(',')] for l in open(dtm, errors='ignore').read().splitlines()) if len(f) >= 4 and f[0].isdigit() and f[1].isdigit()]
    return np.array(P)[np.array(T) - 1]

def read_dxf(path):
    L = open(path, errors='ignore').read().splitlines(); out = []; i = 0
    while i < len(L):
        if L[i].strip() == '3DFACE':
            v = {}; i += 1
            while i < len(L) - 1 and L[i].strip() != '0':
                code, val = L[i].strip(), L[i + 1].strip(); i += 2
                if code in ('10', '20', '30', '11', '21', '31', '12', '22', '32'): v[code] = float(val)
            if len(v) == 9: out.append([[v['10'], v['20'], v['30']], [v['11'], v['21'], v['31']], [v['12'], v['22'], v['32']]])
        else: i += 1
    return np.array(out)

def read_wireframe(path):
    """Triangles (n, 3, 3) from DXF 3DFACEs, a Surpac .dtm/.str pair or a Datamine wireframe triangle file (*tr.dm,
    with its *pt.dm point file; 4.1)."""
    if path.lower().endswith('.dxf'): return read_dxf(path)
    if path.lower().endswith('.dm'):
        from ..datamine import read_wireframe as dm_wf
        V, F = dm_wf(path); return V[F]
    stem = path[:-4]; return read_surpac(stem + '.dtm', stem + '.str')

def _canonical_edge(a, b):
    """Lexicographically ordered edge (lo, hi - lo) so a shared edge is evaluated identically in both triangles."""
    swap = (a[:, 0] > b[:, 0]) | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
    lo = np.where(swap[:, None], b, a); hi = np.where(swap[:, None], a, b)
    return lo, hi - lo

def inside(T, P, cell=10.0, return_boundary=False):
    """Point-in-closed-mesh by vertical (+z) ray parity with an exact tie rule.

    A point whose vertical ray passes through a shared edge or vertex is assigned by symbolic perturbation: an edge
    belongs to the triangle on the left of its lexicographically ordered direction, which equals moving the point by an
    infinitesimal (-eta, 1) in plan. Each crossing of a closed surface is then counted exactly once and the answer does
    not depend on how the mesh is oriented (DeepRBF 4.0.0 counted shared edges twice). A point exactly on a face counts
    as below it (inside for that face). return_boundary=True also returns points lying on the surface within 1e-9 of
    the local scale, so callers can report them as an explicit boundary class.
    T: (n,3,3) triangles; P: (m,3) points."""
    T = np.asarray(T, float); P = np.asarray(P, float)
    if T.ndim != 3 or T.shape[1:] != (3, 3) or P.ndim != 2 or P.shape[1] != 3: raise ValueError('T must be (n,3,3), P (m,3)')
    if not (np.isfinite(T).all() and np.isfinite(P).all()): raise ValueError('non-finite coordinates')
    area2 = (T[:, 1, 0] - T[:, 0, 0]) * (T[:, 2, 1] - T[:, 0, 1]) - (T[:, 1, 1] - T[:, 0, 1]) * (T[:, 2, 0] - T[:, 0, 0])
    T_all = T; T = T[area2 != 0.0]                        # vertical facets: a perturbed ray never meets them
    res = np.zeros(len(P), bool)
    if not len(T) or not len(P): return (res, on_surface(T_all, P)) if return_boundary else res
    lo = P[:, :2].min(0) - cell; g = lambda xy: np.floor((xy - lo) / cell).astype(int)
    tmin = g(T[:, :, :2].min(1)); tmax = g(T[:, :, :2].max(1)); grid = {}
    for k in range(len(T)):
        for ix in range(tmin[k, 0], tmax[k, 0] + 1):
            for iy in range(tmin[k, 1], tmax[k, 1] + 1): grid.setdefault((ix, iy), []).append(k)
    scale = max(1.0, float(np.abs(T).max()))
    pc = g(P[:, :2]); order = np.lexsort((pc[:, 1], pc[:, 0])); s = pc[order]
    for grp in np.split(order, np.flatnonzero(np.any(np.diff(s, axis=0) != 0, axis=1)) + 1):
        tri = grid.get(tuple(pc[grp[0]]))
        if not tri: continue
        A = T[tri]; p = P[grp]; q = p[:, :2]; ok = np.ones((len(p), len(A)), bool); onedge = np.zeros_like(ok)
        for i0, i1, i2 in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
            elo, d = _canonical_edge(A[:, i0, :2], A[:, i1, :2])
            e = d[None, :, 0] * (q[:, None, 1] - elo[None, :, 1]) - d[None, :, 1] * (q[:, None, 0] - elo[None, :, 0])
            side = np.sign(d[:, 0] * (A[:, i2, 1] - elo[:, 1]) - d[:, 1] * (A[:, i2, 0] - elo[:, 0]))
            # interior lies on `side` of the canonical edge; on the edge the perturbed point is on its left (+)
            ok &= np.where(e == 0.0, side[None, :] > 0, e * side[None, :] > 0); onedge |= e == 0.0
        a, b, c = A[:, 0], A[:, 1], A[:, 2]; ab = (b - a)[:, :2]; ac = (c - a)[:, :2]; ap = q[:, None, :] - a[None, :, :2]
        den = ab[:, 0] * ac[:, 1] - ab[:, 1] * ac[:, 0]                       # nonzero: vertical facets removed above
        lb = (ap[..., 0] * ac[None, :, 1] - ap[..., 1] * ac[None, :, 0]) / den
        lc = (ab[None, :, 0] * ap[..., 1] - ab[None, :, 1] * ap[..., 0]) / den
        z = a[None, :, 2] + lb * (b[None, :, 2] - a[None, :, 2]) + lc * (c[None, :, 2] - a[None, :, 2])
        res[grp] = ((ok & (z >= p[:, None, 2])).sum(1) % 2) == 1
    return (res, on_surface(T_all, P, tol=1e-9 * scale, cell=cell)) if return_boundary else res

def on_surface(T, P, tol=1e-9, cell=10.0):
    """Points within `tol` of any triangle (vertical facets included): the explicit boundary class for containment."""
    T = np.asarray(T, float); P = np.asarray(P, float); out = np.zeros(len(P), bool)
    if not len(T) or not len(P): return out
    lo = P[:, :2].min(0) - cell; g = lambda xy: np.floor((xy - lo) / cell).astype(int)
    tmin = g(T[:, :, :2].min(1) - tol); tmax = g(T[:, :, :2].max(1) + tol); grid = {}
    for k in range(len(T)):
        for ix in range(tmin[k, 0], tmax[k, 0] + 1):
            for iy in range(tmin[k, 1], tmax[k, 1] + 1): grid.setdefault((ix, iy), []).append(k)
    pc = g(P[:, :2]); order = np.lexsort((pc[:, 1], pc[:, 0])); s = pc[order]
    for grp in np.split(order, np.flatnonzero(np.any(np.diff(s, axis=0) != 0, axis=1)) + 1):
        tri = grid.get(tuple(pc[grp[0]]))
        if not tri: continue
        A = T[tri]; p = P[grp]; a = A[:, 0]; e0 = A[:, 1] - a; e1 = A[:, 2] - a; n = np.cross(e0, e1)
        nn = np.linalg.norm(n, axis=1); good = nn > 0; nh = np.where(good[:, None], n / np.where(good, nn, 1)[:, None], 0)
        r = p[:, None, :] - a[None]; dist = np.abs((r * nh[None]).sum(2))
        d00 = (e0 * e0).sum(1); d01 = (e0 * e1).sum(1); d11 = (e1 * e1).sum(1); den = np.where(good, d00 * d11 - d01 * d01, 1)
        d20 = (r * e0[None]).sum(2); d21 = (r * e1[None]).sum(2); v = (d11 * d20 - d01 * d21) / den; w = (d00 * d21 - d01 * d20) / den
        el = tol / np.sqrt(np.maximum(np.minimum(d00, d11), 1e-300))
        out[grp] = (good[None] & (dist <= tol) & (v >= -el) & (w >= -el) & (v + w <= 1 + el)).any(1)
    return out
