# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Point-in-solid containment: shared edges and vertices are counted once, so flags do not depend on mesh orientation.
4.0.0 counted a vertical ray through a shared edge twice (review 18 Dec 2026: 4,273 composite flags changed under
rotation of an exported Kilamongo solid)."""
import numpy as np
from deeprbf.workflow.mesh import inside


def voxel_surface(occ):
    """Closed triangulated boundary of a voxel set; every vertex on the integer grid (like exported DeepRBF solids)."""
    tris = []; nx, ny, nz = occ.shape; pad = np.pad(occ, 1)
    for ax in range(3):
        for sgn in (-1, 1):
            sh = np.roll(pad, -sgn, axis=ax)
            faces = np.argwhere(pad & ~sh)
            for f in faces - 1:
                v = f.astype(float); o = v.copy(); o[ax] += 1.0 if sgn > 0 else 0.0
                u, w = [a for a in range(3) if a != ax]
                c = [o.copy() for _ in range(4)]; c[1][u] += 1; c[2][u] += 1; c[2][w] += 1; c[3][w] += 1
                tris += [[c[0], c[1], c[2]], [c[0], c[2], c[3]]]
    return np.array(tris)


def blob(seed=0, n=9):
    r = np.random.default_rng(seed); occ = np.zeros((n, n, n), bool)
    for _ in range(6):
        c = r.integers(2, n - 2, 3); rad = r.integers(1, 3, 3)
        occ[c[0] - rad[0]:c[0] + rad[0] + 1, c[1] - rad[1]:c[1] + rad[1] + 1, c[2] - rad[2]:c[2] + rad[2] + 1] = True
    return occ


def lattice_points(n):
    """Points whose vertical rays pass through grid edges and vertices of the mesh, at voxel-centre heights."""
    g = np.arange(-1, n + 1.0, 0.5); X, Y, Z = np.meshgrid(g, g, np.arange(-0.5, n + 0.6, 1.0), indexing='ij')
    return np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)


def truth(occ, P):
    """Membership defined only where every voxel touching the point agrees; None elsewhere."""
    n = occ.shape[0]; pad = np.pad(occ, 1); out = np.full(len(P), -1)
    for k, p in enumerate(P):
        lo = np.floor(p - 1e-9).astype(int); hi = np.floor(p + 1e-9).astype(int)
        vals = {bool(pad[i + 1, j + 1, l + 1]) if -1 <= i <= n and -1 <= j <= n and -1 <= l <= n else False
                for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1) for l in range(lo[2], hi[2] + 1)}
        if len(vals) == 1: out[k] = int(vals.pop())
    return out


def rot(seed):
    q = np.random.default_rng(seed).normal(size=4); q /= np.linalg.norm(q); a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)], [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def test_grid_aligned_solid_edges_and_vertices():
    for seed in range(3):
        occ = blob(seed); T = voxel_surface(occ); P = lattice_points(occ.shape[0]); t = truth(occ, P)
        got = inside(T, P).astype(int); known = t >= 0
        assert known.sum() > 2000
        assert np.array_equal(got[known], t[known]), f'seed {seed}: {(got[known] != t[known]).sum()} wrong'


def test_rigid_rotation_does_not_change_off_boundary_flags():
    occ = blob(4); T = voxel_surface(occ); P = lattice_points(occ.shape[0]); t = truth(occ, P); known = t >= 0
    c = T.reshape(-1, 3).mean(0)
    for seed in range(5):
        R = rot(seed); Tr = (T - c) @ R.T + c + 1000.0; Pr = (P - c) @ R.T + c + 1000.0
        assert np.array_equal(inside(Tr, Pr)[known], t[known].astype(bool))


def test_boundary_class_and_translation():
    occ = np.zeros((3, 3, 3), bool); occ[1, 1, 1] = True; T = voxel_surface(occ)
    P = np.array([[1.5, 1.5, 1.5], [1.5, 1.5, 2.0], [1.0, 1.0, 1.5], [0.5, 0.5, 0.5], [1.5, 1.5, 2.5]])
    res, bnd = inside(T, P, return_boundary=True)
    assert res[0] and not res[3] and not res[4]
    assert bnd.tolist() == [False, True, True, False, False]
    res2 = inside(T + 5e5, P + 5e5)
    assert np.array_equal(res, res2)


def test_input_validation():
    import pytest
    with pytest.raises(ValueError): inside(np.zeros((2, 3)), np.zeros((1, 3)))
    with pytest.raises(ValueError): inside(np.zeros((1, 3, 3)), np.array([[np.nan, 0, 0]]))
