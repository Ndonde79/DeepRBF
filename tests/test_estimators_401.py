# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""4.0.1 estimator controls (system audit, 18 Dec 2026, section 05): explicit neighbour caps, reported counts,
one documented anisotropy frame, normal-score SGS at any sill, duplicate data."""
import numpy as np
import pytest
import deeprbf_recovered as n


def sph(h, sill, nug):
    h = np.minimum(h, 1.0); c = (sill - nug) * (1 - 1.5 * h + 0.5 * h ** 3); return np.where(h <= 0, sill, c)


def ok_reference(X, v, t, rng, sill, nug):
    m = len(X); d = np.linalg.norm(X[:, None] - X[None], axis=2) / rng
    A = np.ones((m + 1, m + 1)); A[:m, :m] = sph(d, sill, nug) + 1e-10 * np.eye(m); A[m, m] = 0
    b = np.r_[sph(np.linalg.norm(X - t, axis=1) / rng, sill, nug), 1.0]; w = np.linalg.solve(A, b)
    return w[:m] @ v, sill - w[:m] @ b[:m] - w[m]


def test_legacy_point_kriging_uses_all_requested_neighbours():
    r = np.random.default_rng(1); X = r.uniform(0, 50, (48, 3)); v = r.normal(size=48); T = r.uniform(0, 50, (5, 3))
    res = n.ordinary_kriging_with_range(X.tolist(), v.tolist(), T.tolist(), 48, 1, 1000.0, 100.0, 1.0, 0.1)
    assert res['n_samples'] == [48] * 5 and res['n_available'] == [48] * 5        # 4.0.0: 32 used, silently
    for k, t in enumerate(T):
        e, s2 = ok_reference(X, v, t, 100.0, 1.0, 0.1)
        assert abs(res['estimate'][k] - e) < 1e-8 and abs(res['variance'][k] - s2) < 1e-8


def test_neighbour_caps_and_minimums_are_explicit():
    r = np.random.default_rng(2); X = r.uniform(0, 50, (40, 3)); v = r.normal(size=40); T = X[:3] + 0.5
    with pytest.raises(ValueError, match='max_neighbors'):
        n.ordinary_kriging_with_range(X.tolist(), v.tolist(), T.tolist(), 200, 1, 1000.0, 100.0, 1.0, 0.1)
    res = n.ordinary_kriging_with_range(X.tolist(), v.tolist(), T.tolist(), 40, 36, 1000.0, 100.0, 1.0, 0.1)
    assert np.isfinite(res['estimate']).all() and res['n_samples'] == [40] * 3    # 4.0.0: no estimate, count 0
    res = n.ordinary_kriging_with_range(X.tolist(), v.tolist(), T.tolist(), 40, 36, 10.0, 100.0, 1.0, 0.1)
    assert all(np.isnan(res['estimate'])) and all(a < 36 for a in res['n_available'])   # reason: too few in search


def test_one_anisotropy_frame_for_legacy_and_gslib_estimators():
    o = [0.0, 0.0, 0.0]
    # audit example: ranges 80, 20, 5 at zero angles; 10 m east and north
    assert abs(n.anisotropic_scaled_distance(o, [10.0, 0, 0], 80, 20, 5, 0, 0, 0) - 0.5) < 1e-12
    assert abs(n.anisotropic_scaled_distance(o, [0, 10.0, 0], 80, 20, 5, 0, 0, 0) - 0.125) < 1e-12
    R = np.array(n.gslib_rotation(35, 25, 15, 80, 20, 5)).reshape(3, 3)
    for d in np.random.default_rng(3).normal(size=(20, 3)) * 30:
        assert abs(n.anisotropic_scaled_distance(o, d.tolist(), 80, 20, 5, 35, 25, 15) - np.linalg.norm(R @ d)) < 1e-12
    # the same model and angles give the same ordinary-kriging estimate in both estimators
    r = np.random.default_rng(4); X = r.uniform(0, 60, (30, 3)); v = r.normal(size=30); T = r.uniform(10, 50, (6, 3))
    vg = n.IndicatorVariogram(); vg.range_major, vg.range_minor, vg.range_vertical = 80.0, 20.0, 5.0
    vg.azimuth_deg, vg.dip_deg, vg.plunge_deg, vg.sill, vg.nugget = 35.0, 25.0, 15.0, 1.0, 0.1
    leg = n.ordinary_kriging_anisotropic(X.tolist(), v.tolist(), T.tolist(), vg, 30, 1, 1000.0)
    gs = n.kriging_gslib(X.tolist(), v.tolist(), T.tolist(), n.GSLIBVariogram(0.1, [n.GSLIBStructure('spherical', 0.9, 80, 20, 5, 35, 25, 15)]),
                         n.SearchEllipsoid(1000, 1000, 1000, 0, 0, 0), max_data=30, min_data=1, kriging_type='ordinary')
    assert np.allclose(leg['estimate'], gs['estimate'], atol=1e-7)


@pytest.mark.parametrize("sill", [1.0, 4.0])
def test_normal_score_sgs_honours_data_at_any_sill(sill):
    r = np.random.default_rng(5); X = r.uniform(0, 100, (40, 3)); v = np.exp(r.normal(size=40)); X[0] = [50, 50, 50]; v[0] = 10.0
    T = [[50 + 1e-5, 50, 50]]
    vario = n.GSLIBVariogram(0.0, [n.GSLIBStructure('spherical', sill, 60, 60, 60, 0, 0, 0)])
    s = n.sgs_gslib(X.tolist(), v.tolist(), T, vario, n.SearchEllipsoid(200, 200, 200, 0, 0, 0), n_realizations=1000,
                    max_data=16, max_nodes=0, min_data=1, kriging_type='simple', normal_score=True, zmin=0.0,
                    zmax=float(v.max() * 2), multigrid_levels=1, seed=3)
    assert abs(np.mean(np.asarray(s)) - 10.0) < 0.05          # 4.0.0 at sill 4: 8.4458


def test_duplicate_locations_rejected_in_gslib_estimators():
    r = np.random.default_rng(6); X = r.uniform(0, 50, (20, 3)); v = r.normal(size=20); X[5] = X[2]; v[5] = v[2] + 8
    vario = n.GSLIBVariogram(0.1, [n.GSLIBStructure('spherical', 0.9, 40, 40, 40, 0, 0, 0)]); se = n.SearchEllipsoid(100, 100, 100, 0, 0, 0)
    with pytest.raises(ValueError, match='share a location'):
        n.sgs_gslib(X.tolist(), v.tolist(), X[:3].tolist(), vario, se, n_realizations=2, max_data=8, max_nodes=4, min_data=1,
                    kriging_type='simple', normal_score=False, zmin=0.0, zmax=1.0, multigrid_levels=1, seed=1)
    with pytest.raises(ValueError, match='share a location'):
        n.kriging_gslib(X.tolist(), v.tolist(), X[:3].tolist(), vario, se, max_data=8, min_data=1, kriging_type='ordinary')
    with pytest.raises(ValueError, match='max_data'):
        n.kriging_gslib(X[:4].tolist(), v[:4].tolist(), X[:3].tolist(), vario, se, max_data=500, min_data=1, kriging_type='ordinary')
