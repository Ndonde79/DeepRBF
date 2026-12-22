# DeepRBF - Copyright (c) 2026 DeepFusion Geoscience Limited. Licensed under the BSD 3-Clause License (see LICENSE).
"""Block support helpers used by the worked kriging example (system audit, 18 Dec 2026, section 06)."""
import numpy as np
import pytest
import deeprbf_recovered as n
from deeprbf.workflow.blocks import gslib_covariance, discretise, fraction_inside, block_ordinary_kriging


def model():
    return n.GSLIBVariogram(0.2, [n.GSLIBStructure("spherical", 0.5, 60, 40, 12, 68, 18, 0),
                                  n.GSLIBStructure("exponential", 0.3, 120, 90, 30, 68, 18, 0)])


def test_covariance_matches_native_model():
    v = model(); r = np.random.default_rng(0); A = r.uniform(0, 80, (7, 3)); B = r.uniform(0, 80, (5, 3))
    ref = np.array([[v.covariance(a.tolist(), b.tolist()) for b in B] for a in A])
    assert np.allclose(gslib_covariance(v, A, B), ref, atol=1e-12)
    assert np.isclose(gslib_covariance(v, A[:1], A[:1])[0, 0], v.sill())


def test_block_estimate_is_mean_of_point_estimates_with_common_data():
    v = model(); r = np.random.default_rng(1); X = r.uniform(0, 100, (30, 3)); z = r.lognormal(0, 1, 30)
    big = n.SearchEllipsoid(1e4, 1e4, 1e4, 0, 0, 0)
    c = np.array([[50.0, 50.0, 50.0], [20.0, 70.0, 40.0]]); s = np.array([10.0, 10.0, 5.0])
    blk = block_ordinary_kriging(X, z, c, s, v, big, max_data=30, min_data=1, nd=(3, 3, 3))
    for b in range(2):
        P = discretise(c[b], s)[0]
        pt = n.kriging_gslib(X.tolist(), z.tolist(), P.tolist(), v, big, max_data=30, min_data=1, kriging_type="ordinary")
        assert abs(blk["estimate"][b] - np.mean(pt["estimate"])) < 1e-9
        assert blk["variance"][b] < np.min(pt["variance"])           # support effect
    one = block_ordinary_kriging(X, z, c, s, v, big, max_data=30, min_data=1, nd=(1, 1, 1))
    ptc = n.kriging_gslib(X.tolist(), z.tolist(), c.tolist(), v, big, max_data=30, min_data=1, kriging_type="ordinary")
    assert np.allclose(one["estimate"], ptc["estimate"], atol=1e-9) and np.allclose(one["variance"], ptc["variance"], atol=1e-9)


def test_counts_status_and_fraction_inside():
    v = model(); X = np.random.default_rng(2).uniform(0, 100, (12, 3)); z = np.ones(12)
    res = block_ordinary_kriging(X, z, [[500.0, 500, 500], [50, 50, 50]], [5, 5, 5], v, n.SearchEllipsoid(60, 60, 60, 0, 0, 0), max_data=8, min_data=2)
    assert res["status"][0] == "too_few_data" and np.isnan(res["estimate"][0]) and res["n_available"][0] == 0
    assert res["status"][1] == "ok" and abs(res["estimate"][1] - 1.0) < 1e-12 and res["n_samples"][1] <= 8
    # unit cube solid: a block straddling its face is half inside
    V = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], float)
    F = [[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]]
    frac, _ = fraction_inside(V[F], [[1.0, 0.5, 0.5], [0.5, 0.5, 0.5]], [0.5, 0.5, 0.5], nd=(4, 4, 4))
    assert frac.tolist() == [0.5, 1.0]
    with pytest.raises(ValueError): block_ordinary_kriging(np.vstack([X, X[:1]]), np.r_[z, 1.0], [[50, 50, 50]], 5, v, n.SearchEllipsoid(60, 60, 60, 0, 0, 0))
