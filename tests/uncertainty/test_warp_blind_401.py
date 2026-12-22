"""Check holes are blind to the warp fit (first 4.0.0 technical review): changing their values must not change the
fitted warp, only its acceptance."""
import numpy as np
from deeprbf.uncertainty import _reference as ref


def holes(seed=0, nh=12, ns=6):
    r = np.random.default_rng(seed); xy = r.uniform(0, 100, (nh, 2)); z = np.linspace(0, -60, ns)
    X = np.vstack([np.c_[np.full(ns, a), np.full(ns, b), z] for a, b in xy]); hid = np.repeat(np.arange(nh), ns)
    f = X[:, 0] - 50 + 0.3 * X[:, 2] + 5 * np.sin(X[:, 1] / 15)
    return X, f, hid


def test_check_hole_values_do_not_change_the_fitted_warp():
    X, f, hid = holes(); G = np.random.default_rng(1).uniform([0, 0, -60], [100, 100, 0], (200, 3))
    uh = np.random.default_rng(31).permutation(np.unique(hid)); chk = uh[len(uh) // 2:]
    f2 = f.copy(); m = np.isin(hid, chk); f2[m] += np.random.default_rng(2).normal(0, 20, m.sum())
    t1 = _optimum(X, f, G, hid); t2 = _optimum(X, f2, G, hid)
    assert np.array_equal(t1, t2)                       # 4.0.0: differed (check holes conditioned the tuning)


def _optimum(X, f, G, hid):
    """fit_warp with acceptance thresholds that always accept, so the returned theta is the optimum."""
    w, r = ref.fit_warp(X, f, G, nfeat=2, hole_id=hid, maxiter=120, seed=0, min_gain=-1e9, min_det=0.0, max_det=1e9)
    return r.theta
