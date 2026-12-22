"""DeepRBF 4.0.1: a failed solve can never become a zero probability; the query set cannot change the simulated
model; exact hard contacts follow one declared rule (system audit, 18 Dec 2026, findings 01, 03 and contact
membership)."""
import warnings
import numpy as np
import pytest
from deeprbf.uncertainty import realisations, resolve_collocated, interpolate
from deeprbf.uncertainty import _reference as ref
from deeprbf_recovered import v4


def cloud(n, seed, L=50.0):
    r = np.random.default_rng(seed); X = r.uniform(0, L, (n, 3)); f = X[:, 0] - 25 + r.normal(0, 3, n)
    return X, f


@pytest.mark.parametrize("agree", [True, False])
def test_collocated_exact_data_raise_not_zero_probability(agree):
    X, f = cloud(15, 1); X[7] = X[3]; f[7] = f[3] if agree else f[3] + 5.0
    G = np.random.default_rng(2).uniform(0, 50, (15, 3))
    with pytest.raises(ValueError, match="collocated"):
        realisations(X, f, G, b=1.0, tau=0.0, nreal=10)
    with pytest.raises(ValueError, match="collocated"):
        ref.conditional_realisations(ref.LinearSystem(X, 0.0), f, G, 10, 1.0)
    with pytest.raises(ValueError, match="collocated"):
        interpolate(X, f, G)


def test_collocated_with_nugget_is_a_replicate_model():
    X, f = cloud(15, 1); X[7] = X[3]; f[7] = f[3] + 5.0
    R = realisations(X, f, np.random.default_rng(2).uniform(0, 50, (15, 3)), b=1.0, tau=0.2, nreal=10)
    assert np.isfinite(R["mean_field"]).all() and 0 < R["p_inside"].mean() < 1


def test_resolve_collocated_rules():
    X, f = cloud(15, 1); X[7] = X[3]; f[7] = f[3]
    X2, f2, g = resolve_collocated(X, f); assert len(X2) == 14 and any(len(k) == 2 for k in g)
    realisations(X2, f2, X2[:5] + 1.0, b=1.0, nreal=5)          # now well-posed
    f[7] += 1.0
    with pytest.raises(ValueError, match="conflicting"): resolve_collocated(X, f)
    _, fs, _ = resolve_collocated(X, f, rule="support", support=np.r_[np.ones(7), 2.0, np.ones(7)])
    assert f[7] in fs and f[3] not in fs


def test_coplanar_and_nonfinite_inputs_raise():
    X, f = cloud(20, 3); Xp = X.copy(); Xp[:, 2] = 7.0
    with pytest.raises(ValueError, match="coplanar"): realisations(Xp, f, X[:3], b=1.0, nreal=2)
    Xn = X.copy(); Xn[4, 1] = np.nan
    with pytest.raises(ValueError): realisations(Xn, f, X[:3], b=1.0, nreal=2)
    with pytest.raises(ValueError): realisations(X, f, np.array([[0, 0, np.inf]]), b=1.0, nreal=2)


def test_query_extent_does_not_change_original_nodes():
    """Audit: adding (1000, 1000, 1000) moved P(inside) at one node from 66.5% to 84.1%."""
    X, f = cloud(40, 5); G = np.random.default_rng(6).uniform(0, 50, (50, 3))
    base = realisations(X, f, G, b=1.0, nreal=200, keep_masks=True, seed=9, target_nugget=0.0)
    for extra in ([250.0] * 3, [1000.0] * 3):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            R = realisations(X, f, np.vstack([G, extra]), b=1.0, nreal=200, keep_masks=True, seed=9, target_nugget=0.0)
        assert R["spectral_range"] == base["spectral_range"]
        assert np.array_equal(R["masks"][:, :50], base["masks"])


def test_node_ids_key_target_noise_to_blocks():
    X, f = cloud(40, 5); G = np.random.default_rng(6).uniform(0, 50, (30, 3)); ids = np.arange(100, 130)
    a = realisations(X, f, G, b=1.0, tau=0.3, nreal=50, keep_masks=True, seed=4, node_ids=ids)
    p = np.random.default_rng(0).permutation(30)
    b = realisations(X, f, G[p], b=1.0, tau=0.3, nreal=50, keep_masks=True, seed=4, node_ids=ids[p])
    assert np.array_equal(a["masks"][:, p], b["masks"])
    with pytest.raises(ValueError): realisations(X, f, G, b=1.0, nreal=2, node_ids=np.zeros(30, int))


def test_hard_contacts_follow_declared_rule():
    """Audit: ten zero-valued data queried at their own locations gave P(inside) from 0.07 to 0.99."""
    r = np.random.default_rng(0); X = r.uniform(0, 50, (40, 3)); f = X[:, 0] - 25.0; f[:10] = 0.0
    for flag in (True, False):
        R = realisations(X, f, X, b=1.0, nreal=200, seed=1, boundary_inside=flag)
        assert R["hard_nodes"] == 40 and R["contact_nodes"] == 10
        assert np.all(R["p_inside"][:10] == (1.0 if flag else 0.0))
        assert np.array_equal(R["p_inside"][10:], (f[10:] < 0).astype(float))
        Rr = ref.conditional_realisations(ref.LinearSystem(X, 0.0), f, X, 50, 1.0, seed=1, boundary_inside=flag)
        assert np.array_equal(Rr.p_inside[:10], np.full(10, 1.0 if flag else 0.0))


def test_native_matches_reference_draw_for_draw():
    X, f = cloud(40, 7); G = np.random.default_rng(8).uniform(-5, 55, (60, 3))
    for tau, tn in ((0.0, 0.0), (0.25, 1.0)):
        nat = realisations(X, f, G, b=1.3, tau=tau, nreal=40, seed=12, nfeat=500, keep_masks=True, target_nugget=tn)
        rf = ref.conditional_realisations(ref.LinearSystem(X, tau), f, G, 40, 1.3, seed=12, nfeat=500, keep_masks=True, target_nugget=tn)
        assert np.allclose(nat["mean_field"], rf.mean_field, rtol=1e-8, atol=1e-8)
        assert (nat["masks"] != rf.masks).mean() < 1e-3

