"""4.0.5: regression kriging / KED, empirical Bayes kriging and BME against known answers."""
import numpy as np, pytest
from scipy.stats import truncnorm
from deeprbf import estimation as es


@pytest.fixture(scope='module')
def field():
    rng = np.random.default_rng(5); N = 900
    X = np.c_[rng.uniform(0, 300, N), rng.uniform(0, 300, N), np.zeros(N)]
    cov = es.Covariance(0.05, [('exponential', 0.95, (60, 60, 60))])
    g = np.linalg.cholesky(cov(X, X, same=True)) @ rng.standard_normal(N)
    cv = np.sin(X[:, 0] / 6.0) * np.cos(X[:, 1] / 7.0)              # short-wavelength covariate, known everywhere
    return X, cov, g, cv, np.arange(N) < 250


def test_ked_equals_gls_regression_kriging_and_uses_covariate(field):
    X, cov, g, cv, tr = field; te = ~tr; z = 1 + 2 * cv + g
    rk = es.regression_kriging(X[tr], z[tr], X[te], cov, cv[tr, None], cv[te, None], k=int(tr.sum()))
    ked, kv = es.kriging_external_drift(X[tr], z[tr], X[te], cov, cv[tr, None], cv[te, None], k=int(tr.sum()))
    assert np.abs(rk['prediction'] - ked).max() < 1e-8 and np.allclose(rk['coefficients'], [1, 2], atol=0.25)
    ok, _ = es.kriging_external_drift(X[tr], z[tr], X[te], cov, k=32)
    assert np.abs(ked - z[te]).mean() < 0.8 * np.abs(ok - z[te]).mean()
    cover = np.mean(np.abs(z[te] - ked) <= 1.2816 * np.sqrt(kv)); assert 0.72 < cover < 0.88
    with pytest.raises(ValueError): es.kriging_external_drift(X[tr], z[tr], X[te], cov, cv[tr, None], None)


def test_ebk_close_to_true_model_and_calibrated(field):
    X, cov, g, cv, tr = field; te = np.flatnonzero(~tr)[:250]
    e = es.empirical_bayes_kriging(X[tr], g[tr], X[te], subset_size=100, n_sim=40, seed=1)
    ok, _ = es.kriging_external_drift(X[tr], g[tr], X[te], cov, k=24)
    assert np.abs(e['prediction'] - g[te]).mean() < 1.1 * np.abs(ok - g[te]).mean()
    assert 0.7 < np.mean((g[te] >= e['p10']) & (g[te] <= e['p90'])) < 0.9 and (e['variance'] > 0).all()
    el = es.empirical_bayes_kriging(X[tr], np.exp(g[tr]), X[te][:50], n_sim=20, transform='log')
    assert (el['prediction'] > 0).all() and (el['p10'] < el['p90']).all()
    with pytest.raises(ValueError): es.empirical_bayes_kriging(X[tr], g[tr] - 10, X[te][:5], transform='log')


def test_bme_interval_data(field):
    X, cov, g, cv, tr = field; idx = np.flatnonzero(tr); h, s = idx[:100], idx[100:]; q = np.flatnonzero(~tr)[:500]
    lo = np.floor(g[s] * 2) / 2; hi = lo + 0.5
    b0 = es.bme(X[h], g[h], X[q], cov, mean=0.0)
    bI = es.bme(X[h], g[h], X[q], cov, mean=0.0, X_soft=X[s], soft_low=lo, soft_high=hi, n_samples=200)
    bE = es.bme(X[h], g[h], X[q], cov, mean=0.0, X_soft=X[s], soft_mean=g[s], soft_sd=np.full(len(s), 1e-4), k_hard=30)
    assert np.abs(bI['mean'] - g[q]).mean() < 0.95 * np.abs(b0['mean'] - g[q]).mean()
    assert np.abs(bI['mean'] - g[q]).mean() < 1.15 * np.abs(bE['mean'] - g[q]).mean()
    bW = es.bme(X[h], g[h], X[q], cov, mean=0.0, X_soft=X[s], soft_low=-np.inf, soft_high=np.inf)
    assert np.allclose(bW['mean'], b0['mean']) and bW['soft_intervals'] == 0


def test_bme_matches_truncated_normal():
    cov = es.Covariance(0.05, [('exponential', 0.95, (60, 60, 60))]); q = np.zeros((1, 3))
    r = es.bme([[1e5, 1e5, 0.0]], [0.0], q, cov, mean=0.0, X_soft=q, soft_low=[0.5], soft_high=[2.0], n_samples=20000, burn=200)
    assert abs(r['mean'][0] - truncnorm.mean(0.5, 2.0)) < 0.02
    with pytest.raises(ValueError): es.bme([[0, 0, 0.0]], [0.0], q, cov, X_soft=q, soft_low=[1.0], soft_high=[0.5])
